from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from google.genai import errors
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from app.models.rag import RAGRequest, RAGResponse
from app.services.llm_service import LLMGenerationError
from app.services.rag_provider import get_rag_service
from app.services.rag_service import RAGService

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@router.post(
    "/ask",
    response_model=RAGResponse,
)
async def ask_question(
    request: RAGRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
):
    try:
        return await run_in_threadpool(service.ask, request)

    except errors.APIError as exc:
        if exc.code == 429:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Gemini API quota or rate limit exceeded. Please try again later."
                ),
            ) from exc

        raise HTTPException(
            status_code=503,
            detail=("The generation service is temporarily unavailable."),
        ) from exc

    except (
        ResponseHandlingException,
        UnexpectedResponse,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Vector database unavailable.",
        ) from exc

    except LLMGenerationError as exc:
        raise HTTPException(
            status_code=502,
            detail="The LLM returned an invalid response.",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid question or configuration.",
        ) from exc
