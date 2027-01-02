from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from google.genai import errors
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from app.models.multimodal_rag import MultimodalRAGRequest
from app.models.multimodal_response import MultimodalRAGResponse
from app.multimodal.asset_store import VisualStorageError
from app.services.llm_service import LLMGenerationError
from app.services.multimodal_rag_provider import (
    get_multimodal_rag_service,
)
from app.services.multimodal_rag_service import MultimodalRAGService
from app.workspace.auth import scope_request
from app.workspace.history import save_answer
from app.workspace.locking import WorkspaceReader

router = APIRouter(
    prefix="/rag/multimodal",
    tags=["Multimodal RAG"],
)


@router.post(
    "/ask",
    response_model=MultimodalRAGResponse,
)
async def ask_multimodal_question(
    request: MultimodalRAGRequest,
    user: WorkspaceReader,
    service: Annotated[
        MultimodalRAGService,
        Depends(get_multimodal_rag_service),
    ],
):
    request = await run_in_threadpool(scope_request, user, request)
    try:
        answer = await run_in_threadpool(service.ask, request)
        return await run_in_threadpool(save_answer, user, request, "multimodal", answer)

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
            detail="The generation service is temporarily unavailable.",
        ) from exc

    except (
        ResponseHandlingException,
        UnexpectedResponse,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Vector database unavailable.",
        ) from exc

    except VisualStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail="Scientific visual evidence is unavailable.",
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
