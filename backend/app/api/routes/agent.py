from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from google.genai import errors
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from app.models.agent import AgentRequest
from app.models.agent_response import AgentResponse
from app.multimodal.asset_store import VisualStorageError
from app.services.agent_provider import get_research_agent_service
from app.services.agent_service import (
    AgentExecutionError,
    ResearchAgentService,
)
from app.services.llm_service import LLMGenerationError
from app.workspace.auth import scope_request
from app.workspace.history import save_answer
from app.workspace.locking import WorkspaceReader

router = APIRouter(
    prefix="/agent",
    tags=["Agentic RAG"],
)


@router.post(
    "/ask",
    response_model=AgentResponse,
)
async def ask_research_agent(
    request: AgentRequest,
    user: WorkspaceReader,
    service: Annotated[
        ResearchAgentService,
        Depends(get_research_agent_service),
    ],
):
    request = await run_in_threadpool(scope_request, user, request)
    try:
        answer = await run_in_threadpool(service.ask, request)
        return await run_in_threadpool(save_answer, user, request, "agent", answer)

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

    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=500,
            detail="Research agent execution failed.",
        ) from exc
