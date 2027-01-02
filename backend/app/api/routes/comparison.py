import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from google.genai import errors
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from app.comparison.context_builder import ComparisonContextError
from app.comparison.document_resolver import (
    DocumentMetadataError,
    DocumentNotFoundError,
    InvalidDocumentSelectionError,
)
from app.comparison.evidence_allocator import EvidenceAllocationError
from app.comparison.evidence_assessor import ComparisonEvidenceError
from app.comparison.generation_prompt import ComparisonPromptError
from app.comparison.generation_service import ComparisonGenerationError
from app.comparison.paper_retrieval import ComparisonRetrievalError
from app.models.comparison import ComparisonRequest, ComparisonResponse
from app.services.comparison_provider import get_comparison_service
from app.services.comparison_service import ComparisonService
from app.workspace.auth import scope_request
from app.workspace.history import save_answer
from app.workspace.locking import WorkspaceReader

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/research",
    tags=["Research Comparison"],
)


@router.post(
    "/compare",
    response_model=ComparisonResponse,
)
async def compare_research_papers(
    request: ComparisonRequest,
    user: WorkspaceReader,
    service: Annotated[
        ComparisonService,
        Depends(get_comparison_service),
    ],
):
    request = await run_in_threadpool(scope_request, user, request)
    try:
        result = await run_in_threadpool(service.compare, request)
        return await run_in_threadpool(save_answer, user, request, "comparison", result)

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="A selected research paper was not found.",
        ) from exc

    except InvalidDocumentSelectionError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid research paper selection.",
        ) from exc

    except errors.APIError as exc:
        logger.warning(
            "Gemini comparison API error: code=%s, type=%s",
            exc.code,
            type(exc).__name__,
        )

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
        ComparisonRetrievalError,
        DocumentMetadataError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Research evidence retrieval is unavailable.",
        ) from exc

    except (
        ComparisonGenerationError,
        ComparisonEvidenceError,
    ) as exc:
        raise HTTPException(
            status_code=502,
            detail="The generated comparison could not be validated.",
        ) from exc

    except (
        EvidenceAllocationError,
        ComparisonContextError,
        ComparisonPromptError,
    ) as exc:
        logger.error("Comparison pipeline failed: %s", type(exc).__name__)

        raise HTTPException(
            status_code=500,
            detail="Research comparison processing failed.",
        ) from exc
