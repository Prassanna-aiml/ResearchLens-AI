from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from app.discovery.arxiv_client import (
    ArxivClientError,
    ArxivRateLimitError,
    ArxivResponseError,
    ArxivUnavailableError,
)
from app.discovery.atom_parser import ArxivParseError
from app.discovery.identifiers import ArxivIdentifierError
from app.discovery.pdf_downloader import (
    PDFDownloadError,
    PDFDownloadRateLimitError,
    PDFDownloadUnavailableError,
    PDFNotFoundError,
    PDFTooLargeError,
    PDFValidationError,
)
from app.discovery.query_builder import ResearchQueryError
from app.ingestion.pdf_parser import PDFParserError
from app.models.arxiv_import import (
    ArxivImportRequest,
    ArxivImportResponse,
)
from app.models.discovery import (
    ResearchSearchRequest,
    ResearchSearchResponse,
)
from app.services.arxiv_import_provider import (
    get_arxiv_import_service,
)
from app.services.arxiv_import_service import ArxivImportService
from app.services.discovery_provider import (
    get_research_discovery_service,
)
from app.services.discovery_service import ResearchDiscoveryService
from app.services.document_service import DocumentValidationError
from app.services.ingestion_service import NoIndexableTextError
from app.workspace.locking import WorkspaceWriter

router = APIRouter(
    prefix="/research",
    tags=["Research Discovery"],
)


@router.post(
    "/search",
    response_model=ResearchSearchResponse,
    summary="Discover research papers",
    description=(
        "Search arXiv using keywords, phrases, categories, pagination and sorting."
    ),
    responses={
        422: {"description": "Invalid research query"},
        429: {"description": "arXiv rate limit exceeded"},
        502: {"description": "Invalid upstream response"},
        503: {"description": "Research service unavailable"},
    },
)
async def search_research_papers(
    request: ResearchSearchRequest,
    service: Annotated[
        ResearchDiscoveryService,
        Depends(get_research_discovery_service),
    ],
):
    try:
        return await run_in_threadpool(
            service.search,
            request,
        )

    except ResearchQueryError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid research search query.",
        ) from exc

    except ArxivRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=("arXiv rate limit exceeded. Please try again later."),
        ) from exc

    except ArxivUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="arXiv is temporarily unavailable.",
        ) from exc

    except (
        ArxivResponseError,
        ArxivParseError,
        ArxivClientError,
    ) as exc:
        raise HTTPException(
            status_code=502,
            detail="Invalid response from arXiv.",
        ) from exc


@router.post(
    "/import",
    response_model=ArxivImportResponse,
    summary="Import an arXiv research paper",
    description=(
        "Download a validated arXiv PDF and index its "
        "text and optional scientific visuals."
    ),
    responses={
        404: {"description": "Research paper not found"},
        413: {"description": "PDF exceeds size limit"},
        422: {"description": "Invalid identifier or PDF"},
        429: {"description": "arXiv rate limit exceeded"},
        502: {"description": "Upstream download failure"},
        503: {"description": "Required service unavailable"},
    },
)
async def import_research_paper(
    request: ArxivImportRequest,
    user: WorkspaceWriter,
    service: Annotated[
        ArxivImportService,
        Depends(get_arxiv_import_service),
    ],
):
    try:
        return await run_in_threadpool(
            service.import_paper,
            identifier=request.identifier,
            include_visuals=request.include_visuals,
            owner=user.id,
        )

    except ArxivIdentifierError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid arXiv identifier.",
        ) from exc

    except PDFNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Research paper not found.",
        ) from exc

    except PDFTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail="Research PDF exceeds the size limit.",
        ) from exc

    except PDFDownloadRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=("arXiv rate limit exceeded. Please try again later."),
        ) from exc

    except PDFDownloadUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="Research PDF is temporarily unavailable.",
        ) from exc

    except (
        PDFValidationError,
        DocumentValidationError,
        PDFParserError,
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail="Research PDF could not be processed.",
        ) from exc

    except NoIndexableTextError as exc:
        raise HTTPException(
            status_code=422,
            detail="No indexable text found in the PDF.",
        ) from exc

    except PDFDownloadError as exc:
        raise HTTPException(
            status_code=502,
            detail="Research PDF download failed.",
        ) from exc

    except (
        ResponseHandlingException,
        UnexpectedResponse,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Vector database unavailable.",
        ) from exc
