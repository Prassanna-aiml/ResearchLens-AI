import hashlib
from unittest.mock import Mock

import pymupdf
import pytest

from app.models.multimodal_rag import (
    MultimodalRAGRequest,
    MultimodalRetrievalResponse,
    VisualEvidenceHit,
    VisualEvidenceResponse,
)
from app.models.multimodal_response import MultimodalRAGResponse
from app.models.rag import LLMResult, TokenUsage
from app.models.retrieval import RetrievedChunk, SearchResponse
from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)
from app.models.visual_manifest import StoredVisual
from app.models.visual_retrieval import (
    VisualChildHit,
    VisualParentHit,
    VisualRepresentation,
    VisualRepresentationType,
)
from app.multimodal.asset_store import (
    VisualAssetStore,
    VisualStorageItem,
)
from app.multimodal.multimodal_context_builder import (
    MultimodalContextBuilder,
)
from app.services.multimodal_rag_service import (
    MultimodalRAGService,
)

DOCUMENT_ID = "a" * 64
ASSET_ID = "b" * 64
FILENAME = "scientific-test.pdf"
QUESTION = "Explain the scientific experiment."


@pytest.fixture
def request_data():
    return MultimodalRAGRequest(
        query=QUESTION,
        document_ids=[DOCUMENT_ID],
    )


@pytest.fixture
def prepared_evidence(tmp_path):

    document = pymupdf.open()

    try:
        page = document.new_page(
            width=200,
            height=100,
        )

        page.insert_text(
            (10, 30),
            "Measured value: 42",
        )

        pixmap = page.get_pixmap()

        image_bytes = pixmap.tobytes("png")

        width = pixmap.width
        height = pixmap.height

    finally:
        document.close()

    asset = VisualAsset(
        asset_id=ASSET_ID,
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        page_number=1,
        visual_type=VisualType.FIGURE,
        label="Figure 1",
        caption="Experimental measurements.",
        bbox=BoundingBox(
            x0=0,
            y0=0,
            x1=200,
            y1=100,
        ),
        extraction_method=(
            VisualExtractionMethod.PAGE_REGION
        ),
        relative_path=(
            f"{DOCUMENT_ID}/{ASSET_ID}.png"
        ),
        mime_type="image/png",
        width_pixels=width,
        height_pixels=height,
        size_bytes=len(image_bytes),
        content_sha256=hashlib.sha256(
            image_bytes
        ).hexdigest(),
    )

    store = VisualAssetStore(
        root_dir=tmp_path / "visuals"
    )

    representation = VisualRepresentation(
        representation_id="c" * 64,
        asset=asset,
        representation_type=(
            VisualRepresentationType.COMBINED
        ),
        segment_index=0,
        text="Figure 1. Experimental measurements.",
        token_count=8,
    )

    child = VisualChildHit(
        point_id="visual-point",
        representation=representation,
        score=0.9,
        rank=1,
    )

    parent = VisualParentHit(
        asset=asset,
        best_child=child,
        matched_children=[child],
        score=0.9,
        rank=1,
    )

    visual_hit = VisualEvidenceHit(
        asset=asset,
        strategy="dense",
        rank=1,
        score=0.9,
        dense_hit=parent,
    )

    chunk = RetrievedChunk(
        point_id="text-point",
        chunk_id="text-chunk",
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        page_number=1,
        chunk_index=0,
        text="The paper describes an experiment.",
        score=0.9,
        citation=f"{FILENAME}, p. 1",
    )

    text_response = SearchResponse(
        query=QUESTION,
        total_results=1,
        top_k=5,
        score_threshold=0.3,
        retrieval_time_ms=10,
        results=[chunk],
    )

    visual_response = VisualEvidenceResponse(
        query=QUESTION,
        strategy="dense",
        top_k=3,
        total_candidates=1,
        total_results=1,
        retrieval_time_ms=5,
        results=[visual_hit],
    )

    retrieval = MultimodalRetrievalResponse(
        query=QUESTION,
        document_ids=[DOCUMENT_ID],
        text_strategy="reranked",
        visual_strategy="dense",
        visual_enabled=True,
        text_response=text_response,
        visual_response=visual_response,
        retrieval_time_ms=12,
    )

    item = VisualStorageItem(
        visual=StoredVisual(asset=asset),
        image_bytes=image_bytes,
    )

    return store, retrieval, item


@pytest.fixture
def dependencies(prepared_evidence):

    store, retrieval, item = prepared_evidence

    store.save_document(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        items=[item],
    )

    retrieval_service = Mock()

    retrieval_service.search.return_value = retrieval

    llm = Mock()

    llm.generate.return_value = LLMResult(
        text="The experiment reports 42 [1][2].",
        model="mock-gemini",
        generation_time_ms=20,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        ),
    )

    service = MultimodalRAGService(
        retrieval_service=retrieval_service,
        context_builder=MultimodalContextBuilder(
            asset_store=store
        ),
        llm_service=llm,
    )

    return service, retrieval_service, llm


@pytest.mark.parametrize(
    ("answer", "ids", "text_count", "visual_count"),
    [
        ("Experiment description [1].", [1], 1, 0),
        ("Measured value is 42 [2].", [2], 0, 1),
        ("Combined evidence [1][2].", [1, 2], 1, 1),
        ("Repeated citation [2][2].", [2], 0, 1),
        ("Reverse citation order [2][1].", [1, 2], 1, 1),
    ],
)
def test_valid_generated_answers(
    dependencies,
    request_data,
    answer,
    ids,
    text_count,
    visual_count,
):
    service, retrieval_service, llm = dependencies

    llm.generate.return_value.text = answer

    result = service.ask(request_data)

    assert result.status == "answered"
    assert result.answer == answer
    assert result.cited_source_ids == ids
    assert result.used_text_sources == text_count
    assert result.used_visual_sources == visual_count

    assert result.retrieved_text_chunks == 1
    assert result.retrieved_visual_assets == 1

    assert result.context_text_sources == 1
    assert result.context_visual_sources == 1

    assert result.generation_performed

    retrieval_service.search.assert_called_once_with(
        request_data
    )

    llm.generate.assert_called_once()


@pytest.mark.parametrize(
    "answer",
    [
        "Unsupported result [99].",
        "Mixed evidence [1][99].",
        "Answer without citations.",
        "Unsupported citation range [1-2].",
        "INSUFFICIENT_EVIDENCE [1]",
    ],
)
def test_invalid_answers_are_rejected(
    dependencies,
    request_data,
    answer,
):
    service, _, llm = dependencies

    llm.generate.return_value.text = answer

    result = service.ask(request_data)

    assert result.status == "invalid_citations"

    assert result.answer == (
        service.INVALID_CITATIONS_ANSWER
    )

    assert result.sources == []
    assert result.cited_source_ids == []

    assert result.used_text_sources == 0
    assert result.used_visual_sources == 0

    assert result.generation_performed

    assert result.usage.total_tokens == 120


def test_model_abstention(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    llm.generate.return_value.text = (
        "INSUFFICIENT_EVIDENCE"
    )

    result = service.ask(request_data)

    assert result.status == "insufficient_evidence"

    assert result.answer == (
        service.INSUFFICIENT_EVIDENCE_ANSWER
    )

    assert result.sources == []

    assert result.generation_performed

    llm.generate.assert_called_once()


def test_empty_retrieval_skips_generation(
    dependencies,
    request_data,
):
    service, retrieval_service, llm = dependencies

    original = retrieval_service.search.return_value

    empty = original.model_copy(
        update={
            "text_response": (
                original.text_response.model_copy(
                    update={
                        "results": [],
                        "total_results": 0,
                    }
                )
            ),
            "visual_response": (
                original.visual_response.model_copy(
                    update={
                        "results": [],
                        "total_candidates": 0,
                        "total_results": 0,
                    }
                )
            ),
        }
    )

    retrieval_service.search.return_value = empty

    result = service.ask(request_data)

    assert result.status == "insufficient_evidence"

    assert not result.generation_performed

    assert result.generation_time_ms == 0

    assert result.usage.total_tokens == 0

    assert result.sources == []

    llm.generate.assert_not_called()


def test_context_budget_exhaustion_skips_generation(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    service.context_builder = MultimodalContextBuilder(
        max_text_characters=2,
        max_image_bytes=1,
    )

    result = service.ask(request_data)

    assert result.status == "insufficient_evidence"

    assert result.retrieved_text_chunks == 1
    assert result.retrieved_visual_assets == 1

    assert result.context_text_sources == 0
    assert result.context_visual_sources == 0

    assert result.skipped_text_sources == 1
    assert result.skipped_visual_sources == 1

    assert not result.generation_performed

    llm.generate.assert_not_called()


def test_text_only_mode(
    dependencies,
    request_data,
):
    service, retrieval_service, llm = dependencies

    original = retrieval_service.search.return_value

    retrieval_service.search.return_value = (
        original.model_copy(
            update={
                "visual_enabled": False,
                "visual_response": None,
            }
        )
    )

    request_data = request_data.model_copy(
        update={"include_visuals": False}
    )

    llm.generate.return_value.text = (
        "Text evidence [1]."
    )

    result = service.ask(request_data)

    assert result.status == "answered"

    assert not result.visual_enabled

    assert result.used_text_sources == 1
    assert result.used_visual_sources == 0

    assert result.total_image_bytes == 0

    context = llm.generate.call_args.kwargs["context"]

    assert context.images == ()


def test_visual_only_mode(
    dependencies,
    request_data,
):
    service, retrieval_service, llm = dependencies

    original = retrieval_service.search.return_value

    retrieval_service.search.return_value = (
        original.model_copy(
            update={
                "text_response": (
                    original.text_response.model_copy(
                        update={
                            "results": [],
                            "total_results": 0,
                        }
                    )
                )
            }
        )
    )

    llm.generate.return_value.text = (
        "Measured value is 42 [1]."
    )

    result = service.ask(request_data)

    assert result.status == "answered"

    assert result.used_text_sources == 0
    assert result.used_visual_sources == 1

    assert result.cited_source_ids == [1]

    assert result.sources[0].modality == "visual"


def test_token_usage_and_timing(
    dependencies,
    request_data,
):
    service, _, _ = dependencies

    result = service.ask(request_data)

    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.total_tokens == 120

    assert result.model == "mock-gemini"

    assert result.retrieval_time_ms == 12
    assert result.generation_time_ms == 20
    assert result.context_time_ms >= 0
    assert result.total_time_ms >= 0


def test_public_response_serialization(
    dependencies,
    request_data,
):
    service, _, _ = dependencies

    result = service.ask(request_data)

    serialized = result.model_dump_json()

    assert '"image_bytes"' not in serialized

    restored = (
        MultimodalRAGResponse.model_validate_json(
            serialized
        )
    )

    assert restored == result


def test_retrieval_failure_propagates(
    dependencies,
    request_data,
):
    service, retrieval_service, llm = dependencies

    retrieval_service.search.side_effect = (
        RuntimeError("Database unavailable")
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):
        service.ask(request_data)

    llm.generate.assert_not_called()


def test_generation_failure_propagates(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    llm.generate.side_effect = RuntimeError(
        "Generation unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Generation unavailable",
    ):
        service.ask(request_data)


def test_context_failure_skips_generation(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    service.context_builder = Mock()

    service.context_builder.build.side_effect = (
        RuntimeError("Image integrity failure")
    )

    with pytest.raises(
        RuntimeError,
        match="Image integrity failure",
    ):
        service.ask(request_data)

    llm.generate.assert_not_called()


def test_grouped_citations_are_normalized(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    llm.generate.return_value.text = (
        "Scientific explanation [1, 2]."
    )

    result = service.ask(request_data)

    assert result.status == "answered"

    assert result.answer == (
        "Scientific explanation [1][2]."
    )

    assert set(result.cited_source_ids) == {1, 2}

    assert {
        source.source_id
        for source in result.sources
    } == {1, 2}


def test_grouped_unknown_citation_is_rejected(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    llm.generate.return_value.text = (
        "Scientific explanation [1, 99]."
    )

    result = service.ask(request_data)

    assert result.status == "invalid_citations"
    assert not result.sources
    assert not result.cited_source_ids


def test_grouped_duplicate_citations_are_deduplicated(
    dependencies,
    request_data,
):
    service, _, llm = dependencies

    llm.generate.return_value.text = (
        "Scientific explanation [1, 2, 1]."
    )

    result = service.ask(request_data)

    assert result.status == "answered"

    assert result.answer == (
        "Scientific explanation [1][2][1]."
    )

    assert set(result.cited_source_ids) == {1, 2}
    assert len(result.sources) == 2
