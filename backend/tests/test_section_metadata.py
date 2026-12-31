import json

import pytest
from pydantic import ValidationError

from app.models.chunk import DocumentChunk
from app.models.embedding import EmbeddedChunk
from app.models.rag import RAGSource
from app.models.retrieval import (
    FusedCandidate,
    HybridCandidate,
    RerankedCandidate,
    RetrievalProvenance,
    RetrievedChunk,
)
from app.models.section import SectionMetadata
from app.retrieval.context_builder import ContextBuilder


@pytest.fixture
def section():
    return SectionMetadata(
        title="Positional Encoding",
        number="3.5",
        level=2,
        section_type="methodology",
        path=[
            "Model Architecture",
            "Positional Encoding",
        ],
        start_page=6,
        detection_method="outline",
    )


@pytest.fixture
def chunk(section):
    text = (
        "Positional encodings provide information "
        "about the positions of tokens."
    )

    return DocumentChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        filename="transformer.pdf",
        page_number=6,
        chunk_index=0,
        text=text,
        token_count=12,
        character_count=len(text),
        start_token=0,
        end_token=12,
        section=section,
    )


@pytest.fixture
def retrieved(chunk):
    return RetrievedChunk(
        point_id="point-001",
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        score=0.89,
        citation="transformer.pdf, p. 6",
        section=chunk.section,
    )


def test_section_json_round_trip(section):
    restored = SectionMetadata.model_validate_json(
        section.model_dump_json()
    )

    assert restored == section


def test_section_category_serialization(section):
    payload = section.model_dump(mode="json")

    assert payload["section_type"] == "methodology"


def test_invalid_section_path(section):
    payload = section.model_dump()
    payload["path"] = ["Unrelated section"]

    with pytest.raises(ValidationError):
        SectionMetadata.model_validate(payload)


def test_blank_section_path_component(section):
    payload = section.model_dump()
    payload["path"] = [
        "",
        section.title,
    ]

    with pytest.raises(ValidationError):
        SectionMetadata.model_validate(payload)


def test_embedding_inherits_section(chunk, section):
    embedded = EmbeddedChunk(
        **chunk.model_dump(),
        embedding=[0.1] * 384,
    )

    assert embedded.section == section
    assert len(embedded.embedding) == 384


def test_embedding_payload_serialization(chunk, section):
    embedded = EmbeddedChunk(
        **chunk.model_dump(),
        embedding=[0.1] * 384,
    )

    payload = embedded.model_dump(
        mode="json",
        exclude={"embedding"},
    )

    assert "embedding" not in payload
    assert payload["section"] == section.model_dump(
        mode="json"
    )

    assert json.loads(json.dumps(payload)) == payload


def test_chunk_payload_reconstruction(chunk):
    restored = DocumentChunk.model_validate(
        chunk.model_dump(mode="json")
    )

    assert restored == chunk


@pytest.mark.parametrize("missing", [True, False])
def test_legacy_chunk_metadata(chunk, missing):
    payload = chunk.model_dump()

    if missing:
        payload.pop("section")
    else:
        payload["section"] = None

    restored = DocumentChunk.model_validate(payload)

    assert restored.section is None


def test_retrieved_metadata_restoration(retrieved, section):
    restored = RetrievedChunk.model_validate(
        retrieved.model_dump(mode="json")
    )

    assert restored.section == section


def test_retrieved_json_round_trip(retrieved):
    restored = RetrievedChunk.model_validate_json(
        retrieved.model_dump_json()
    )

    assert restored == retrieved


@pytest.mark.parametrize("missing", [True, False])
def test_legacy_retrieved_chunk(retrieved, missing):
    payload = retrieved.model_dump()

    if missing:
        payload.pop("section")
    else:
        payload["section"] = None

    restored = RetrievedChunk.model_validate(payload)

    assert restored.section is None


def test_hybrid_candidate_preserves_section(
    retrieved,
    section,
):
    candidate = HybridCandidate(
        chunk=retrieved,
        dense_rank=1,
        dense_score=0.89,
        sparse_rank=2,
        sparse_score=4.2,
    )

    assert candidate.chunk.section == section


def test_fused_candidate_preserves_section(
    retrieved,
    section,
):
    hybrid = HybridCandidate(
        chunk=retrieved,
        dense_rank=1,
        dense_score=0.89,
        sparse_rank=2,
        sparse_score=4.2,
    )

    dense = 1 / 61
    sparse = 1 / 62

    fused = FusedCandidate(
        **hybrid.model_dump(),
        dense_contribution=dense,
        sparse_contribution=sparse,
        rrf_score=dense + sparse,
        fused_rank=1,
    )

    assert fused.chunk.section == section


def test_reranked_candidate_preserves_section(
    retrieved,
    section,
):
    fused = FusedCandidate(
        chunk=retrieved,
        dense_rank=1,
        dense_score=0.89,
        sparse_rank=2,
        sparse_score=4.2,
        dense_contribution=1 / 61,
        sparse_contribution=1 / 62,
        rrf_score=(1 / 61) + (1 / 62),
        fused_rank=1,
    )

    reranked = RerankedCandidate(
        **fused.model_dump(),
        reranker_score=5.2,
        reranked_rank=1,
    )

    assert reranked.chunk.section == section


def test_provenance_and_section_coexist(
    retrieved,
    section,
):
    provenance = RetrievalProvenance(
        dense_rank=1,
        dense_score=0.89,
        fused_rank=1,
        rrf_score=0.03,
        reranked_rank=1,
        reranker_score=5.2,
    )

    updated = retrieved.model_copy(
        update={"provenance": provenance}
    )

    assert updated.section == section
    assert updated.provenance == provenance


def test_context_contains_section(retrieved, section):
    context, sources = ContextBuilder().build(
        [retrieved]
    )

    evidence = json.loads(context)

    assert evidence["section"] == {
        "title": section.title,
        "number": section.number,
        "section_type": "methodology",
        "path": section.path,
    }

    assert len(sources) == 1


def test_context_preserves_original_text(retrieved):
    context, sources = ContextBuilder().build(
        [retrieved]
    )

    evidence = json.loads(context)

    assert evidence["text"] == retrieved.text
    assert sources[0].text == retrieved.text


def test_rag_source_preserves_metadata(
    retrieved,
    section,
):
    _, sources = ContextBuilder().build([retrieved])

    assert sources[0].section == section


def test_rag_source_preserves_citation(retrieved):
    context, sources = ContextBuilder().build(
        [retrieved]
    )

    assert sources[0].citation == retrieved.citation
    assert sources[0].source_id == 1
    assert json.loads(context)["source_id"] == 1


def test_rag_source_json_round_trip(retrieved):
    _, sources = ContextBuilder().build([retrieved])

    restored = RAGSource.model_validate_json(
        sources[0].model_dump_json()
    )

    assert restored == sources[0]


def test_legacy_context_omits_section(retrieved):
    legacy = retrieved.model_copy(
        update={"section": None}
    )

    context, sources = ContextBuilder().build(
        [legacy]
    )

    assert "section" not in json.loads(context)
    assert sources[0].section is None


def test_mixed_legacy_and_section_evidence(
    retrieved,
    section,
):
    legacy = retrieved.model_copy(
        update={"section": None}
    )

    _, sources = ContextBuilder().build(
        [legacy, retrieved]
    )

    assert len(sources) == 2
    assert sources[0].section is None
    assert sources[1].section == section

    assert [
        source.source_id for source in sources
    ] == [1, 2]


def test_metadata_context_budget_rejection(retrieved):
    context, _ = ContextBuilder().build([retrieved])

    builder = ContextBuilder(
        max_context_chars=len(context) + 1
    )

    limited_context, sources = builder.build(
        [retrieved]
    )

    assert limited_context == ""
    assert sources == []


def test_metadata_exact_context_budget(retrieved):
    context, _ = ContextBuilder().build([retrieved])

    builder = ContextBuilder(
        max_context_chars=len(context) + 2
    )

    exact_context, sources = builder.build(
        [retrieved]
    )

    assert exact_context == context
    assert len(sources) == 1


def test_metadata_increases_context_size(retrieved):
    legacy = retrieved.model_copy(
        update={"section": None}
    )

    builder = ContextBuilder()

    legacy_context, _ = builder.build([legacy])
    enriched_context, _ = builder.build([retrieved])

    assert len(enriched_context) > len(legacy_context)


def test_context_preserves_retrieval_provenance(
    retrieved,
):
    provenance = RetrievalProvenance(
        dense_rank=1,
        dense_score=0.89,
    )

    updated = retrieved.model_copy(
        update={"provenance": provenance}
    )

    _, sources = ContextBuilder().build([updated])

    assert sources[0].provenance == provenance
    assert sources[0].section == retrieved.section
