import math

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.models.retrieval import SparseSearchRequest
from app.retrieval.sparse_search import SparseSearchService
from app.retrieval.vector_store import VectorStore


@pytest.fixture
def vector_store():
    client = QdrantClient(":memory:")

    store = VectorStore(
        client=client,
        collection_name="test_sparse_search",
    )

    store.ensure_collection()

    yield store

    client.close()


def add_chunk(
    store,
    document_id,
    chunk_index,
    text,
    page_number=1,
    filename=None,
):
    chunk_id = f"{document_id}:{chunk_index}"

    point_id = store.generate_point_id(chunk_id)

    payload = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "filename": filename or f"{document_id}.pdf",
        "page_number": page_number,
        "chunk_index": chunk_index,
        "text": text,
    }

    vector = [1.0] + [0.0] * (store.dimension - 1)

    store.client.upsert(
        collection_name=store.collection_name,
        points=[
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        ],
        wait=True,
    )

    return point_id


@pytest.fixture
def populated_store(vector_store):
    documents = [
        (
            "transformer",
            0,
            "Transformer attention attention attention architecture",
        ),
        (
            "transformer",
            1,
            "Encoder decoder sequence modeling",
        ),
        (
            "vision",
            0,
            "ResNet convolution image classification",
        ),
        (
            "nlp",
            0,
            "BLEU translation evaluation metric",
        ),
        (
            "generative",
            0,
            "Variational autoencoder latent representation",
        ),
        (
            "optimization",
            0,
            "Gradient descent learning rate optimization",
        ),
    ]

    for document_id, chunk_index, text in documents:
        add_chunk(
            vector_store,
            document_id,
            chunk_index,
            text,
        )

    return vector_store


def test_case_insensitive_tokenization():
    assert SparseSearchService.tokenize(
        "Transformer ATTENTION"
    ) == ["transformer", "attention"]


def test_scientific_tokenization():
    assert SparseSearchService.tokenize(
        "ResNet-50 BLEU β-VAE"
    ) == ["resnet", "50", "bleu", "β", "vae"]


def test_unicode_normalization():
    assert SparseSearchService.tokenize(
        "ＢＥＲＴ"
    ) == ["bert"]


def test_empty_tokenization():
    assert SparseSearchService.tokenize("") == []


def test_punctuation_only_tokenization():
    assert SparseSearchService.tokenize(
        "!@#$%^&*"
    ) == []


def test_empty_query_validation():
    with pytest.raises(ValidationError):
        SparseSearchRequest(query="")


def test_whitespace_query_validation():
    with pytest.raises(ValidationError):
        SparseSearchRequest(query="   ")


def test_invalid_top_k():
    with pytest.raises(ValidationError):
        SparseSearchRequest(
            query="attention",
            top_k=0,
        )


def test_query_whitespace_trimmed():
    request = SparseSearchRequest(
        query="  attention  "
    )

    assert request.query == "attention"


def test_empty_corpus(vector_store):
    service = SparseSearchService(vector_store)

    response = service.search(
        SparseSearchRequest(query="attention")
    )

    assert response.total_results == 0
    assert response.corpus_size == 0
    assert response.results == []


def test_exact_keyword_retrieval(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(query="BLEU")
    )

    assert response.total_results == 1
    assert response.results[0].document_id == "nlp"
    assert "BLEU" in response.results[0].text


def test_case_insensitive_search(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(query="bLeU")
    )

    assert response.total_results == 1
    assert response.results[0].document_id == "nlp"


def test_nonmatching_query(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="nonexistentkeywordxyz"
        )
    )

    assert response.total_results == 0
    assert response.results == []


def test_punctuation_only_query(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(query="!!!")
    )

    assert response.total_results == 0
    assert response.results == []


def test_document_filter(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention",
            document_ids=["transformer"],
        )
    )

    assert response.corpus_size == 2
    assert response.total_results == 1

    assert all(
        chunk.document_id == "transformer"
        for chunk in response.results
    )


def test_document_filter_excludes_matches(
    populated_store,
):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention",
            document_ids=["vision"],
        )
    )

    assert response.corpus_size == 1
    assert response.total_results == 0


def test_unknown_document_filter(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention",
            document_ids=["unknown-document"],
        )
    )

    assert response.corpus_size == 0
    assert response.total_results == 0


def test_multiple_document_filter(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention BLEU",
            document_ids=["transformer", "nlp"],
        )
    )

    assert response.corpus_size == 3

    assert {
        chunk.document_id
        for chunk in response.results
    } == {"transformer", "nlp"}


def test_top_k_limit(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention BLEU ResNet",
            top_k=2,
        )
    )

    assert response.total_results == 2
    assert len(response.results) == 2
    assert response.top_k == 2


def test_metadata_preserved(vector_store):
    point_id = add_chunk(
        vector_store,
        document_id="paper-a",
        chunk_index=3,
        text="Transformer architecture",
        page_number=7,
        filename="attention.pdf",
    )

    service = SparseSearchService(vector_store)

    response = service.search(
        SparseSearchRequest(query="Transformer")
    )

    assert response.total_results == 1

    chunk = response.results[0]

    assert chunk.point_id == point_id
    assert chunk.chunk_id == "paper-a:3"
    assert chunk.document_id == "paper-a"
    assert chunk.filename == "attention.pdf"
    assert chunk.page_number == 7
    assert chunk.chunk_index == 3
    assert chunk.text == "Transformer architecture"
    assert chunk.citation == "attention.pdf, p. 7"


def test_scores_are_finite(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention BLEU ResNet"
        )
    )

    assert response.results

    assert all(
        math.isfinite(chunk.score)
        for chunk in response.results
    )


def test_results_sorted_by_score(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention BLEU ResNet"
        )
    )

    scores = [
        chunk.score
        for chunk in response.results
    ]

    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)


def test_term_frequency_ranking(vector_store):
    texts = [
        "attention attention attention model",
        "attention encoder decoder sequence",
        "image convolution feature extraction",
        "gradient descent learning optimization",
        "translation evaluation metric BLEU",
        "variational latent representation sampling",
    ]

    for index, text in enumerate(texts):
        add_chunk(
            vector_store,
            f"paper-{index}",
            0,
            text,
        )

    service = SparseSearchService(vector_store)

    response = service.search(
        SparseSearchRequest(query="attention")
    )

    assert response.total_results == 2

    assert response.results[0].document_id == "paper-0"

    assert (
        response.results[0].score
        > response.results[1].score
    )


def test_deterministic_tie_breaking(vector_store):
    for index in range(3):
        add_chunk(
            vector_store,
            f"paper-{index}",
            0,
            "attention mechanism",
        )

    service = SparseSearchService(vector_store)

    response = service.search(
        SparseSearchRequest(query="attention")
    )

    point_ids = [
        chunk.point_id
        for chunk in response.results
    ]

    assert len(point_ids) == 3
    assert point_ids == sorted(point_ids)


def test_repeated_search_is_deterministic(
    populated_store,
):
    service = SparseSearchService(populated_store)

    request = SparseSearchRequest(
        query="attention BLEU ResNet"
    )

    first = service.search(request)
    second = service.search(request)

    assert [
        chunk.model_dump()
        for chunk in first.results
    ] == [
        chunk.model_dump()
        for chunk in second.results
    ]


def test_zero_score_match_is_retained(vector_store):
    add_chunk(
        vector_store,
        "paper-a",
        0,
        "attention",
    )

    add_chunk(
        vector_store,
        "paper-b",
        0,
        "convolution",
    )

    service = SparseSearchService(vector_store)

    response = service.search(
        SparseSearchRequest(query="attention")
    )

    assert response.total_results == 1
    assert response.results[0].document_id == "paper-a"
    assert response.results[0].score == pytest.approx(0.0)


def test_corpus_without_indexable_tokens(vector_store):
    add_chunk(
        vector_store,
        "paper-a",
        0,
        "!!!",
    )

    service = SparseSearchService(vector_store)

    response = service.search(
        SparseSearchRequest(query="attention")
    )

    assert response.corpus_size == 1
    assert response.total_results == 0


def test_corpus_refresh_after_indexing(vector_store):
    service = SparseSearchService(vector_store)

    request = SparseSearchRequest(query="attention")

    before = service.search(request)

    assert before.total_results == 0

    add_chunk(
        vector_store,
        "new-paper",
        0,
        "Transformer attention mechanism",
    )

    after = service.search(request)

    assert after.total_results == 1
    assert after.results[0].document_id == "new-paper"


def test_corpus_refresh_after_deletion(vector_store):
    point_id = add_chunk(
        vector_store,
        "paper-a",
        0,
        "Transformer attention",
    )

    service = SparseSearchService(vector_store)

    request = SparseSearchRequest(query="attention")

    assert service.search(request).total_results == 1

    vector_store.client.delete(
        collection_name=vector_store.collection_name,
        points_selector=models.PointIdsList(
            points=[point_id]
        ),
        wait=True,
    )

    assert service.search(request).total_results == 0


def test_scroll_pagination(vector_store):
    for index in range(260):
        add_chunk(
            vector_store,
            "large-paper",
            index,
            "attention mechanism",
        )

    service = SparseSearchService(vector_store)

    corpus = service.load_corpus(
        ["large-paper"]
    )

    assert len(corpus) == 260

    assert {
        chunk.chunk_index
        for chunk in corpus
    } == set(range(260))

    assert len({
        chunk.point_id
        for chunk in corpus
    }) == 260


def test_response_metadata(populated_store):
    service = SparseSearchService(populated_store)

    response = service.search(
        SparseSearchRequest(
            query="attention",
            top_k=3,
        )
    )

    assert response.query == "attention"
    assert response.retrieval_method == "bm25"
    assert response.corpus_size == 6
    assert response.top_k == 3
    assert response.retrieval_time_ms >= 0

    assert response.total_results == len(
        response.results
    )
