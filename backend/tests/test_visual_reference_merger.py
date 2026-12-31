import pytest

from app.models.multimodal_rag import VisualEvidenceHit
from app.multimodal.visual_reference_merger import VisualReferenceMerger


@pytest.fixture
def assets(visual_asset_factory):
    return [
        visual_asset_factory(number=i)
        for i in range(1, 5)
    ]


@pytest.fixture
def ranked(assets, visual_parent_factory):
    hits = []

    for rank, asset in enumerate(assets[1:], start=1):
        parent = visual_parent_factory(
            asset,
            rank=rank,
            score=0.9 - rank * 0.1,
        )

        hits.append(
            VisualEvidenceHit(
                asset=asset,
                strategy="dense",
                rank=rank,
                score=parent.score,
                dense_hit=parent,
            )
        )

    return hits


def test_exact_reference_priority(assets, ranked):
    results = VisualReferenceMerger.merge(
        assets[:2], ranked, "dense", 3
    )

    assert [hit.asset for hit in results] == assets[:3]
    assert [hit.rank for hit in results] == [1, 2, 3]


def test_exact_reference_provenance(assets, ranked):
    results = VisualReferenceMerger.merge(
        assets[:1], ranked, "dense", 3
    )

    hit = results[0]

    assert hit.exact_reference is True
    assert hit.score is None
    assert hit.dense_hit is None
    assert hit.sparse_hit is None
    assert hit.rrf_score is None


def test_preserve_ranked_score(assets, ranked):
    results = VisualReferenceMerger.merge(
        assets[:1], ranked, "dense", 3
    )

    assert results[1].score == ranked[0].score
    assert results[1].dense_hit == ranked[0].dense_hit
    assert results[1].exact_reference is False


def test_no_explicit_reference(ranked):
    results = VisualReferenceMerger.merge(
        [], ranked, "dense", 3
    )

    assert results == ranked


def test_duplicate_exact_assets(assets):
    results = VisualReferenceMerger.merge(
        [assets[0], assets[0]], [], "dense", 3
    )

    assert len(results) == 1


def test_duplicate_ranked_assets(ranked):
    results = VisualReferenceMerger.merge(
        [], [ranked[0], ranked[0]], "dense", 3
    )

    assert len(results) == 1


def test_top_k_limit(assets, ranked):
    results = VisualReferenceMerger.merge(
        assets[:2], ranked, "dense", 1
    )

    assert len(results) == 1
    assert results[0].asset == assets[0]


def test_reference_order(assets):
    results = VisualReferenceMerger.merge(
        [assets[2], assets[0]], [], "dense", 3
    )

    assert [hit.asset for hit in results] == [
        assets[2], assets[0]
    ]


def test_empty_evidence():
    assert VisualReferenceMerger.merge(
        [], [], "dense", 3
    ) == []


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="positive integer"):
        VisualReferenceMerger.merge(
            [], [], "dense", top_k
        )


def test_conflicting_metadata(assets):
    changed = assets[0].model_copy(
        update={"caption": "Conflicting caption"}
    )

    with pytest.raises(ValueError, match="Conflicting"):
        VisualReferenceMerger.merge(
            [assets[0], changed], [], "dense", 3
        )


def test_strategy_mismatch(ranked):
    with pytest.raises(ValueError, match="strategy mismatch"):
        VisualReferenceMerger.merge(
            [], ranked, "bm25", 3
        )


def test_original_hits_not_mutated(assets, ranked):
    before = [hit.model_dump() for hit in ranked]

    VisualReferenceMerger.merge(
        assets[:1], ranked, "dense", 3
    )

    assert [hit.model_dump() for hit in ranked] == before


@pytest.mark.parametrize(
    "strategy", ["dense", "bm25", "hybrid_rrf"]
)
def test_exact_reference_all_strategies(assets, strategy):
    results = VisualReferenceMerger.merge(
        assets[:1], [], strategy, 3
    )

    assert results[0].strategy == strategy
    assert results[0].score is None
    assert results[0].exact_reference is True


def test_reject_fabricated_exact_score(assets):
    with pytest.raises(ValueError, match="fabricated"):
        VisualEvidenceHit(
            asset=assets[0],
            strategy="dense",
            rank=1,
            score=1.0,
            exact_reference=True,
        )


def test_reject_missing_ranked_score(assets):
    with pytest.raises(ValueError, match="requires a score"):
        VisualEvidenceHit(
            asset=assets[0],
            strategy="dense",
            rank=1,
            score=None,
        )
