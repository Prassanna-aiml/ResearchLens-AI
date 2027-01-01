from collections import Counter
from pathlib import Path

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "research_benchmark_v1.json"
)


@pytest.fixture(scope="module")
def benchmark():
    return EvaluationDatasetLoader().load(DATASET_PATH)


def test_benchmark_exists():
    assert DATASET_PATH.is_file()


def test_dataset_version(benchmark):
    assert benchmark.schema_version == 1
    assert benchmark.dataset_version == "1.0.0"


def test_reference_paper_count(benchmark):
    assert len(benchmark.papers) == 2


def test_reference_page_count(benchmark):
    assert sum(p.page_count for p in benchmark.papers) == 61


def test_total_questions(benchmark):
    assert len(benchmark.cases) == 50


def test_task_distribution(benchmark):
    assert Counter(c.task.value for c in benchmark.cases) == {
        "text": 20,
        "multimodal": 12,
        "agentic": 6,
        "comparison": 6,
        "abstention": 6,
    }


def test_unique_case_ids(benchmark):
    ids = [case.case_id for case in benchmark.cases]
    assert len(ids) == len(set(ids))


def test_total_evidence(benchmark):
    assert sum(len(c.evidence) for c in benchmark.cases) == 50


def test_total_expected_claims(benchmark):
    assert sum(len(c.expected_claims) for c in benchmark.cases) == 50


def test_answerable_cases(benchmark):
    cases = [c for c in benchmark.cases if c.expected_outcome.value == "answer"]

    assert len(cases) == 44

    for case in cases:
        assert case.reference_answer
        assert case.evidence
        assert case.expected_claims


def test_abstention_cases(benchmark):
    cases = [c for c in benchmark.cases if c.expected_outcome.value == "abstain"]

    assert len(cases) == 6

    for case in cases:
        assert not case.evidence
        assert not case.expected_claims
        assert case.reference_answer is None


def test_evidence_document_scope(benchmark):
    for case in benchmark.cases:
        for evidence in case.evidence:
            assert evidence.document_id in case.document_ids


def test_evidence_page_bounds(benchmark):
    page_counts = {paper.document_id: paper.page_count for paper in benchmark.papers}

    for case in benchmark.cases:
        for evidence in case.evidence:
            assert 1 <= evidence.page_number <= page_counts[evidence.document_id]


def test_claim_evidence_references(benchmark):
    for case in benchmark.cases:
        evidence_ids = {e.evidence_id for e in case.evidence}

        for claim in case.expected_claims:
            assert set(claim.evidence_ids) <= evidence_ids


def test_agentic_routing_distribution(benchmark):
    cases = [c for c in benchmark.cases if c.task.value == "agentic"]

    assert Counter(c.expected_tool for c in cases) == {
        "text_rag": 3,
        "multimodal_rag": 3,
    }


def test_multimodal_evidence(benchmark):
    for case in benchmark.cases:
        if case.task.value != "multimodal":
            continue

        assert any(
            e.modality.value in {"figure", "table"} and e.visual_label
            for e in case.evidence
        )


def test_comparison_document_coverage(benchmark):
    for case in benchmark.cases:
        if case.task.value != "comparison":
            continue

        assert len(case.document_ids) == 2
        assert case.comparison_dimensions

        assert {e.document_id for e in case.evidence} == set(case.document_ids)


def test_comparison_claim_isolation(benchmark):
    for case in benchmark.cases:
        if case.task.value != "comparison":
            continue

        evidence_map = {e.evidence_id: e.document_id for e in case.evidence}

        for claim in case.expected_claims:
            documents = {
                evidence_map[evidence_id] for evidence_id in claim.evidence_ids
            }

            assert len(documents) == 1
