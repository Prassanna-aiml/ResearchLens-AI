import pytest

from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.retry_policy import ResearchRetryPolicy
from app.agents.state import create_initial_state
from app.agents.tools import ResearchToolExecutor
from app.agents.visual_retry import VisualRetrySchedule
from app.models.agent import AgentEvidenceStatus, AgentRequest


@pytest.mark.parametrize(
    ("attempts", "expected"),
    [
        (0, "dense"),
        (1, "hybrid_rrf"),
        (2, "bm25"),
    ],
)
def test_visual_strategy_schedule(attempts, expected):
    assert (
        VisualRetrySchedule.strategy_for_attempt(attempts)
        == expected
    )


@pytest.mark.parametrize(
    "attempts",
    [-1, 3, 10, True, False, 1.5, "1", None],
)
def test_invalid_visual_attempt(attempts):
    with pytest.raises(ValueError):
        VisualRetrySchedule.strategy_for_attempt(attempts)


@pytest.mark.parametrize(
    "strategy",
    ["dense", "hybrid_rrf", "bm25"],
)
def test_visual_strategy_forwarded(strategy):
    request = AgentRequest(
        query="Explain Figure 1.",
        document_ids=["doc-1"],
    )

    result = ResearchToolExecutor.build_multimodal_request(
        request=request,
        retrieval_query=request.query,
        visual_strategy=strategy,
    )

    assert result.visual_strategy == strategy
    assert result.query == request.query
    assert result.document_ids == request.document_ids
    assert result.visual_top_k == request.visual_top_k


def make_state(
    attempts=1,
    top_k=20,
    max_attempts=3,
    query="Explain Figure 1.",
):
    request = AgentRequest(
        query=query,
        top_k=top_k,
        max_attempts=max_attempts,
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["attempts"] = attempts
    state["evidence_status"] = AgentEvidenceStatus.INSUFFICIENT

    return state


def test_visual_retry_at_text_limit():
    result = ResearchRetryPolicy().decide(make_state())

    assert result.should_retry
    assert "dense to hybrid_rrf" in result.reason


def test_third_visual_strategy():
    result = ResearchRetryPolicy().decide(
        make_state(attempts=2)
    )

    assert result.should_retry
    assert "hybrid_rrf to bm25" in result.reason


def test_visual_attempt_budget_exhausted():
    result = ResearchRetryPolicy().decide(
        make_state(attempts=3)
    )

    assert not result.should_retry


def test_text_limit_still_prevents_text_retry():
    result = ResearchRetryPolicy().decide(
        make_state(query="Explain attention.")
    )

    assert not result.should_retry


def test_combined_retry_reason():
    result = ResearchRetryPolicy().decide(
        make_state(top_k=5)
    )

    assert result.should_retry
    assert "5 to 10" in result.reason
    assert "dense to hybrid_rrf" in result.reason


def test_retry_does_not_mutate_request():
    state = make_state(top_k=5)
    original = state["request"].model_dump()

    ResearchRetryPolicy().decide(state)

    assert state["request"].model_dump() == original
    assert state["attempts"] == 1
