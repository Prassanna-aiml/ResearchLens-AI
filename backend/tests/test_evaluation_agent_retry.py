import pytest

from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.retry_policy import ResearchRetryPolicy
from app.agents.state import create_initial_state
from app.agents.visual_retry import VisualRetrySchedule
from app.models.agent import AgentEvidenceStatus, AgentRequest


def build_state(
    query="Explain positional encoding.",
    attempts=1,
    max_attempts=3,
    top_k=5,
    allow_visuals=True,
    evidence_status=AgentEvidenceStatus.INSUFFICIENT,
):
    request = AgentRequest(
        query=query,
        max_attempts=max_attempts,
        top_k=top_k,
        allow_visuals=allow_visuals,
    )

    state = create_initial_state(request)
    state["routing"] = ResearchIntentClassifier().classify(request)
    state["attempts"] = attempts
    state["evidence_status"] = evidence_status

    return state


@pytest.mark.parametrize(
    ("completed", "expected"),
    [(0, 5), (1, 10), (2, 20), (3, 20)],
)
def test_text_expansion(completed, expected):
    assert ResearchRetryPolicy.top_k_for_attempt(5, completed) == expected


@pytest.mark.parametrize(
    ("completed", "expected"),
    [
        (0, "dense"),
        (1, "hybrid_rrf"),
        (2, "bm25"),
    ],
)
def test_visual_strategy_schedule(completed, expected):
    assert VisualRetrySchedule.strategy_for_attempt(completed) == expected


def test_retry_after_insufficient_evidence():
    decision = ResearchRetryPolicy().decide(build_state())

    assert decision.should_retry
    assert "5 to 10" in decision.reason


def test_retry_budget_exhausted():
    decision = ResearchRetryPolicy().decide(build_state(attempts=3))

    assert not decision.should_retry


@pytest.mark.parametrize(
    "status",
    [
        AgentEvidenceStatus.SUFFICIENT,
        AgentEvidenceStatus.INVALID,
        AgentEvidenceStatus.NOT_ASSESSED,
    ],
)
def test_retry_disallowed_status(status):
    decision = ResearchRetryPolicy().decide(build_state(evidence_status=status))

    assert not decision.should_retry


def test_text_retrieval_saturated():
    decision = ResearchRetryPolicy().decide(build_state(top_k=20))

    assert not decision.should_retry


def test_visual_retry_when_text_saturated():
    decision = ResearchRetryPolicy().decide(
        build_state(
            query="Explain Figure 1.",
            top_k=20,
        )
    )

    assert decision.should_retry
    assert "dense to hybrid_rrf" in decision.reason


def test_second_visual_retry():
    decision = ResearchRetryPolicy().decide(
        build_state(
            query="Explain Figure 1.",
            attempts=2,
        )
    )

    assert decision.should_retry
    assert "hybrid_rrf to bm25" in decision.reason


def test_visual_disabled():
    decision = ResearchRetryPolicy().decide(
        build_state(
            query="Explain Figure 1.",
            allow_visuals=False,
        )
    )

    assert not decision.should_retry


def test_no_completed_attempt():
    decision = ResearchRetryPolicy().decide(build_state(attempts=0))

    assert not decision.should_retry
