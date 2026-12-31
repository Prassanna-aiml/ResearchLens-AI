import pytest

from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.retry_policy import ResearchRetryPolicy
from app.agents.state import create_initial_state
from app.models.agent import (
    AgentEvidenceStatus,
    AgentRequest,
)


def make_state(
    top_k=5,
    max_attempts=3,
    attempts=1,
    evidence=AgentEvidenceStatus.INSUFFICIENT,
    query="Explain attention.",
    allow_visuals=True,
):
    request = AgentRequest(
        query=query,
        top_k=top_k,
        max_attempts=max_attempts,
        allow_visuals=allow_visuals,
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["attempts"] = attempts
    state["evidence_status"] = evidence

    return state


@pytest.mark.parametrize(
    ("initial", "attempts", "expected"),
    [
        (5, 0, 5),
        (5, 1, 10),
        (5, 2, 20),
        (15, 1, 20),
        (20, 2, 20),
        (1, 2, 4),
    ],
)
def test_top_k_expansion(
    initial,
    attempts,
    expected,
):
    assert (
        ResearchRetryPolicy.top_k_for_attempt(
            initial,
            attempts,
        )
        == expected
    )


@pytest.mark.parametrize(
    "evidence",
    [
        AgentEvidenceStatus.SUFFICIENT,
        AgentEvidenceStatus.INVALID,
        AgentEvidenceStatus.NOT_ASSESSED,
    ],
)
def test_non_retryable_evidence(evidence):
    state = make_state(evidence=evidence)

    result = ResearchRetryPolicy().decide(state)

    assert result.should_retry is False


@pytest.mark.parametrize(
    ("top_k", "attempts", "expected"),
    [
        (5, 1, True),
        (5, 2, True),
        (5, 3, False),
        (20, 1, False),
        (10, 2, False),
        (15, 1, True),
        (15, 2, False),
        (1, 2, True),
    ],
)
def test_retry_decisions(
    top_k,
    attempts,
    expected,
):
    state = make_state(
        top_k=top_k,
        attempts=attempts,
    )

    result = ResearchRetryPolicy().decide(state)

    assert result.should_retry is expected


def test_single_attempt_budget():
    state = make_state(max_attempts=1)

    result = ResearchRetryPolicy().decide(state)

    assert result.should_retry is False
    assert "Maximum" in result.reason


def test_no_completed_attempt():
    state = make_state(attempts=0)

    assert not ResearchRetryPolicy().decide(
        state
    ).should_retry


def test_missing_routing():
    state = make_state()
    state["routing"] = None

    assert not ResearchRetryPolicy().decide(
        state
    ).should_retry


def test_visual_permission_prevents_retry():
    state = make_state(
        query="Explain Figure 1.",
        allow_visuals=False,
    )

    result = ResearchRetryPolicy().decide(state)

    assert result.should_retry is False
    assert "disabled" in result.reason


def test_retry_preserves_original_state():
    state = make_state()

    original = state["request"].model_dump()

    result = ResearchRetryPolicy().decide(state)

    assert result.should_retry is True
    assert state["request"].model_dump() == original
    assert state["attempts"] == 1


def test_retry_reason_contains_expansion():
    state = make_state(top_k=5)

    result = ResearchRetryPolicy().decide(state)

    assert result.should_retry is True
    assert "5 to 10" in result.reason
