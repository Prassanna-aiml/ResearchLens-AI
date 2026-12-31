import pytest

from app.agents.intent_classifier import (
    ResearchIntentClassifier,
)
from app.models.agent import (
    AgentIntent,
    AgentRequest,
    AgentTool,
)


@pytest.fixture
def classifier():
    return ResearchIntentClassifier()


@pytest.mark.parametrize(
    "query",
    [
        "Explain Figure 1.",
        "Explain FIGURE 2.",
        "What does Table 2 show?",
        "Compare Figures 1 and 2.",
        "Explain Fig. 3.",
        "Compare Tables 1 and 4.",
        "Describe the architecture diagram.",
        "Explain the performance chart.",
        "Interpret the attention heatmap.",
        "Describe the experimental plot.",
        "What does the illustration show?",
        "Analyze the graph in the paper.",
        "Explain the visualizations.",
        "Describe the visualisations.",
        "Analyze the images.",
        "Explain the visuals.",
    ],
)
def test_visual_intent(classifier, query):
    decision = classifier.classify(
        AgentRequest(query=query)
    )

    assert decision.intent == AgentIntent.VISUAL_RESEARCH
    assert decision.tool == AgentTool.MULTIMODAL_RAG
    assert decision.reason


@pytest.mark.parametrize(
    "query",
    [
        "Explain the Transformer architecture.",
        "Describe positional encoding.",
        "What are the limitations of this paper?",
        "Explain stable training.",
        "Describe configurable parameters.",
        "Explain the statistical results.",
        "Figure out how attention works.",
        "Explain graph neural networks.",
        "What are knowledge graphs?",
        "Explain graph theory.",
        "Describe graph algorithms.",
        "Explain computational graphs.",
        "Explain image classification.",
        "Describe image segmentation.",
        "Explain image recognition.",
        "What is image processing?",
        "Explain image generation.",
        "How do hash tables work?",
        "Explain database tables.",
        "Explain truth tables.",
        "Describe lookup tables.",
    ],
)
def test_text_intent(classifier, query):
    decision = classifier.classify(
        AgentRequest(query=query)
    )

    assert decision.intent == AgentIntent.TEXT_RESEARCH
    assert decision.tool == AgentTool.TEXT_RAG
    assert decision.reason


@pytest.mark.parametrize(
    "query",
    [
        "Explain Figure 1.",
        "Compare Figures 1 and 2.",
        "Explain the architecture diagram.",
        "What does Table 2 show?",
    ],
)
def test_visuals_disabled(classifier, query):
    decision = classifier.classify(
        AgentRequest(
            query=query,
            allow_visuals=False,
        )
    )

    assert decision.intent == AgentIntent.VISUAL_RESEARCH
    assert decision.tool == AgentTool.TEXT_RAG
    assert "disabled by user" in decision.reason


def test_text_intent_with_visuals_disabled(classifier):
    decision = classifier.classify(
        AgentRequest(
            query="Explain attention.",
            allow_visuals=False,
        )
    )

    assert decision.intent == AgentIntent.TEXT_RESEARCH
    assert decision.tool == AgentTool.TEXT_RAG


def test_multiple_explicit_references(classifier):
    decision = classifier.classify(
        AgentRequest(
            query="Compare Figures 1 and 2."
        )
    )

    assert "Figure 1" in decision.reason
    assert "Figure 2" in decision.reason


def test_reference_takes_priority(classifier):
    decision = classifier.classify(
        AgentRequest(
            query=(
                "Explain graph neural networks "
                "using Figure 1."
            )
        )
    )

    assert decision.tool == AgentTool.MULTIMODAL_RAG
    assert "Explicit visual references" in decision.reason


def test_visual_keyword_after_nonvisual_phrase(classifier):
    decision = classifier.classify(
        AgentRequest(
            query=(
                "Explain image classification "
                "using the architecture diagram."
            )
        )
    )

    assert decision.tool == AgentTool.MULTIMODAL_RAG
    assert "diagram" in decision.reason


def test_unicode_normalization(classifier):
    decision = classifier.classify(
        AgentRequest(
            query="Explain Ｆｉｇｕｒｅ １."
        )
    )

    assert decision.tool == AgentTool.MULTIMODAL_RAG
    assert "Figure 1" in decision.reason


def test_whitespace_normalization(classifier):
    normalized = classifier.normalize_query(
        "  Explain \n\t FIGURE   1.  "
    )

    assert normalized == "explain figure 1."


def test_classifier_does_not_modify_request(classifier):
    request = AgentRequest(
        query="Explain Figure 1.",
        document_ids=["doc-1"],
    )

    before = request.model_dump()

    classifier.classify(request)

    assert request.model_dump() == before


def test_classifier_is_deterministic(classifier):
    request = AgentRequest(
        query="Compare Figures 1 and 2."
    )

    first = classifier.classify(request)
    second = classifier.classify(request)

    assert first == second


def test_long_reference_list_reason_is_bounded(classifier):
    query = "Explain Figures " + ", ".join(
        str(number)
        for number in range(1, 300)
    )

    decision = classifier.classify(
        AgentRequest(
            query=query,
            allow_visuals=False,
        )
    )

    assert decision.tool == AgentTool.TEXT_RAG
    assert len(decision.reason) <= 1000
