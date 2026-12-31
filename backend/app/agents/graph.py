from langgraph.graph import END, START, StateGraph

from app.agents.adaptive_nodes import AdaptiveResearchNodes
from app.agents.state import AgentState


def build_research_graph(
    nodes: AdaptiveResearchNodes | None = None,
):
    """Build the adaptive research execution graph."""

    if nodes is None:
        nodes = AdaptiveResearchNodes()

    builder = StateGraph(AgentState)

    builder.add_node(
        "classify",
        nodes.classify,
    )

    builder.add_node(
        "execute_text",
        nodes.execute_text,
    )

    builder.add_node(
        "execute_multimodal",
        nodes.execute_multimodal,
    )

    builder.add_node(
        "assess_evidence",
        nodes.assess_evidence,
    )

    builder.add_node(
        "correct_retrieval",
        nodes.correct_retrieval,
    )

    builder.add_node(
        "finalize",
        nodes.finalize,
    )

    execution_routes = {
        "execute_text": "execute_text",
        "execute_multimodal": "execute_multimodal",
    }

    builder.add_edge(
        START,
        "classify",
    )

    builder.add_conditional_edges(
        "classify",
        nodes.route,
        execution_routes,
    )

    builder.add_edge(
        "execute_text",
        "assess_evidence",
    )

    builder.add_edge(
        "execute_multimodal",
        "assess_evidence",
    )

    builder.add_conditional_edges(
        "assess_evidence",
        nodes.route_after_assessment,
        {
            "correct_retrieval": "correct_retrieval",
            "finalize": "finalize",
        },
    )

    builder.add_conditional_edges(
        "correct_retrieval",
        nodes.route,
        execution_routes,
    )

    builder.add_edge(
        "finalize",
        END,
    )

    return builder.compile()
