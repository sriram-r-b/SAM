from typing import Literal
from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.nodes.researcher import research_node
from src.nodes.strategist import strategist_node
from src.nodes.writer import writer_node
from src.nodes.reviewer import reviewer_node
from src.utils import upload_to_approval_sheet

def hitl_node(state: AgentState) -> AgentState:
    """
    HITL Node: Uploads the final draft to Google Sheets for manual approval.
    """
    result = upload_to_approval_sheet(state)
    print(f"HITL Node: {result}")
    return state

def should_continue(state: AgentState) -> Literal["hitl", "writer"]:
    """
    Conditional edge logic: Decide whether to proceed to HITL or retry the draft.
    Max 3 retries.
    """
    if state.get("passed_review"):
        return "hitl"
    
    retry_count = state.get("retry_count", 0)
    if retry_count >= 3:
        print(f"Max retries ({retry_count}) reached. Proceeding to HITL anyway for manual fix.")
        return "hitl"
    
    return "writer"

def writer_node_with_retry(state: AgentState) -> AgentState:
    """Wrapper to increment retry count."""
    state["retry_count"] = state.get("retry_count", 0) + 1
    return writer_node(state)

def create_graph():
    """
    Creates the LangGraph workflow.
    """
    workflow = StateGraph(AgentState)

    # Add Nodes
    workflow.add_node("researcher", research_node)
    workflow.add_node("strategist", strategist_node)
    workflow.add_node("writer", writer_node_with_retry)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("hitl", hitl_node)

    # Set Entry Point
    workflow.set_entry_point("researcher")

    # Add Edges
    workflow.add_edge("researcher", "strategist")
    workflow.add_edge("strategist", "writer")
    workflow.add_edge("writer", "reviewer")

    # Add Conditional Edges
    workflow.add_conditional_edges(
        "reviewer",
        should_continue,
        {
            "hitl": "hitl",
            "writer": "writer"
        }
    )

    # End
    workflow.add_edge("hitl", END)

    return workflow.compile()

# Unified app instance
app = create_graph()
