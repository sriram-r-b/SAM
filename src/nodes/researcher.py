import json
from typing import List, Any
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from src.state import AgentState
from src.utils import invoke_llm, search_web

# Prompt for the Researcher Node
RESEARCHER_SYSTEM_PROMPT = """
You are an expert Technical Researcher. Your goal is to gather deep technical and business intelligence about {company_name}.
You must find information regarding:
1. Recent funding rounds or financial milestones.
2. The core technical stack (e.g., Python, FastAPI, React, Kubernetes, LLM frameworks).
3. Recent product launches or significant feature updates.
4. Potential technical challenges or bottlenecks (e.g., scaling issues, latency, infrastructure gaps).

Use the `search_web` tool to find this information. Be thorough but concise.
Summarize your findings into a coherent report.
"""

def research_node(state: AgentState) -> AgentState:
    """
    Researcher Node: Gathers technical context about the target company.
    """
    company_name = state["company_name"]
    domain = state.get("domain", "")
    
    # Initialize messages
    messages = [
        SystemMessage(content=RESEARCHER_SYSTEM_PROMPT.format(company_name=company_name)),
        HumanMessage(content=f"Conduct a technical research on {company_name} (Domain: {domain}).")
    ]
    
    # Available tools
    tools = [search_web]
    
    # Simple Tool-Calling Loop
    # We allow up to 3 turns of research
    for i in range(3):
        response = invoke_llm(messages, tools=tools)
        
        # Check if the LLM wants to call a tool
        if not response.tool_calls:
            # If no more tool calls, we have the final summary
            state["raw_research"] = response.content
            return state
            
        # Execute tool calls
        messages.append(response)
        for tool_call in response.tool_calls:
            if tool_call["name"] == "search_web":
                query = tool_call["args"]["query"]
                print(f"Researcher Tool Call: search_web('{query}')")
                tool_result = search_web.invoke(query)
                messages.append(ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=tool_result
                ))
            else:
                messages.append(ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=f"Error: Tool {tool_call['name']} not found."
                ))
    
    # Final summary request if we ended on tool calls
    if messages[-1].type == "tool":
        messages.append(HumanMessage(content="Based on the research above, provide a comprehensive technical report on the company."))
        response = invoke_llm(messages)
        state["raw_research"] = response.content
    else:
        state["raw_research"] = messages[-1].content

    return state
