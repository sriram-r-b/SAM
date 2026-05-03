import json
from langchain_core.messages import HumanMessage, SystemMessage
from src.state import AgentState
from src.utils import invoke_llm

REVIEWER_SYSTEM_PROMPT = """
You are a Senior Quality Assurance Judge for B2B outreach. Your task is to evaluate a drafted cold email.

CRITERIA:
1. Word Count: Must be < 150 words.
2. Tone: Professional, developer-to-developer, no "AI-speak" (e.g., avoid "delve", "testament").
3. Proof of Work: Must include valid URLs for the portfolio and source code.
4. STRICT GUARDRAIL: Verify that the [COMPANY_NAME] and [TARGET_NAME] used in the draft align with the provided names (allow possessives or first-name basis if appropriate, but company must be accurate).


INPUT:
- Company Name: {company_name}
- Target Name: {target_name}
- Draft Email: {draft_email}

OUTPUT FORMAT:
Your response must be a valid JSON object with two keys:
{{
  "passed": boolean (true if all criteria met),
  "review_feedback": "Detailed feedback if failed, or 'Looks great' if passed."
}}
"""

def reviewer_node(state: AgentState) -> AgentState:
    """
    Reviewer Node: Evaluates the draft for quality and hallucinations.
    """
    messages = [
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT.format(
            company_name=state["company_name"],
            target_name=state["target_name"],
            draft_email=state["draft_email"]
        )),
        HumanMessage(content="Evaluate the draft.")
    ]
    
    try:
        # Use a reasoning model for judging
        response = invoke_llm(messages, temperature=0.0)
        
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:-3].strip()
        elif content.startswith("```"):
            content = content[3:-3].strip()
            
        review = json.loads(content)
        
        # Note: In LangGraph, passed/failed would drive a conditional edge.
        # Here we just populate the feedback.
        state["review_feedback"] = review.get("review_feedback", "No feedback provided.")
        
        # We can use a temporary flag in the state dictionary if needed for the graph logic later
        state["passed_review"] = review.get("passed", False)
        
    except Exception as e:
        state["review_feedback"] = f"Reviewer Node failed to parse: {e}"
        state["passed_review"] = False

    return state
