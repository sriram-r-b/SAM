import json
import os
from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from src.state import AgentState
from src.utils import invoke_llm

STRATEGIST_SYSTEM_PROMPT = """
You are an Elite Technical Strategist. Your task is to analyze technical research about a company and map it to a candidate's profile using two frameworks:

1. **E-NEEDS (Existing Difficulties & New Emergencies):** 
   - Identify 1-2 critical business or technical triggers. 
   - New Emergencies: Recent funding, new product launches, rapid scaling needs.
   - Existing Difficulties: Technical debt, latency issues, agent orchestration challenges.

2. **STEEKQ (Skills, Talent, Education, Experience, Knowledge, Qualities):**
   - Selectively retrieve elements from the Candidate Profile that solve the identified E-NEEDS.
   - Do not list everything; only what is highly relevant to the identified gaps.

CANDIDATE PROFILE:
{candidate_profile}

OUTPUT FORMAT:
Your response must be a valid JSON object with exactly two keys:
{{
  "identified_eneeds": "A concise description of the 1-2 triggers found.",
  "mapped_steekq": "Specific points from the candidate profile that solve those needs."
}}
"""

def strategist_node(state: AgentState) -> AgentState:
    """
    Strategist Node: Identifies E-NEEDS and maps STEEKQ based on research.
    """
    raw_research = state.get("raw_research", "")
    if not raw_research:
        state["review_feedback"] = "Error: No raw research found for Strategist Node."
        return state

    # Load candidate profile
    profile_path = os.path.join(os.path.dirname(__file__), "../../data/candidate_profile.json")
    try:
        with open(profile_path, "r") as f:
            candidate_profile = f.read()
    except Exception as e:
        candidate_profile = "Error loading profile: " + str(e)

    # Prepare prompt
    messages = [
        SystemMessage(content=STRATEGIST_SYSTEM_PROMPT.format(candidate_profile=candidate_profile)),
        HumanMessage(content=f"Analyze this research and map the strategy:\n\n{raw_research}")
    ]

    try:
        # Use a model with good reasoning (Gemma 4 or similar from the pool)
        response = invoke_llm(messages, temperature=0.2)
        
        # Clean response if it contains markdown code blocks
        content = response.content.strip()
        
        # Strip <think> tags if present
        import re
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        
        if content.startswith("```json"):
            content = content[7:-3].strip()
        elif content.startswith("```"):
            content = content[3:-3].strip()
            
        # JSON Repair: Escape literal newlines within strings if necessary
        try:
            strategy = json.loads(content)
        except json.JSONDecodeError:
            # Try to fix common issues: unescaped newlines
            import re
            fixed_content = re.sub(r'("(?:[^"\\]|\\.)*")', lambda m: m.group(1).replace('\n', '\\n'), content)
            strategy = json.loads(fixed_content)
        
        state["identified_eneeds"] = strategy.get("identified_eneeds", "")
        state["mapped_steekq"] = strategy.get("mapped_steekq", "")
        
    except Exception as e:
        print(f"Strategist Node Error: {e}")
        # Fallback: Use the raw content if JSON fails, so Writer has SOMETHING
        state["identified_eneeds"] = f"Technical scaling and latency challenges (Raw: {content[:200]}...)"
        state["mapped_steekq"] = "Skills in scalable systems and latency optimization."
        state["review_feedback"] = f"Strategist Node failed to parse LLM output: {e}"

    return state
