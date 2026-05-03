import json
import os
import re
from langchain_core.messages import HumanMessage, SystemMessage
from src.state import AgentState
from src.utils import invoke_llm

WRITER_SYSTEM_PROMPT = """
SYSTEM:
You are **SAM (Sriram's Autonomous Messenger)**, an advanced AI agent built by Sriram. Your goal is to recommend Sriram for high-leverage engineering roles at {company_name} by writing to {target_name}.

INPUT STATE:
- Identified E-NEEDS (Their Problem): {identified_eneeds}
- Mapped STEEKQ (Our Solution): {mapped_steekq}
- Target Persona: Highly technical CTO/Founder, allergic to generic sales pitches.

NARRATIVE STRUCTURE (The "Recommendation" Framework):
1. **The Hook (Achievement)**: Start by acknowledging a recent achievement or milestone of {company_name} identified in the research.
2. **The Bridge (The Challenge)**: Transition into the technical complexities or challenges that naturally follow such a milestone (using the E-NEEDS found).
3. **The Solution (Sriram)**: Recommend Sriram as the ideal engineer to tackle these specific problems. Mention his relevant skills/experience (from STEEKQ) as the solution.
4. **The Proof**: 
   - Portfolio: {portfolio_url}
   - Source Code (SAM's code): "curious to know how i work, checkout my code here: {github_url}"
5. **The Call to Action**: Ask if they are open to a 15-minute technical sync with Sriram. Provide the calendar link: {calendar_url}

OUTPUT FORMAT:
Your response must be a valid JSON object with exactly three keys.
**CRITICAL: DO NOT include "Subject:" lines. DO NOT use raw headings like "E-NEEDS Match". Write it as a seamless, professional letter.**

{{
  "initial_email": "The full narrative recommendation. Start with 'Hi {target_name},'. End with: 'Best,\\nSAM (Sriram's Autonomous Messenger)'.",
  "followup_1": "A brief 1-2 sentence reminder about Sriram's specific fit for their current challenges.",
  "followup_2": "A final check-in."
}}

CONSTRAINTS:
- KEEP IT UNDER 150 WORDS.
- Use a "builder-to-builder" tone.
- Avoid fluff words: synergy, revolutionize, testament, delve, landscape.
- DO NOT use generic openings ("I hope this email finds you well").
"""

def robust_json_load(content: str):
    """
    Attempts to load JSON, fixing common LLM errors like raw newlines in strings.
    """
    content = content.strip()
    # Strip <think> tags
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    # Clean markdown
    if content.startswith("```json"):
        content = content[7:-3].strip()
    elif content.startswith("```"):
        content = content[3:-3].strip()
        
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Fix raw newlines inside quoted strings
        # This regex matches content inside double quotes
        def escape_newlines(match):
            return match.group(0).replace('\n', '\\n').replace('\r', '\\r')
        
        fixed = re.sub(r'("(?:[^"\\]|\\.)*")', escape_newlines, content)
        # Remove any actual newlines outside of strings to flatten the JSON
        fixed = re.sub(r'\n(?=(?:[^"]*"[^"]*")*[^"]*$)', ' ', fixed)
        return json.loads(fixed)

def writer_node(state: AgentState) -> AgentState:
    """
    Writer Node: Drafts the outreach sequence using the narrative recommendation framework.
    """
    calendar_url = os.environ.get("CALENDAR_URL", "[[CALENDAR_URL_MISSING]]")
    github_url = os.environ.get("GITHUB_REPO_URL", "[[GITHUB_URL_MISSING]]")
    portfolio_url = os.environ.get("PORTFOLIO_URL", "[[PORTFOLIO_URL_MISSING]]")

    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT.format(
            target_name=state["target_name"],
            company_name=state["company_name"],
            identified_eneeds=state["identified_eneeds"],
            mapped_steekq=state["mapped_steekq"],
            calendar_url=calendar_url,
            github_url=github_url,
            portfolio_url=portfolio_url
        )),
        HumanMessage(content="Draft the recommendation sequence now.")
    ]
    
    try:
        response = invoke_llm(messages, temperature=0.3)
        content = response.content
        
        sequence = robust_json_load(content)
        
        # Cleanup: Remove accidental 'Subject:' lines and ensure 'Hi'
        for key in ["initial_email", "followup_1", "followup_2"]:
            val = str(sequence.get(key, ""))
            if "subject:" in val.lower():
                val = re.sub(r"(?i)subject:.*?\n+", "", val).strip()
            
            if not val.lower().startswith("hi"):
                val = f"Hi {state['target_name']},\n\n" + val
                
            sequence[key] = val

        state["draft_email"] = sequence.get("initial_email")
        state["draft_f1"] = sequence.get("followup_1")
        state["draft_f2"] = sequence.get("followup_2")
        
    except Exception as e:
        print(f"Writer Node Error: {e}")
        state["draft_email"] = content
        state["draft_f1"] = ""
        state["draft_f2"] = ""
        state["review_feedback"] = f"Error: Writer failed to output valid JSON: {e}"

    return state
