from typing import TypedDict, Optional, List
from pydantic import BaseModel, Field

class AgentState(TypedDict):
    """
    Represents the state of our multi-agent system.
    This is used by LangGraph to pass information between nodes.
    """
    company_name: str
    domain: Optional[str]
    target_name: str
    target_email: str
    raw_research: Optional[str]
    identified_eneeds: Optional[str]
    mapped_steekq: Optional[str]
    draft_email: Optional[str]
    draft_f1: Optional[str]
    draft_f2: Optional[str]
    review_feedback: Optional[str]
    dispatch_status: Optional[str]
    retry_count: int

class OutreachState(BaseModel):
    """
    Pydantic version of the state for validation and potential future API use.
    """
    company_name: str = Field(..., description="The name of the target company")
    domain: Optional[str] = Field(None, description="The domain of the target company")
    target_name: str = Field(..., description="The name of the target person (CTO/Founder)")
    target_email: str = Field(..., description="The email address of the target")
    raw_research: Optional[str] = Field(None, description="Raw research data gathered by the Researcher Node")
    identified_eneeds: Optional[str] = Field(None, description="Identified E-NEEDS (Existing Difficulties and New Emergencies)")
    mapped_steekq: Optional[str] = Field(None, description="Mapped STEEKQ (Skills, Talent, Education, Experience, Knowledge, Qualities)")
    draft_email: Optional[str] = Field(None, description="The drafted email content")
    draft_f1: Optional[str] = Field(None, description="The drafted first follow-up (reminder)")
    draft_f2: Optional[str] = Field(None, description="The drafted second follow-up (reminder)")
    review_feedback: Optional[str] = Field(None, description="Feedback from the Reviewer Node")
    dispatch_status: Optional[str] = Field(None, description="Status of the email dispatch")
    retry_count: int = Field(0, description="Number of retries for the writer node")
