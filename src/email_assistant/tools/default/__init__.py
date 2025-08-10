"""Default tools for email assistant."""

from email_assistant.tools.default.calendar_tools import check_calendar_availability, schedule_meeting
from email_assistant.tools.default.email_tools import triage_email, write_email, Done
from email_assistant.tools.default.prompt_templates import (
    AGENT_TOOLS_PROMPT,
    HITL_MEMORY_TOOLS_PROMPT,
    HITL_TOOLS_PROMPT, 
    STANDARD_TOOLS_PROMPT
)

__all__ = [
    "triage_email", 
    "write_email",
    "check_calendar_availability",
    "schedule_meeting",
    "AGENT_TOOLS_PROMPT",
    "HITL_MEMORY_TOOLS_PROMPT",
    "HITL_TOOLS_PROMPT",
    "STANDARD_TOOLS_PROMPT"
]
