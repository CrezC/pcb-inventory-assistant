"""Structured output for the LLM part matcher."""
from typing import Literal

from pydantic import BaseModel, Field


class MatchDecision(BaseModel):
    """What Claude returns for one messy line."""
    part_number: str | None = Field(
        description="The chosen part number, copied exactly from the candidate list, "
                    "or null if no candidate fits.")
    confidence: Literal["high", "medium", "low"] = Field(
        description="high: the text identifies exactly one candidate. medium: one candidate "
                    "is most likely but something (a typo, a missing detail) leaves doubt. "
                    "low: two or more candidates fit equally well, or none does.")
    reason: str = Field(description="One short sentence a stores clerk can read.")
