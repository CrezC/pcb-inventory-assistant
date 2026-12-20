from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from agent import runner

router = APIRouter(prefix="/agent", tags=["assistant"])


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000,
                         examples=["Can we build 50 RF-AMP-100 next week?"])
    session_id: str | None = Field(None, description="Continue a chat; omit to start a new one.")


@router.post("/chat")
def chat(body: ChatIn):
    """Ask the inventory assistant a question in plain language.

    The agent (Claude Managed Agents) decides which read-only tools to call: stock,
    BOMs, build checks, orders, forecasts and reorder suggestions. Those tools run
    here, against this database. Pass the returned `session_id` back to ask a
    follow-up in the same chat. Each chat has a spend cap (AGENT_BUDGET_CENTS).
    Nothing is written to the database.
    """
    try:
        return runner.run_turn(body.message.strip(), body.session_id).as_dict()
    except runner.AgentUnavailable as e:
        raise HTTPException(503, str(e))
