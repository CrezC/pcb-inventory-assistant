"""Run one chat turn on a Managed Agents session, answering the agent's tool calls locally.

    Anthropic (agent loop)                     this process
    ----------------------                     ------------
    user.message           <-------------------  send the question
    agent.custom_tool_use  ------------------->  run the tool (agent/tools.py) against SQLite
    user.custom_tool_result <------------------  send its JSON result
    agent.message          ------------------->  collect the answer
    session.status_idle (end_turn)  ---------->  done

The agent and environment are created once with `ant apply` (IDs in claude-lock.json);
each chat is one session, so follow-up questions keep their context.

Following the event-loop rules for custom tools:
- open the stream before sending, and on a dropped stream reconnect and replay the
  session's history, skipping events already handled;
- run a call when its `evaluated_permission` is `allow`; on `ask`, confirm it (every
  tool is read-only) and run it once the server echoes the confirmation; never run
  a `deny`; a call with no permission runs only when an idle event lists it;
- run each call once, and stop at an idle whose stop reason isn't `requires_action`.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import anthropic

from agent import tools
from llm.matcher import _load_dotenv

ROOT = Path(__file__).resolve().parent.parent
LOCK_FILE = ROOT / "claude-lock.json"
AGENT_KEY = "./agents/pcb-inventory.md"
ENV_KEY = "./environments/pcb-inventory.yaml"
# Hard cap per chat session, in US cents at list price (the platform enforces it).
BUDGET_CENTS = int(os.getenv("AGENT_BUDGET_CENTS", "100"))
TURN_TIMEOUT_S = float(os.getenv("AGENT_TURN_TIMEOUT_S", "240"))
WORKSPACE = os.getenv("ANTHROPIC_WORKSPACE", "default")

_load_dotenv()


class AgentUnavailable(Exception):
    """Not set up (no agent IDs), no credentials, or no network: the caller shows a hint."""


@dataclass
class ToolCall:
    name: str
    input: dict
    permission: str | None
    ran: bool = False
    is_error: bool = False
    result_preview: str = ""


@dataclass
class TurnResult:
    session_id: str
    reply: str
    stop_reason: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    session_cost_usd: float | None = None
    error: str | None = None
    trace_url: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def agent_ids() -> tuple[str, str]:
    """(agent_id, environment_id): env vars win, else claude-lock.json from `ant apply`."""
    agent_id, env_id = os.getenv("PCB_AGENT_ID"), os.getenv("PCB_ENVIRONMENT_ID")
    if not (agent_id and env_id) and LOCK_FILE.exists():
        res = json.loads(LOCK_FILE.read_text(encoding="utf-8")).get("resources", {})
        agent_id = agent_id or res.get(AGENT_KEY, {}).get("id")
        env_id = env_id or res.get(ENV_KEY, {}).get("id")
    if not (agent_id and env_id):
        raise AgentUnavailable(
            "The agent isn't set up yet. Run `ant apply agents/pcb-inventory.md "
            "environments/pcb-inventory.yaml` once from the project folder.")
    return agent_id, env_id


@lru_cache
def get_client() -> anthropic.Anthropic:
    try:
        return anthropic.Anthropic(max_retries=5)
    except TypeError as e:          # no credentials found at all
        raise AgentUnavailable(f"No Anthropic credentials: {e}") from e


def trace_url(session_id: str) -> str:
    return f"https://platform.claude.com/workspaces/{WORKSPACE}/agents/sessions/{session_id}"


def new_session(client: anthropic.Anthropic) -> str:
    agent_id, env_id = agent_ids()
    kwargs = dict(
        agent=agent_id, environment_id=env_id, title="PCB inventory chat",
        budget={"type": "limit", "max_list_cost": {"amount": str(BUDGET_CENTS), "currency": "USD"}},
        async_tools={"type": "enabled"},
    )
    try:
        return client.beta.sessions.create(**kwargs).id
    except anthropic.BadRequestError as e:
        if "async_tools_unsupported" not in str(e):
            raise
        kwargs.pop("async_tools")
        return client.beta.sessions.create(**kwargs).id


class _Turn:
    """State of one turn, rebuilt safely from events (live or replayed)."""

    def __init__(self, client: anthropic.Anthropic, session_id: str):
        self.client, self.session_id = client, session_id
        self.message_id: str | None = None   # our user.message; earlier history is ignored
        self.started = False
        self.seen: set[str] = set()
        self.calls: dict[str, ToolCall] = {}
        self.closed: set[str] = set()        # calls with a result (ours or the server's)
        self.confirmed: set[str] = set()     # calls we allowed, waiting for the echo
        self.texts: list[str] = []
        self.done = False
        self.stop_reason: str | None = None
        self.errors: list[str] = []

    def send(self, event: dict) -> None:
        self.client.beta.sessions.events.send(self.session_id, events=[event])

    def run(self, call_id: str) -> None:
        call = self.calls[call_id]
        if call_id in self.closed or call.ran:
            return
        text, is_error = tools.call_tool(call.name, call.input)
        call.ran, call.is_error, call.result_preview = True, is_error, text[:300]
        self.closed.add(call_id)
        self.send({"type": "user.custom_tool_result", "custom_tool_use_id": call_id,
                   "content": [{"type": "text", "text": text}], "is_error": is_error})

    def handle(self, ev) -> None:
        if ev.type == "user.message":
            if self.message_id is None or ev.id == self.message_id:
                self.started = True
            return
        if not self.started:
            return                           # an earlier turn of this session
        if ev.id in self.seen:
            return
        if ev.type == "user.tool_confirmation" and getattr(ev, "processed_at", None) is None:
            return                           # only queued; wait for the processed echo
        self.seen.add(ev.id)
        match ev.type:
            case "agent.message":
                self.texts += [b.text for b in ev.content if b.type == "text"]
            case "agent.custom_tool_use":
                self.calls[ev.id] = ToolCall(ev.name, dict(ev.input), ev.evaluated_permission)
                if ev.evaluated_permission == "allow":
                    self.run(ev.id)
                elif ev.evaluated_permission == "ask":
                    # Our rule: every tool is read-only, so a known tool is allowed.
                    ok = ev.name in tools.BY_NAME
                    if ok:
                        self.confirmed.add(ev.id)
                    self.send({"type": "user.tool_confirmation", "tool_use_id": ev.id,
                               "result": "allow" if ok else "deny"})
            case "user.tool_confirmation":
                if ev.tool_use_id in self.confirmed and ev.result == "allow" and ev.tool_use_id in self.calls:
                    self.run(ev.tool_use_id)
            case "user.custom_tool_result":
                self.closed.add(ev.custom_tool_use_id)
            case "session.error":
                self.errors.append(getattr(ev.error, "message", None) or ev.error.type)
            case "session.status_idle":
                if ev.stop_reason.type == "requires_action":
                    for cid in ev.stop_reason.event_ids:
                        call = self.calls.get(cid)
                        if call and call.permission is None:
                            self.run(cid)
                else:
                    self.done, self.stop_reason = True, ev.stop_reason.type
            case "session.status_terminated":
                self.done, self.stop_reason = True, "terminated"

    def replay(self) -> None:
        """After a dropped stream: handle this turn's events from the history, once each."""
        events = list(self.client.beta.sessions.events.list(self.session_id))
        starts = [i for i, ev in enumerate(events) if ev.type == "user.message"
                  and (self.message_id is None or ev.id == self.message_id)]
        if not starts:
            return                           # our message isn't in the history yet
        self.started = True
        for ev in events[starts[-1] + 1:]:
            self.handle(ev)
            if self.done:
                return


def _cost(client: anthropic.Anthropic, session_id: str) -> float | None:
    try:
        usage = client.beta.sessions.retrieve(session_id).usage
        return int(usage.list_cost.amount) / 100 if usage and usage.list_cost else None
    except (anthropic.APIError, AttributeError, TypeError, ValueError):
        return None


def run_turn(message: str, session_id: str | None = None,
             client: anthropic.Anthropic | None = None, timeout_s: float = TURN_TIMEOUT_S) -> TurnResult:
    """Ask one question (a new session if session_id is None) and wait for the answer."""
    try:
        client = client or get_client()
        session_id = session_id or new_session(client)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
            anthropic.APIConnectionError) as e:
        raise AgentUnavailable(str(e)) from e

    turn = _Turn(client, session_id)
    deadline = time.monotonic() + timeout_s
    sent = False
    while not turn.done:
        if time.monotonic() > deadline:
            turn.errors.append(f"No answer within {timeout_s:.0f} s; the turn was interrupted.")
            try:
                turn.send({"type": "user.interrupt"})
            except anthropic.APIError:
                pass
            break
        try:
            # Stream first, then send, so no early event is missed.
            with client.beta.sessions.events.stream(session_id) as stream:
                if not sent:
                    resp = client.beta.sessions.events.send(session_id, events=[{
                        "type": "user.message", "content": [{"type": "text", "text": message}]}])
                    sent = True
                    turn.message_id = resp.data[0].id if resp.data else None
                    # The stream opened before the send, and the previous turn had ended,
                    # so everything it delivers from here belongs to this turn.
                    turn.started = True
                else:
                    turn.replay()            # catch up on what the dropped stream missed
                for ev in stream:
                    turn.handle(ev)
                    if turn.done or time.monotonic() > deadline:
                        break
        except anthropic.APIStatusError as e:
            if 400 <= e.status_code < 500 and e.status_code not in (408, 409, 429):
                raise
            time.sleep(1)
        except anthropic.APIConnectionError:
            time.sleep(1)

    if turn.stop_reason == "budget_reached":
        turn.errors.append(f"This chat reached its ${BUDGET_CENTS / 100:.2f} budget; start a new chat.")
    elif turn.stop_reason == "refusal":
        turn.errors.append("The model declined to answer this one.")
    return TurnResult(session_id=session_id, reply="\n\n".join(turn.texts).strip(),
                      stop_reason=turn.stop_reason, tool_calls=list(turn.calls.values()),
                      session_cost_usd=_cost(client, session_id),
                      error=" ".join(turn.errors) or None, trace_url=trace_url(session_id))
