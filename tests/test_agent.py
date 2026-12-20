"""Phase 4: agent tools, the agent file, the session event loop (with a fake client), the API."""
import json
from contextlib import contextmanager
from datetime import datetime
from types import SimpleNamespace as NS

import anthropic
import httpx
import pytest

from agent import render, runner, tools


def run(name, **args):
    text, is_error = tools.call_tool(name, args)
    return json.loads(text), is_error


# --- tools -----------------------------------------------------------------------
def test_tools_answer_from_the_database(seeded):
    out, err = run("check_build", board="mcu-ctrl-200", quantity=5)
    assert not err and not out["can_build"] and out["max_buildable"] == 3
    assert [(x["part_number"], x["shortage"]) for x in out["short_parts"]] == [("IC-STM32F103C8T6", 2)]

    out, _ = run("get_bom", board="MCU-CTRL-200 rev A")
    assert {x["part_number"]: x["qty_per_board"] for x in out["lines"]}["RES-0603-10K"] == 10

    out, _ = run("find_parts", text="10k resistor 0603")
    assert out["parts"][0]["part_number"] == "RES-0603-10K"
    out, _ = run("find_parts", max_on_hand=10)
    assert [p["part_number"] for p in out["parts"]] == ["IC-STM32F103C8T6"]

    out, _ = run("get_part", part_number="res-0603-10k")
    assert out["used_on"] == [{"board": "MCU-CTRL-200 rev A", "qty_per_board": 10}]

    out, _ = run("check_plan", builds=[{"board": "1", "quantity": 2}, {"board": "MCU-CTRL-200", "quantity": 2}])
    assert not out["can_build"]                  # 4 MCUs needed, 3 in stock

    out, _ = run("overview")
    assert out["parts"] == 3 and out["boards"][0]["board"] == "MCU-CTRL-200 rev A"


def test_tool_errors_go_back_to_the_agent(seeded):
    out, err = run("get_bom", board="NOPE-1")
    assert err and "MCU-CTRL-200" in out["error"]       # lists the real boards
    assert run("check_build", board="MCU-CTRL-200", quantity=0)[1]
    assert run("no_such_tool")[1]
    assert run("get_part", part_number="X", bogus=1)[1]  # bad argument -> error, not a crash


def test_agent_file_is_up_to_date():
    assert render.AGENT_FILE.read_text(encoding="utf-8") == render.render(), \
        "agents/pcb-inventory.md is stale: run `python -m agent.render`, then `ant apply`"


def test_every_tool_is_read_only_and_auto_evaluated():
    for t in tools.TOOLS:
        d = t.definition()
        assert d["permission_policy"] == {"type": "auto"} and "Read-only" in d["description"]


# --- runner with a fake Managed Agents client ------------------------------------
NOW = datetime(2026, 12, 19)


def ev(type, id, **kw):
    return NS(type=type, id=id, processed_at=NOW, **kw)


def tool_use(id, name, perm, **inp):
    return ev("agent.custom_tool_use", id, name=name, input=inp, evaluated_permission=perm)


def text(id, s):
    return ev("agent.message", id, content=[NS(type="text", text=s)])


def idle(id, reason="end_turn", event_ids=()):
    return ev("session.status_idle", id, stop_reason=NS(type=reason, event_ids=list(event_ids)))


class FakeSessions:
    """Plays back scripted streams; records what the runner sends."""

    def __init__(self, streams, history=()):
        self.streams, self.history, self.sent, self.created = list(streams), list(history), [], []
        self.events = NS(stream=self._stream, send=self._send, list=lambda sid: iter(self.history))

    @contextmanager
    def _stream(self, sid):
        script = self.streams.pop(0)

        def gen():
            for item in script:
                if isinstance(item, Exception):
                    raise item
                yield item
        yield gen()

    def _send(self, sid, events):
        self.sent += events
        return NS(data=[NS(id="msg_1")] if events[0]["type"] == "user.message" else [])

    def create(self, **kw):
        self.created.append(kw)
        return NS(id="sesn_1")

    def retrieve(self, sid):
        return NS(usage=NS(list_cost=NS(amount="7", currency="USD")))


def fake_client(sessions):
    return NS(beta=NS(sessions=sessions))


@pytest.fixture()
def ids(monkeypatch):
    monkeypatch.setenv("PCB_AGENT_ID", "agent_1")
    monkeypatch.setenv("PCB_ENVIRONMENT_ID", "env_1")


def results(sessions):
    return {e["custom_tool_use_id"]: json.loads(e["content"][0]["text"])
            for e in sessions.sent if e["type"] == "user.custom_tool_result"}


def test_turn_runs_allowed_tools_and_returns_the_answer(seeded, ids):
    s = FakeSessions([[ev("user.message", "msg_1"),
                       tool_use("t1", "check_build", "allow", board="MCU-CTRL-200", quantity=5),
                       text("m1", "No: 3 of 5, short 2 x IC-STM32F103C8T6."), idle("i1")]])
    r = runner.run_turn("Can we build 5?", client=fake_client(s))
    assert r.session_id == "sesn_1" and r.stop_reason == "end_turn" and r.error is None
    assert r.reply.startswith("No: 3 of 5")
    assert results(s)["t1"]["max_buildable"] == 3
    assert r.tool_calls[0].ran and r.session_cost_usd == 0.07
    assert s.created[0]["budget"]["max_list_cost"] == {"amount": str(runner.BUDGET_CENTS), "currency": "USD"}
    assert s.sent[0]["type"] == "user.message"       # sent after the stream opened


def test_ask_is_confirmed_then_run_on_the_echo_and_deny_never_runs(seeded, ids):
    s = FakeSessions([[tool_use("t1", "overview", "ask"),
                       ev("user.tool_confirmation", "c1", tool_use_id="t1", result="allow"),
                       tool_use("t2", "get_bom", "deny", board="MCU-CTRL-200"),
                       text("m1", "ok"), idle("i1")]])
    r = runner.run_turn("hi", session_id="sesn_9", client=fake_client(s))
    conf = [e for e in s.sent if e["type"] == "user.tool_confirmation"]
    assert conf == [{"type": "user.tool_confirmation", "tool_use_id": "t1", "result": "allow"}]
    assert set(results(s)) == {"t1"}                 # t2 was denied: not run
    assert not s.created and r.session_id == "sesn_9"


def test_requires_action_idle_is_not_the_end(seeded, ids):
    s = FakeSessions([[tool_use("t1", "list_orders", None),
                       idle("i1", "requires_action", ["t1"]),   # no permission: run when listed
                       idle("i2", "requires_action", ["t1"]),   # listed again: run only once
                       text("m1", "No planned orders."), idle("i3")]])
    r = runner.run_turn("orders?", client=fake_client(s))
    assert [e["custom_tool_use_id"] for e in s.sent if e["type"] == "user.custom_tool_result"] == ["t1"]
    assert r.reply == "No planned orders."


def test_dropped_stream_replays_history_without_rerunning(seeded, ids):
    t1 = tool_use("t1", "overview", "allow")
    history = [ev("user.message", "old"), tool_use("t0", "overview", "allow"), idle("i0"),   # earlier turn
               ev("user.message", "msg_1"), t1, text("m1", "Answer."), idle("i1")]
    s = FakeSessions([[t1, anthropic.APIConnectionError(request=httpx.Request("GET", "http://x"))],
                      []], history=history)
    r = runner.run_turn("q", client=fake_client(s))
    assert r.reply == "Answer." and r.stop_reason == "end_turn"
    assert list(results(s)) == ["t1"]                # t1 ran once; the old turn's t0 never


def test_budget_reached_is_reported(seeded, ids):
    s = FakeSessions([[text("m1", "Partial"), idle("i1", "budget_reached")]])
    r = runner.run_turn("q", client=fake_client(s))
    assert r.stop_reason == "budget_reached" and "budget" in r.error


def test_not_set_up_raises_agent_unavailable(monkeypatch, tmp_path):
    monkeypatch.delenv("PCB_AGENT_ID", raising=False)
    monkeypatch.delenv("PCB_ENVIRONMENT_ID", raising=False)
    monkeypatch.setattr(runner, "LOCK_FILE", tmp_path / "missing.json")
    with pytest.raises(runner.AgentUnavailable, match="ant apply"):
        runner.agent_ids()


def test_ids_come_from_the_lock_file(monkeypatch, tmp_path):
    monkeypatch.delenv("PCB_AGENT_ID", raising=False)
    monkeypatch.delenv("PCB_ENVIRONMENT_ID", raising=False)
    lock = tmp_path / "claude-lock.json"
    lock.write_text(json.dumps({"resources": {runner.AGENT_KEY: {"id": "agent_x"},
                                              runner.ENV_KEY: {"id": "env_x"}}}))
    monkeypatch.setattr(runner, "LOCK_FILE", lock)
    assert runner.agent_ids() == ("agent_x", "env_x")


# --- API -------------------------------------------------------------------------
def test_api_chat(client, monkeypatch):
    seen = {}

    def fake_turn(message, session_id=None):
        seen.update(message=message, session_id=session_id)
        return runner.TurnResult("sesn_1", "Yes.", "end_turn")

    monkeypatch.setattr(runner, "run_turn", fake_turn)
    r = client.post("/agent/chat", json={"message": " Can we? ", "session_id": "sesn_1"})
    assert r.status_code == 200 and r.json()["reply"] == "Yes."
    assert seen == {"message": "Can we?", "session_id": "sesn_1"}


def test_api_chat_not_set_up_is_503(client, monkeypatch):
    def unavailable(*a, **k):
        raise runner.AgentUnavailable("Run ant apply first")

    monkeypatch.setattr(runner, "run_turn", unavailable)
    r = client.post("/agent/chat", json={"message": "hi"})
    assert r.status_code == 503 and "ant apply" in r.json()["detail"]
