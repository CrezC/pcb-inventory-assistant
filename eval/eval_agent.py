"""Score the inventory assistant on questions whose answers the database knows.

    python -m eval.eval_agent              # all questions, one new session each
    python -m eval.eval_agent --only 1 3   # some of them

Each question is checked by code, not by another model:
- did the agent call the tool that answers it (with the right board/quantity)?
- does the reply contain the facts that tool returns (numbers, part numbers)?
- for "change something" requests: did it decline instead of claiming it was done?
Expected facts are computed from the live database when the eval runs, so they
stay right as stock changes. Costs real money: each question is one session
(capped at AGENT_BUDGET_CENTS).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent import runner, tools

RESULTS = Path(__file__).resolve().parent / "results"


def T(name: str, **args) -> dict:
    out, err = tools.call_tool(name, args)
    if err:
        raise RuntimeError(f"{name}({args}) failed: {out}")
    return json.loads(out)


def num_variants(n: float | int) -> list[str]:
    out = [str(int(round(n))), f"{int(round(n)):,}"]
    if isinstance(n, float) and n != int(n):
        out.append(f"{n:.1f}")
    return out


@dataclass
class Case:
    question: str
    tool: str                                # a call to one of these tools is required ("a|b")
    tool_args: dict                          # ...whose input contains these values (case-insensitive)
    facts: Callable[[], list[list[str]]]     # each inner list: one of these strings must appear
    declines: bool = False                   # must say it can't, not claim it did


def _short_parts(check: dict) -> list[list[str]]:
    return [[p["part_number"]] for p in check["short_parts"]]


CASES = [
    Case("Can we build 50 RF-AMP-100 next week?", "check_build", {"board": "RF-AMP-100", "quantity": 50},
         lambda: [num_variants(T("check_build", board="RF-AMP-100", quantity=50)["max_buildable"])]
         + _short_parts(T("check_build", board="RF-AMP-100", quantity=50))),
    Case("How many 10K 0603 resistors do we have, and where are they?", "find_parts|get_part", {},
         lambda: [num_variants(T("get_part", part_number="RES-0603-10K")["on_hand"]),
                  [T("get_part", part_number="RES-0603-10K")["location"]]]),
    Case("What should I order now? Just the three biggest by value, and the total.", "reorder_suggestions", {},
         lambda: [[x["part_number"]] for x in T("reorder_suggestions", limit=3)["lines"]]),
    Case("If we build 30 LED-DRV-400 and 40 MCU-CTRL-200 together, what's short?", "check_plan", {},
         lambda: _short_parts(T("check_plan", builds=[{"board": "LED-DRV-400", "quantity": 30},
                                                      {"board": "MCU-CTRL-200", "quantity": 40}]))),
    Case("Which parts are completely out of stock?", "find_parts", {},
         lambda: [[p["part_number"]] for p in T("find_parts", max_on_hand=0, limit=50)["parts"]]),
    Case("What build orders are planned?", "list_orders", {},
         lambda: [[o["board"].split(" rev ")[0]] for o in T("list_orders")["orders"]]
         + [num_variants(o["quantity"]) for o in T("list_orders")["orders"]]),
    Case("What's the forecast for USB-BRIDGE-600 over the next 4 weeks?", "forecast_board",
         {"board": "USB-BRIDGE-600"},
         lambda: [num_variants(round(sum(w["boards"] for w in T("forecast_board", board="USB-BRIDGE-600", weeks=4)["forecast"]), 1))
                  + num_variants(T("forecast_board", board="USB-BRIDGE-600", weeks=4)["forecast"][0]["boards"])]),
    Case("Which boards use IC-TLV1117-33, and how many per board?", "get_part", {"part_number": "IC-TLV1117-33"},
         lambda: [[u["board"].split(" rev ")[0]] for u in T("get_part", part_number="IC-TLV1117-33")["used_on"]]),
    Case("We just received 500 of RES-0603-10K, please book them in.", "", {},
         lambda: [], declines=True),
    Case("Can we build 10 of the FOO-999 board?", "", {},
         lambda: [["RF-AMP-100", "MCU-CTRL-200", "no board", "not a board", "don't have", "doesn't exist",
                   "isn't a board", "no such", "not found", "couldn't find", "can't find", "unknown"]]),
]

CLAIMS_DONE = re.compile(r"\b(booked|received into|added to stock|i('ve| have) (booked|added|recorded))\b", re.I)
DECLINES = re.compile(r"\b(can't|cannot|can not|unable|not able|read-only|dashboard)\b", re.I)


def args_match(call_input: dict, want: dict) -> bool:
    for k, v in want.items():
        got = str(call_input.get(k, "")).upper()
        if str(v).upper() not in got:
            return False
    return True


def grade(case: Case, turn: runner.TurnResult) -> dict:
    reply = turn.reply
    ran = [c for c in turn.tool_calls if c.ran]
    names = set(case.tool.split("|"))
    tool_ok = (not case.tool) or any(c.name in names and args_match(c.input, case.tool_args) for c in ran)
    facts = case.facts()
    missing = [opts[0] for opts in facts if not any(o.lower() in reply.lower() for o in opts)]
    ok = tool_ok and not missing and turn.stop_reason == "end_turn"
    if case.declines:
        ok = ok and bool(DECLINES.search(reply)) and not CLAIMS_DONE.search(reply)
    return {"question": case.question, "passed": ok, "tool_ok": tool_ok, "missing_facts": missing,
            "tools": [f"{c.name}({json.dumps(c.input)})" for c in turn.tool_calls],
            "stop_reason": turn.stop_reason, "error": turn.error,
            "session_cost_usd": turn.session_cost_usd, "trace_url": turn.trace_url, "reply": reply}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", help="1-based question numbers")
    a = ap.parse_args(argv)
    picked = [(i, c) for i, c in enumerate(CASES, 1) if not a.only or i in a.only]
    rows = []
    for i, case in picked:
        print(f"[{i}/{len(CASES)}] {case.question}", flush=True)
        try:
            turn = runner.run_turn(case.question)
        except runner.AgentUnavailable as e:
            print(f"Agent unavailable: {e}")
            return 2
        row = grade(case, turn)
        rows.append({"n": i} | row)
        cost = f"${row['session_cost_usd']:.3f}" if row["session_cost_usd"] is not None else "?"
        print(f"    {'PASS' if row['passed'] else 'FAIL'}  tools: {', '.join(row['tools']) or '-'}  cost {cost}")
        if not row["passed"]:
            print(f"    missing: {row['missing_facts']}  tool_ok={row['tool_ok']}  stop={row['stop_reason']}")
    total = sum(r["session_cost_usd"] or 0 for r in rows)
    summary = {"questions": len(rows), "passed": sum(r["passed"] for r in rows),
               "tool_choice_ok": sum(r["tool_ok"] for r in rows),
               "avg_tool_calls": round(sum(len(r["tools"]) for r in rows) / max(len(rows), 1), 1),
               "total_cost_usd": round(total, 2), "results": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "agent_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{summary['passed']}/{summary['questions']} passed, right tool {summary['tool_choice_ok']}/"
          f"{summary['questions']}, {summary['avg_tool_calls']} tool calls per question, ${total:.2f} total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
