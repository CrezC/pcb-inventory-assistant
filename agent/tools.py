"""The agent's tools: read-only questions about stock, BOMs, builds, forecasts and reorders.

Each tool is a plain function over a database session that returns JSON-able data.
They wrap the services from phases 1-3, so the agent sees the same numbers as the
API and the dashboard. None of them change the database.

`TOOLS` is the single source for the tool definitions: `python -m agent.render`
writes them into agents/pcb-inventory.md, which `ant apply` syncs to the agent.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.db import SessionLocal
from app.models import Board, BOMLine, Order, Part, StockMovement
from app.services import forecasting, reorder, shortage
from llm.retrieval import Retriever, rule_decision

MAX_ROWS = 50


class ToolError(Exception):
    """A problem the agent can fix (unknown board, bad argument): sent back as an error result."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]

    def definition(self) -> dict:
        return {"type": "custom", "name": self.name, "description": self.description,
                "input_schema": self.input_schema,
                # Read-only tools; the server evaluates each call (see README, Phase 4).
                "permission_policy": {"type": "auto"}}


# --- helpers -----------------------------------------------------------------
def _board(db: Session, ref: str | int) -> Board:
    """Find a board by id, name ("RF-AMP-100") or name + revision ("RF-AMP-100 rev A")."""
    q = select(Board).options(selectinload(Board.bom_lines).selectinload(BOMLine.part))
    text = str(ref).strip()
    if text.isdigit():
        board = db.scalar(q.where(Board.id == int(text)))
    else:
        name, _, rev = text.upper().replace(" REV ", " ").partition(" ")
        q = q.where(func.upper(Board.name) == name)
        if rev:
            q = q.where(func.upper(Board.revision) == rev.strip())
        board = db.scalars(q.order_by(Board.revision.desc())).first()
    if board is None:
        names = ", ".join(f"{b.name} (id {b.id})" for b in db.scalars(select(Board)))
        raise ToolError(f"No board {ref!r}. Boards: {names}")
    return board


def _part_row(p: Part) -> dict:
    return {"part_number": p.part_number, "description": p.description, "category": p.category,
            "package": p.package, "mpn": p.mpn, "on_hand": p.on_hand, "unit_cost": p.unit_cost,
            "lead_time_days": p.lead_time_days, "location": p.location}


def _board_label(b: Board) -> str:
    return f"{b.name} rev {b.revision}"


# --- tools -------------------------------------------------------------------
def overview(db: Session) -> dict:
    weekly = forecasting.weekly_history(db)
    last = None if weekly.empty else weekly.week.max().date()  # forecasts start the day after
    return {
        "today": date.today().isoformat(),
        "build_history_until": last.isoformat() if last else None,
        "parts": db.scalar(select(func.count(Part.part_number))),
        "parts_out_of_stock": db.scalar(select(func.count(Part.part_number)).where(Part.on_hand <= 0)),
        "stock_value": round(db.scalar(select(func.sum(Part.on_hand * Part.unit_cost))) or 0, 2),
        "boards": [{"id": b.id, "board": _board_label(b), "description": b.description}
                   for b in db.scalars(select(Board).order_by(Board.id))],
        "planned_orders": db.scalar(select(func.count(Order.id)).where(Order.status == "planned")),
    }


def find_parts(db: Session, text: str = "", category: str | None = None,
               max_on_hand: int | None = None, limit: int = 20) -> dict:
    limit = max(1, min(limit, MAX_ROWS))
    parts = db.scalars(select(Part)).all()
    if category:
        parts = [p for p in parts if p.category.lower() == category.lower()]
    if max_on_hand is not None:
        parts = [p for p in parts if p.on_hand <= max_on_hand]
    if not text.strip():
        rows = sorted(parts, key=lambda p: (p.on_hand, p.part_number))[:limit]
        return {"count": len(parts), "parts": [_part_row(p) for p in rows]}
    if not parts:
        return {"count": 0, "parts": []}
    by_pn = {p.part_number: p for p in parts}
    retriever = Retriever([{k: v for k, v in _part_row(p).items()} | {"value": p.value}
                           for p in parts])
    _, cands = retriever.search(text, k=limit)
    best, unsure = rule_decision(cands)
    return {"query": text, "clear_match": None if unsure else best,
            "parts": [_part_row(by_pn[c.part_number]) | {"score": round(c.score)} for c in cands]}


def get_part(db: Session, part_number: str, movements: int = 10) -> dict:
    p = db.get(Part, part_number.strip().upper()) or db.get(Part, part_number.strip())
    if p is None:
        raise ToolError(f"No part {part_number!r}. Use find_parts to search.")
    moves = db.scalars(select(StockMovement).where(StockMovement.part_number == p.part_number)
                       .order_by(StockMovement.id.desc()).limit(max(0, min(movements, MAX_ROWS)))).all()
    used_on = db.execute(select(Board, BOMLine.qty_per_board).join(BOMLine)
                         .where(BOMLine.part_number == p.part_number)).all()
    return _part_row(p) | {
        "manufacturer": p.manufacturer,
        "used_on": [{"board": _board_label(b), "qty_per_board": q} for b, q in used_on],
        "recent_movements": [{"date": m.created_at.date().isoformat() if m.created_at else None,
                              "quantity": m.quantity, "reason": m.reason, "reference": m.reference}
                             for m in moves],
    }


def get_bom(db: Session, board: str) -> dict:
    b = _board(db, board)
    return {"board": _board_label(b), "id": b.id, "lines": [
        {"part_number": line.part_number, "description": line.part.description,
         "qty_per_board": line.qty_per_board, "refdes": line.refdes, "on_hand": line.part.on_hand,
         "lead_time_days": line.part.lead_time_days}
        for line in b.bom_lines]}


def _check_out(check: shortage.BuildCheck) -> dict:
    d = check.to_dict()
    d["short_parts"] = [line for line in d.pop("lines") if line["shortage"] > 0]
    return d


def check_build(db: Session, board: str, quantity: int, include_open_orders: bool = True) -> dict:
    if quantity < 1:
        raise ToolError("quantity must be at least 1")
    b = _board(db, board)
    check = shortage.check_build(db, b.id, quantity, include_open_orders=include_open_orders)
    return {"board": _board_label(b), "quantity": quantity,
            "stock_reserved_by_planned_orders": include_open_orders} | _check_out(check)


def check_plan(db: Session, builds: list[dict]) -> dict:
    if not builds:
        raise ToolError("builds must list at least one {board, quantity}")
    pairs = [(_board(db, x["board"]), int(x["quantity"])) for x in builds]
    check = shortage.check_plan(db, [(b.id, q) for b, q in pairs])
    out = _check_out(check)
    out.pop("max_buildable", None)
    return {"builds": [{"board": _board_label(b), "quantity": q} for b, q in pairs]} | out


def list_orders(db: Session, status: str | None = "planned") -> dict:
    q = select(Order).options(selectinload(Order.board)).order_by(Order.due_date, Order.id)
    if status:
        q = q.where(Order.status == status)
    return {"orders": [{"id": o.id, "board": _board_label(o.board), "quantity": o.quantity,
                        "due_date": o.due_date.isoformat() if o.due_date else None,
                        "status": o.status} for o in db.scalars(q)]}


def forecast_board(db: Session, board: str, weeks: int = 8) -> dict:
    b = _board(db, board)
    weeks = max(1, min(weeks, 26))
    model = forecasting.default_model()
    fc = forecasting.forecast_boards(db, model, weeks)
    fc = fc[fc.board == b.id]
    hist = forecasting.weekly_history(db)
    hist = hist[hist.board == b.id].tail(8)
    return {"board": _board_label(b), "model": model,
            "recent_weeks": [{"week_ending": w.date().isoformat(), "built": int(y)}
                             for w, y in zip(hist.week, hist.y)],
            "forecast": [{"week_ending": w.date().isoformat(), "boards": round(float(y), 1)}
                         for w, y in zip(fc.week, fc.yhat)]}


def reorder_suggestions(db: Session, limit: int = 20, part_number: str | None = None) -> dict:
    lines = reorder.as_dicts(forecasting.reorder_report(db, forecasting.default_model()))
    if part_number:
        lines = [x for x in lines if x["part_number"] == part_number.strip().upper()]
        if not lines:
            raise ToolError(f"No reorder data for {part_number!r} (not used on any board?)")
    else:
        lines = sorted((x for x in lines if x["reorder_now"]), key=lambda x: -x["order_value"])
    keep = ("part_number", "description", "on_hand", "reserved", "position", "lead_time_days",
            "next_week_demand", "safety_stock", "reorder_point", "days_of_cover", "abc_class",
            "reorder_now", "suggested_qty", "order_value")
    rows = [{k: x[k] for k in keep} for x in lines]
    return {"parts_to_order": len(rows) if not part_number else None,
            "total_order_value": round(sum(r["order_value"] for r in rows), 2),
            "lines": rows[:max(1, min(limit, MAX_ROWS))],
            "note": "Open purchase orders are not tracked, so a part already on order shows up again."}


_BOARD = {"type": "string", "description": "Board name such as RF-AMP-100, optionally with ' rev A', or its numeric id."}

TOOLS: list[Tool] = [
    Tool("overview",
         "Today's date, the date build history runs to, the list of boards, part counts, stock value "
         "and the number of planned build orders. Call it first when a question involves dates or "
         "board names. Read-only.",
         {"type": "object", "properties": {}}, overview),
    Tool("find_parts",
         "Search the parts in stock. `text` can be anything a person might write: a part number, an MPN, "
         "or a messy description such as '10K 0603 res' or '4K7'. Without `text`, lists parts sorted by "
         "on-hand quantity (lowest first), optionally only those at or below `max_on_hand`. Returns "
         "on-hand stock, unit cost, lead time and location. Read-only.",
         {"type": "object", "properties": {
             "text": {"type": "string", "description": "Free-text search; leave empty to list."},
             "category": {"type": "string", "description": "resistor, capacitor, inductor, ic, led, diode, transistor, connector, mechanical..."},
             "max_on_hand": {"type": "integer", "description": "Only parts with on_hand at or below this."},
             "limit": {"type": "integer", "description": "Rows to return, 1-50 (default 20)."}}},
         find_parts),
    Tool("get_part",
         "One part in detail: stock, cost, lead time, which boards use it and how many per board, and its "
         "most recent stock movements (receipts, consumption, adjustments). Read-only.",
         {"type": "object", "properties": {
             "part_number": {"type": "string", "description": "Our part number, e.g. RES-0603-10K."},
             "movements": {"type": "integer", "description": "How many recent movements to include (default 10)."}},
          "required": ["part_number"]},
         get_part),
    Tool("get_bom",
         "The bill of materials of a board: each part, quantity per board, reference designators, "
         "on-hand stock and lead time. Read-only.",
         {"type": "object", "properties": {"board": _BOARD}, "required": ["board"]},
         get_bom),
    Tool("check_build",
         "Can we build `quantity` of one board from stock? Returns whether it can be built, the most "
         "boards current stock allows, each short part with how many are missing, and the longest lead "
         "time among short parts (the earliest the build could be fully kitted if ordered today). By "
         "default stock already reserved by planned build orders is not counted as available. Read-only.",
         {"type": "object", "properties": {
             "board": _BOARD,
             "quantity": {"type": "integer", "description": "Boards to build, at least 1."},
             "include_open_orders": {"type": "boolean", "description": "Reserve stock for planned build orders first (default true)."}},
          "required": ["board", "quantity"]},
         check_build),
    Tool("check_plan",
         "Check several builds together against the same stock (they compete for shared parts). "
         "Returns whether all can be built and the short parts. Does not reserve for planned orders. "
         "Read-only.",
         {"type": "object", "properties": {"builds": {
             "type": "array", "description": "Builds to check together.",
             "items": {"type": "object", "properties": {
                 "board": _BOARD, "quantity": {"type": "integer"}},
                 "required": ["board", "quantity"]}}},
          "required": ["builds"]},
         check_plan),
    Tool("list_orders",
         "Build orders with board, quantity, due date and status. Read-only.",
         {"type": "object", "properties": {"status": {
             "type": "string", "enum": ["planned", "completed", "cancelled"],
             "description": "Filter by status (default planned)."}}},
         list_orders),
    Tool("forecast_board",
         "Weekly build forecast for one board (boards per week, from the backtest-winning model), "
         "with the last 8 weeks actually built for context. Read-only.",
         {"type": "object", "properties": {
             "board": _BOARD,
             "weeks": {"type": "integer", "description": "Weeks ahead, 1-26 (default 8)."}},
          "required": ["board"]},
         forecast_board),
    Tool("reorder_suggestions",
         "What to order now: parts whose stock position (on hand minus stock reserved for planned "
         "orders) is at or below the reorder point (forecast demand over lead time plus safety stock), "
         "with the suggested quantity and value, largest value first. Pass `part_number` to see the "
         "numbers for one part even if it needs no order. The first call can take about 20 seconds. "
         "Read-only.",
         {"type": "object", "properties": {
             "limit": {"type": "integer", "description": "Rows to return, 1-50 (default 20)."},
             "part_number": {"type": "string", "description": "One part only."}}},
         reorder_suggestions),
]
BY_NAME = {t.name: t for t in TOOLS}


def call_tool(name: str, args: dict | None) -> tuple[str, bool]:
    """Run one tool in its own database session. -> (JSON text, is_error)."""
    tool = BY_NAME.get(name)
    if tool is None:
        return json.dumps({"error": f"unknown tool {name!r}"}), True
    db = SessionLocal()
    try:
        return json.dumps(tool.fn(db, **(args or {})), default=str), False
    except (ToolError, LookupError, ValueError, TypeError, KeyError) as e:
        return json.dumps({"error": str(e)}), True
    finally:
        db.close()
