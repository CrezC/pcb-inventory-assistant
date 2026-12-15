"""Build shortage check: plain arithmetic, no model.

    required  = qty_per_board x build quantity   (summed over every build in the plan)
    available = on_hand - reserved                (reserved = other open orders, optional)
    shortage  = max(0, required - available)

The pure functions take plain dicts so they are easy to test; the `check_*`
functions read the database and call them.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import Board, Order, Part


@dataclass(frozen=True)
class ShortageLine:
    part_number: str
    description: str
    required: int
    on_hand: int
    reserved: int
    available: int
    shortage: int
    lead_time_days: int


@dataclass(frozen=True)
class BuildCheck:
    can_build: bool
    max_buildable: int | None
    total_shortage_lines: int
    longest_lead_time_days: int  # among short parts: earliest the build can be fully kitted
    lines: list[ShortageLine]

    def to_dict(self) -> dict:
        return asdict(self)


# --- Pure arithmetic ---------------------------------------------------------
def requirements(bom: Iterable[tuple[str, int]], quantity: int) -> dict[str, int]:
    """[(part_number, qty_per_board), ...] x quantity -> {part_number: required}."""
    if quantity < 0:
        raise ValueError("quantity must be >= 0")
    req: dict[str, int] = defaultdict(int)
    for pn, per_board in bom:
        req[pn] += per_board * quantity
    return dict(req)


def merge_requirements(*reqs: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in reqs:
        for pn, q in r.items():
            out[pn] += q
    return dict(out)


def compute_shortages(required: dict[str, int], on_hand: dict[str, int],
                      reserved: dict[str, int] | None = None,
                      info: dict[str, tuple[str, int]] | None = None) -> list[ShortageLine]:
    """One line per required part, short parts first (largest shortage first).

    info: {part_number: (description, lead_time_days)}, optional.
    A part missing from on_hand counts as zero stock.
    """
    reserved = reserved or {}
    info = info or {}
    lines = []
    for pn, need in required.items():
        have = on_hand.get(pn, 0)
        res = reserved.get(pn, 0)
        avail = max(0, have - res)
        desc, lead = info.get(pn, ("", 0))
        lines.append(ShortageLine(pn, desc, need, have, res, avail, max(0, need - avail), lead))
    lines.sort(key=lambda line: (-line.shortage, line.part_number))
    return lines


def max_buildable(bom: Iterable[tuple[str, int]], available: dict[str, int]) -> int:
    """Largest board quantity fully covered by available stock."""
    per_board = requirements(bom, 1)
    if not per_board:
        return 0
    return min(available.get(pn, 0) // q for pn, q in per_board.items())


def summarize(lines: list[ShortageLine], max_build: int | None) -> BuildCheck:
    short = [line for line in lines if line.shortage > 0]
    return BuildCheck(
        can_build=not short,
        max_buildable=max_build,
        total_shortage_lines=len(short),
        longest_lead_time_days=max((line.lead_time_days for line in short), default=0),
        lines=lines,
    )


# --- Database wrappers -------------------------------------------------------
def _load_board(db: Session, board_id: int) -> Board:
    board = db.scalar(select(Board).options(selectinload(Board.bom_lines)).where(Board.id == board_id))
    if board is None:
        raise LookupError(f"board {board_id} not found")
    return board


def _bom(board: Board) -> list[tuple[str, int]]:
    return [(line.part_number, line.qty_per_board) for line in board.bom_lines]


def _stock(db: Session, part_numbers: Iterable[str]) -> tuple[dict[str, int], dict[str, tuple[str, int]]]:
    parts = db.scalars(select(Part).where(Part.part_number.in_(list(part_numbers)))).all()
    return ({p.part_number: p.on_hand for p in parts},
            {p.part_number: (p.description, p.lead_time_days) for p in parts})


def open_order_requirements(db: Session, exclude_order_id: int | None = None) -> dict[str, int]:
    orders = db.scalars(select(Order).where(Order.status == "planned")).all()
    reqs = [requirements(_bom(_load_board(db, o.board_id)), o.quantity)
            for o in orders if o.id != exclude_order_id]
    return merge_requirements(*reqs)


def check_build(db: Session, board_id: int, quantity: int, include_open_orders: bool = False,
                exclude_order_id: int | None = None) -> BuildCheck:
    board = _load_board(db, board_id)
    bom = _bom(board)
    req = requirements(bom, quantity)
    reserved = open_order_requirements(db, exclude_order_id) if include_open_orders else {}
    on_hand, info = _stock(db, req)
    lines = compute_shortages(req, on_hand, reserved, info)
    available = {line.part_number: line.available for line in lines}
    return summarize(lines, max_buildable(bom, available))


def check_plan(db: Session, builds: list[tuple[int, int]]) -> BuildCheck:
    """Several builds share the same stock: sum their requirements, then check once."""
    req = merge_requirements(*(requirements(_bom(_load_board(db, b)), q) for b, q in builds))
    on_hand, info = _stock(db, req)
    return summarize(compute_shortages(req, on_hand, None, info), None)
