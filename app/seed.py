"""Load the generated seed CSVs into SQLite (replaces existing data)."""
import csv
from datetime import date
from pathlib import Path

from sqlalchemy import insert

from app.db import Base, SessionLocal, engine
from app.models import Board, BOMLine, BuildHistory, Part, StockMovement


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _opt(v: str) -> str | None:
    return v or None


def load_seed(seed_dir: Path) -> dict[str, int]:
    from app import models  # noqa: F401

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    parts = _rows(seed_dir / "parts.csv")
    boards = _rows(seed_dir / "boards.csv")
    lines = _rows(seed_dir / "bom_lines.csv")

    with SessionLocal() as db:
        for r in parts:
            on_hand = int(r["on_hand"])
            db.add(Part(
                part_number=r["part_number"], description=r["description"], category=r["category"],
                value=_opt(r["value"]), package=_opt(r["package"]), manufacturer=_opt(r["manufacturer"]),
                mpn=_opt(r["mpn"]), unit_cost=float(r["unit_cost"]),
                lead_time_days=int(r["lead_time_days"]), location=_opt(r["location"]), on_hand=on_hand,
            ))
            # Opening balance, so on_hand always equals the sum of movements.
            db.add(StockMovement(part_number=r["part_number"], quantity=on_hand,
                                 reason="adjust", reference="initial-count"))
        board_ids: dict[tuple[str, str], Board] = {}
        for r in boards:
            b = Board(name=r["name"], revision=r["revision"], description=_opt(r["description"]))
            db.add(b)
            board_ids[(r["name"], r["revision"])] = b
        db.flush()
        for r in lines:
            db.add(BOMLine(board_id=board_ids[(r["board_name"], r["revision"])].id,
                           part_number=r["part_number"], qty_per_board=int(r["qty_per_board"]),
                           refdes=_opt(r["refdes"])))
        history = _rows(seed_dir / "build_history.csv") if (seed_dir / "build_history.csv").exists() else []
        # Bulk insert: ~4k rows. History is revision A only in the synthetic data.
        db.execute(insert(BuildHistory), [
            {"board_id": board_ids[(r["board_name"], "A")].id,
             "date": date.fromisoformat(r["date"]), "quantity": int(r["quantity"])}
            for r in history
        ])
        db.commit()
    return {"parts": len(parts), "boards": len(boards), "bom_lines": len(lines),
            "build_history": len(history)}
