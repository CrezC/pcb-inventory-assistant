"""Board forecasts and reorder reports from the database.

Fitting is cached per (model, horizon, history fingerprint), so repeated API
calls are fast until new build history arrives.

History has two sources: the imported BuildHistory (one row per day) and the
builds completed in the app (CompletedBuild). See daily_history for how they join.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Board, BOMLine, BuildHistory, CompletedBuild, Part
from app.services import reorder
from app.services.shortage import open_order_requirements
from ml import error_model
from ml.backtest import SUMMARY_JSON
from ml.features import to_weekly
from ml.models import MODEL_NAMES, fit_predict

_cache: dict[tuple, pd.DataFrame] = {}


def default_model() -> str:
    """The backtest winner if a backtest has been run, else the naive baseline."""
    try:
        return json.loads(SUMMARY_JSON.read_text())["best_model"]
    except (OSError, ValueError, KeyError):
        return "baseline"


def _today() -> date:
    return date.today()


def _this_monday() -> date:
    """Start of the current week. It isn't over, so its builds don't count yet."""
    today = _today()
    return today - timedelta(days=today.weekday())


def daily_history(db: Session) -> pd.DataFrame:
    """-> (date, board, quantity), one row per board per day we know about.

    From the first build completed in the app, a day without a completed order
    is a real zero. Days between the end of the import and that first build are
    unknown, not zero, so they get no rows and to_weekly leaves those weeks out.
    A board with no imported history starts at its own first build.
    """
    cols = ["date", "board", "quantity"]
    rows = [tuple(r) for r in db.execute(select(BuildHistory.date, BuildHistory.board_id, BuildHistory.quantity))]
    imported = {board for _, board, _ in rows}
    end = _this_monday()
    builds = [tuple(r) for r in db.execute(
        select(CompletedBuild.date, CompletedBuild.board_id, CompletedBuild.quantity)
        .where(CompletedBuild.date < end))]
    if builds:
        first = min(day for day, _, _ in builds)
        for board in imported | {b for _, b, _ in builds}:
            start = first if board in imported else min(d for d, b, _ in builds if b == board)
            rows += [(start + timedelta(days=i), board, 0) for i in range((end - start).days)]
        rows += builds
    return pd.DataFrame(rows, columns=cols)


def weekly_history(db: Session) -> pd.DataFrame:
    """-> (board, week, y) with board = Board.id. Full weeks only."""
    daily = daily_history(db)
    if daily.empty:
        return pd.DataFrame(columns=["board", "week", "y"])
    return to_weekly(daily)


def _fingerprint(db: Session) -> tuple:
    """Changes when imported history changes, or when a week with app builds closes."""
    end = _this_monday()
    imported = db.execute(select(func.count(), func.max(BuildHistory.date),
                                 func.sum(BuildHistory.quantity))).one()
    builds = db.execute(select(func.count(), func.max(CompletedBuild.date), func.sum(CompletedBuild.quantity))
                        .where(CompletedBuild.date < end)).one()
    return (*imported, *builds, end if builds[0] else None)


def forecast_boards(db: Session, model: str, horizon: int) -> pd.DataFrame:
    """-> (board, week, h, yhat)."""
    if model not in MODEL_NAMES:
        raise ValueError(f"unknown model {model!r}; choose from {MODEL_NAMES}")
    key = (model, horizon, _fingerprint(db))
    if key not in _cache:
        weekly = weekly_history(db)
        if weekly.empty:
            raise LookupError("no build history in the database")
        _cache[key] = fit_predict(model, weekly, horizon)
    return _cache[key]


def _boms(db: Session) -> dict[int, list[tuple[str, int]]]:
    boms: dict[int, list[tuple[str, int]]] = {}
    for line in db.scalars(select(BOMLine)):
        boms.setdefault(line.board_id, []).append((line.part_number, line.qty_per_board))
    return boms


def model_sigmas(db: Session, model: str, max_risk_weeks: float, boms) -> dict[tuple[str, int], float]:
    """{(part, h): RMSE} of the model's walk-forward forecasts over the last cutoffs.

    Costs ERROR_WINDOW + h model fits on the first call (xgb ~20 s, prophet ~1 min);
    cached until new build history arrives.
    """
    err_h = max(1, math.ceil(max_risk_weeks))
    key = ("sigma", model, err_h, _fingerprint(db))
    if key not in _cache:
        weekly = weekly_history(db)
        weeks = sorted(weekly.week.unique())
        cutoffs = weeks[-(error_model.ERROR_WINDOW + err_h):-1]
        if not cutoffs:  # one week of history: nothing to measure, use naive safety stock
            return {}
        rolling = error_model.rolling_forecasts(weekly, model, cutoffs, err_h)
        part_actual = reorder.explode_to_parts(weekly, boms, "y")
        errors = error_model.cumulative_part_errors(rolling, part_actual, boms)
        _cache[key] = error_model.sigma_table(errors)
    return _cache[key]


def reorder_report(db: Session, model: str, z: float = reorder.Z_95,
                   review_days: int = reorder.REVIEW_DAYS,
                   cycle_days: int = reorder.CYCLE_DAYS,
                   sigma: str = "model", abc: bool = True) -> list[reorder.ReorderLine]:
    parts = {p.part_number: {"description": p.description, "on_hand": p.on_hand,
                             "lead_time_days": p.lead_time_days, "unit_cost": p.unit_cost}
             for p in db.scalars(select(Part))}
    max_lead = max((p["lead_time_days"] for p in parts.values()), default=0)
    max_cycle = max(cycle_days, *reorder.CYCLE_DAYS_BY_CLASS.values()) if abc else cycle_days
    horizon = math.ceil((max_lead + review_days + max_cycle) / 7) + 1
    boms = _boms(db)
    weekly = weekly_history(db)
    part_fc = reorder.explode_to_parts(forecast_boards(db, model, horizon), boms, "yhat")
    part_hist = reorder.explode_to_parts(weekly, boms, "y")

    model_sigma = None
    if sigma == "model":
        table = model_sigmas(db, model, reorder.risk_weeks(max_lead, review_days), boms)
        model_sigma = error_model.sigma_lookup(table)
    classes = None
    if abc:
        last_year = part_hist[part_hist.week > part_hist.week.max() - pd.Timedelta(weeks=52)]
        units = last_year.groupby("part_number").y.sum()
        classes = reorder.abc_classes({pn: float(u) * parts[pn]["unit_cost"] for pn, u in units.items()})
    return reorder.build_report(part_fc, part_hist, parts, open_order_requirements(db),
                                z, review_days, cycle_days, model_sigma=model_sigma, classes=classes)


def board_names(db: Session) -> dict[int, str]:
    return {b.id: f"{b.name} rev {b.revision}" for b in db.scalars(select(Board))}
