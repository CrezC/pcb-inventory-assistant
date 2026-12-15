"""Reorder suggestions: forecast demand over lead time + safety stock.

Policy (periodic review, reviewed every `review_days`):

    D(n)          = forecast part demand over the next n days
    risk period   = lead_time + review_days     (stock must last until the next order lands)
    safety stock  = z x sigma_risk
    reorder point = D(risk period) + safety stock
    order-up-to   = D(risk period + cycle_days) + safety stock
    position      = on_hand + on_order - reserved
    if position <= reorder point: order (order-up-to - position)

sigma_risk is the forecast error on the part's *total* demand over the risk
period. By default it is the forecasting model's own walk-forward error (see
ml/error_model.py), so a more accurate model earns a smaller buffer. Without
enough backtest history it falls back to the naive forecast's error on the
part's own history (naive_error_sigma), which is deliberately conservative.

z and cycle_days depend on the part's ABC class (abc_classes): service level
and lot size are set by usage value, not one number for every part. A cheap
resistor gets 99.9% (z=3) and is bought a quarter at a time, because extra
reels cost almost nothing and a missing resistor stops a build as surely as a
missing MCU. A and B parts get a 4-week cycle; A parts get the chosen z.

Neither sigma is sigma_weekly x sqrt(weeks): that formula assumes weekly errors are
independent, but seasonality, trend and multi-day promo spikes keep a forecast
wrong in the same direction for weeks, and in simulation it gave about half
the safety stock needed.

The arithmetic is pure (dicts and lists) so the policy simulator in
ml/simulate_reorder.py uses exactly the same code as the API.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

Z_95 = 1.65          # ~95% cycle service level
REVIEW_DAYS = 7
CYCLE_DAYS = 28      # order roughly a month of demand at a time
SIGMA_WINDOW = 52    # most recent forecast origins used to measure error
ABC_CUTOFFS = (0.80, 0.95)   # cumulative share of usage value: A up to 80%, B up to 95%, C the rest
Z_B_BUMP = 0.5               # B parts: z + 0.5
Z_C = 3.0                    # C parts: ~99.9% cycle service
CYCLE_DAYS_BY_CLASS = {"A": CYCLE_DAYS, "B": CYCLE_DAYS, "C": 91}


# --- Pure arithmetic ---------------------------------------------------------
def demand_over_days(weekly_rates: Sequence[float], days: float) -> float:
    """Sum forecast demand over the next `days` days.

    weekly_rates[i] is the forecast for week i+1 ahead; a partial week is
    prorated, and demand past the forecast horizon repeats the last week.
    """
    total, remaining = 0.0, float(days)
    for rate in weekly_rates:
        if remaining <= 0:
            break
        take = min(7.0, remaining)
        total += rate * take / 7
        remaining -= take
    if remaining > 0 and len(weekly_rates):
        total += weekly_rates[-1] * remaining / 7
    return total


def naive_error_sigma(weekly_demand: Sequence[float], horizon_weeks: float = 1,
                      window: int = SIGMA_WINDOW, k: int = 4) -> float:
    """Std of the error of a k-week-mean forecast of total demand over `horizon_weeks`.

    For each origin t: actual = sum of the next h weeks, forecast = h x mean of
    the k weeks before t. Uses the last `window` origins that have h weeks of
    actuals. A fractional horizon is rounded up.
    """
    y = np.asarray(weekly_demand, dtype=float)
    h = max(1, math.ceil(horizon_weeks))
    origins = range(max(k, len(y) - h + 1 - window), len(y) - h + 1)
    errs = [y[t:t + h].sum() - h * y[t - k:t].mean() for t in origins]
    return float(np.std(errs, ddof=1)) if len(errs) >= 2 else 0.0


def risk_weeks(lead_time_days: int, review_days: int = REVIEW_DAYS) -> float:
    return (lead_time_days + review_days) / 7


def abc_classes(usage_value: Mapping[str, float]) -> dict[str, str]:
    """Pareto split by annual usage value (units/year x unit cost).

    A = parts making up the first 80% of total value, B the next 15%, C the rest.
    """
    total = sum(max(v, 0.0) for v in usage_value.values())
    out, cum = {}, 0.0
    for pn, v in sorted(usage_value.items(), key=lambda kv: -kv[1]):
        share_before = cum / total if total else 1.0
        out[pn] = "A" if share_before < ABC_CUTOFFS[0] else "B" if share_before < ABC_CUTOFFS[1] else "C"
        cum += max(v, 0.0)
    return out


def z_for_class(abc_class: str | None, z: float) -> float:
    """z is the A-part setting; B and C never get less protection than A."""
    if abc_class == "B":
        return z + Z_B_BUMP
    if abc_class == "C":
        return max(z, Z_C)
    return z


def cycle_for_class(abc_class: str | None, cycle_days: int = CYCLE_DAYS) -> int:
    """C parts order a quarter at a time: holding them costs almost nothing."""
    if abc_class in ("B", "C"):
        return max(cycle_days, CYCLE_DAYS_BY_CLASS[abc_class])
    return cycle_days


@dataclass(frozen=True)
class ReorderPlan:
    lead_time_demand: float
    safety_stock: float
    reorder_point: float
    order_up_to: float


def plan_for_part(weekly_rates: Sequence[float], sigma_risk: float, lead_time_days: int,
                  z: float = Z_95, review_days: int = REVIEW_DAYS,
                  cycle_days: int = CYCLE_DAYS) -> ReorderPlan:
    """sigma_risk: std of forecast error on total demand over lead time + review."""
    risk = lead_time_days + review_days
    ss = z * sigma_risk
    return ReorderPlan(
        lead_time_demand=demand_over_days(weekly_rates, lead_time_days),
        safety_stock=ss,
        reorder_point=demand_over_days(weekly_rates, risk) + ss,
        order_up_to=demand_over_days(weekly_rates, risk + cycle_days) + ss,
    )


def order_quantity(position: float, plan: ReorderPlan) -> int:
    if position > plan.reorder_point:
        return 0
    return max(0, math.ceil(plan.order_up_to - position))


def explode_to_parts(board_weekly: pd.DataFrame, bom: Mapping[object, Iterable[tuple[str, int]]],
                     value_col: str, keys: Sequence[str] = ("week",)) -> pd.DataFrame:
    """Board-level frame (board, *keys, value_col) -> part-level (part_number, *keys, value_col)."""
    rows = [(pn, qty, board) for board, lines in bom.items() for pn, qty in lines]
    lines = pd.DataFrame(rows, columns=["part_number", "qty_per_board", "board"])
    m = board_weekly.merge(lines, on="board")
    m[value_col] = m[value_col] * m["qty_per_board"]
    return m.groupby(["part_number", *keys], as_index=False)[value_col].sum()


# --- Report ------------------------------------------------------------------
@dataclass(frozen=True)
class ReorderLine:
    part_number: str
    description: str
    on_hand: int
    reserved: int
    position: int
    lead_time_days: int
    next_week_demand: float
    lead_time_demand: float
    safety_stock: float
    sigma_source: str           # "model" or "naive" (fallback)
    abc_class: str | None
    z: float
    reorder_point: float
    order_up_to: float
    days_of_cover: float | None
    reorder_now: bool
    suggested_qty: int
    order_value: float


def build_report(part_forecast: pd.DataFrame, part_history: pd.DataFrame,
                 parts: Mapping[str, dict], reserved: Mapping[str, int],
                 z: float = Z_95, review_days: int = REVIEW_DAYS,
                 cycle_days: int = CYCLE_DAYS,
                 model_sigma: Callable[[str, float], float | None] | None = None,
                 classes: Mapping[str, str] | None = None) -> list[ReorderLine]:
    """part_forecast: (part_number, week, yhat); part_history: (part_number, week, y);
    parts: {pn: {description, on_hand, lead_time_days, unit_cost}};
    model_sigma: f(part_number, risk_weeks) -> model RMSE or None (then naive is used);
    classes: {pn: "A"|"B"|"C"} to vary z by class; None = the same z for every part."""
    rates = {pn: g.sort_values("week").yhat.to_list() for pn, g in part_forecast.groupby("part_number")}
    hist = {pn: g.sort_values("week").y.to_list() for pn, g in part_history.groupby("part_number")}
    lines = []
    for pn, r in rates.items():
        p = parts[pn]
        res = int(reserved.get(pn, 0))
        position = p["on_hand"] - res
        rw = risk_weeks(p["lead_time_days"], review_days)
        sigma = model_sigma(pn, rw) if model_sigma else None
        source = "model" if sigma is not None else "naive"
        if sigma is None:
            sigma = naive_error_sigma(hist.get(pn, []), rw)
        cls = classes.get(pn) if classes else None
        zp = z_for_class(cls, z)
        plan = plan_for_part(r, sigma, p["lead_time_days"], zp, review_days,
                             cycle_for_class(cls, cycle_days) if classes else cycle_days)
        qty = order_quantity(position, plan)
        daily = r[0] / 7 if r and r[0] > 0 else 0.0
        lines.append(ReorderLine(
            part_number=pn, description=p["description"], on_hand=p["on_hand"], reserved=res,
            position=position, lead_time_days=p["lead_time_days"],
            next_week_demand=round(r[0], 1) if r else 0.0,
            lead_time_demand=round(plan.lead_time_demand, 1), safety_stock=round(plan.safety_stock, 1),
            sigma_source=source, abc_class=cls, z=zp,
            reorder_point=round(plan.reorder_point, 1), order_up_to=round(plan.order_up_to, 1),
            days_of_cover=round(max(position, 0) / daily, 1) if daily else None,
            reorder_now=qty > 0, suggested_qty=qty, order_value=round(qty * p["unit_cost"], 2),
        ))
    # Most urgent first: needs ordering, then least cover relative to lead time.
    lines.sort(key=lambda x: (not x.reorder_now,
                              (x.days_of_cover if x.days_of_cover is not None else 1e9) - x.lead_time_days))
    return lines


def as_dicts(lines: list[ReorderLine]) -> list[dict]:
    return [asdict(x) for x in lines]
