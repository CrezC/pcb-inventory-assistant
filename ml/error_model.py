"""Safety stock from a model's *own* forecast errors, measured walk-forward.

Fit the model at a series of past cutoffs, forecast each time, and compare
the forecast of each part's *cumulative* demand over h weeks with what
actually happened:

    err(cutoff, part, h) = actual demand in weeks 1..h  -  forecast for weeks 1..h

sigma(part, h) = RMSE of err over the most recent `window` cutoffs whose
h weeks of actuals were already known. RMSE, not std, so a biased model pays
for its bias with more safety stock. Measuring the cumulative error directly
keeps the week-to-week correlation of errors (seasonality, multi-week promos)
that sigma_weekly x sqrt(h) would ignore.

The same functions serve the API (as_of=None: use everything known) and the
reorder simulator (as_of=review day: only errors observable by then).
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from app.services.reorder import explode_to_parts
from ml.models import get_model

ERROR_WINDOW = 20   # most recent cutoffs used per (part, h)
MIN_ERRORS = 6      # fewer than this -> no model sigma, caller falls back


def rolling_forecasts(weekly: pd.DataFrame, model: str, cutoffs: Iterable[pd.Timestamp],
                      horizon: int) -> pd.DataFrame:
    """Fit on weeks <= each cutoff and forecast `horizon` weeks -> (cutoff, board, week, h, yhat)."""
    out = []
    for c in cutoffs:
        fc = get_model(model).fit(weekly[weekly.week <= c]).predict(horizon)
        fc["cutoff"] = c
        out.append(fc)
    return pd.concat(out, ignore_index=True)


def cumulative_part_errors(board_fc: pd.DataFrame, part_actual: pd.DataFrame,
                           bom: Mapping) -> pd.DataFrame:
    """-> (cutoff, part_number, h, week, err) with err on demand summed over weeks 1..h.

    part_actual: (part_number, week, y). Forecast weeks with no actuals yet are dropped.
    """
    fc = explode_to_parts(board_fc, bom, "yhat", keys=("cutoff", "h", "week"))
    m = fc.merge(part_actual, on=["part_number", "week"], how="inner")
    m = m.sort_values(["cutoff", "part_number", "h"])
    g = m.groupby(["cutoff", "part_number"])
    m["err"] = g.y.cumsum() - g.yhat.cumsum()
    # Actuals arrive in week order, so the surviving h are always 1..k; keep that invariant explicit.
    m = m[m.h == g.cumcount() + 1]
    return m[["cutoff", "part_number", "h", "week", "err"]].reset_index(drop=True)


def sigma_table(errors: pd.DataFrame, as_of: pd.Timestamp | None = None,
                window: int = ERROR_WINDOW, min_errors: int = MIN_ERRORS) -> dict[tuple[str, int], float]:
    """{(part_number, h): RMSE} using errors whose last week ended before `as_of`."""
    e = errors if as_of is None else errors[errors.week < as_of]
    e = e.sort_values("cutoff").groupby(["part_number", "h"]).tail(window)
    stats = e.groupby(["part_number", "h"]).err.agg(
        rmse=lambda x: float(np.sqrt(np.mean(np.square(x)))), n="count")
    stats = stats[stats.n >= min_errors]
    return stats.rmse.to_dict()


def sigma_lookup(table: Mapping[tuple[str, int], float]) -> Callable[[str, float], float | None]:
    """-> f(part_number, risk_weeks) giving the RMSE for that horizon, or None if unknown.

    A risk period longer than any measured horizon scales the longest one by sqrt(h).
    """
    hmax: dict[str, int] = {}
    for pn, h in table:
        hmax[pn] = max(h, hmax.get(pn, 0))

    def f(pn: str, risk_weeks: float) -> float | None:
        if pn not in hmax:
            return None
        h = max(1, math.ceil(risk_weeks))
        if (pn, h) in table:
            return table[(pn, h)]
        top = hmax[pn]
        return table[(pn, top)] * math.sqrt(h / top) if h > top else None

    return f
