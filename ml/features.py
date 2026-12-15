"""Weekly aggregation and lag/calendar features.

Forecasting is done on weekly board builds: daily data is mostly weekday
pattern plus noise, and reorder decisions are made weekly anyway. Part demand
is board demand x BOM (see app.services.reorder.explode_to_parts).

Every feature for week t is computed from `history` = the values *before* t,
so the same function serves training and recursive forecasting and cannot
leak the target.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HISTORY_CSV = ROOT / "data" / "seed" / "build_history.csv"

LAGS = (1, 2, 3, 4, 8, 13, 52)
MIN_HISTORY = 13  # weeks of history needed before a row is used for training


def load_history_csv(path: Path = HISTORY_CSV) -> pd.DataFrame:
    """-> daily frame with columns date, board, quantity."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.rename(columns={"board_name": "board"})[["date", "board", "quantity"]]


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily (date, board, quantity) -> weekly (board, week, y).

    `week` is the Sunday that ends a Monday-Sunday week. Partial weeks at
    either end of the history are dropped so they don't look like dips.
    """
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = df["date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()
    g = (df.groupby(["board", "week"])
           .agg(y=("quantity", "sum"), days=("date", "nunique"))
           .reset_index())
    g = g[g.days == 7].drop(columns="days")
    g["y"] = g["y"].astype(float)
    return g.sort_values(["board", "week"]).reset_index(drop=True)


def future_weeks(last_week: pd.Timestamp, horizon: int) -> list[pd.Timestamp]:
    return [last_week + pd.Timedelta(weeks=h) for h in range(1, horizon + 1)]


def calendar_features(week: pd.Timestamp) -> dict[str, float]:
    woy = week.isocalendar().week
    return {"woy_sin": float(np.sin(2 * np.pi * woy / 52.18)),
            "woy_cos": float(np.cos(2 * np.pi * woy / 52.18))}


def lag_features(history: Sequence[float], week: pd.Timestamp) -> dict[str, float]:
    """Features for the week ending `week`, given the weekly values before it."""
    h = np.asarray(history, dtype=float)
    n = len(h)
    f = {f"lag_{k}": h[n - k] if n >= k else np.nan for k in LAGS}
    f["roll_mean_4"] = h[-4:].mean() if n >= 4 else np.nan
    f["roll_mean_13"] = h[-13:].mean() if n >= 13 else np.nan
    f["roll_std_13"] = h[-13:].std(ddof=1) if n >= 13 else np.nan
    f.update(calendar_features(week))
    return f
