"""Forecasters share one interface:

    model.fit(weekly)            weekly: DataFrame(board, week, y)
    model.predict(horizon)    -> DataFrame(board, week, h, yhat), h = 1..horizon
                                 weeks after each board's last training week
"""
from __future__ import annotations

import pandas as pd

from ml.features import MIN_HISTORY

MODEL_NAMES = ("baseline", "prophet", "xgb")


def get_model(name: str):
    if name == "baseline":
        from ml.models.baseline import NaiveMean
        return NaiveMean()
    if name == "prophet":
        from ml.models.prophet_model import ProphetModel
        return ProphetModel()
    if name == "xgb":
        from ml.models.xgb_model import XGBModel
        return XGBModel()
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def fit_predict(name: str, weekly: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Fit and forecast, using the baseline for boards too new for the chosen model.

    A model needs more than MIN_HISTORY weeks per board to learn anything; a new
    board gets its recent average until then.
    """
    weeks = weekly.groupby("board").week.transform("size")
    ready, new = weekly[weeks > MIN_HISTORY], weekly[weeks <= MIN_HISTORY]
    out = []
    if not ready.empty:
        out.append(get_model(name).fit(ready).predict(horizon))
    if not new.empty:
        out.append(get_model("baseline").fit(new).predict(horizon))
    return pd.concat(out, ignore_index=True)
