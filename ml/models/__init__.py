"""Forecasters share one interface:

    model.fit(weekly)            weekly: DataFrame(board, week, y)
    model.predict(horizon)    -> DataFrame(board, week, h, yhat), h = 1..horizon
                                 weeks after each board's last training week
"""
from __future__ import annotations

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
