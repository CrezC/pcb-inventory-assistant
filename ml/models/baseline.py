"""Naive baseline: every future week = mean of the last 4 weeks."""
import pandas as pd

from ml.features import future_weeks


class NaiveMean:
    name = "baseline"

    def __init__(self, window: int = 4):
        self.window = window

    def fit(self, weekly: pd.DataFrame) -> "NaiveMean":
        w = weekly.sort_values("week")
        self.level_ = w.groupby("board").tail(self.window).groupby("board").y.mean()
        self.last_week_ = w.groupby("board").week.max()
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        rows = [(b, wk, h, float(level))
                for b, level in self.level_.items()
                for h, wk in enumerate(future_weeks(self.last_week_[b], horizon), start=1)]
        return pd.DataFrame(rows, columns=["board", "week", "h", "yhat"])
