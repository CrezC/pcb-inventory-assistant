"""XGBoost on lag features: one global model across boards, forecast recursively.

Each board's series is divided by its recent level, so one model can learn
shape (seasonality, momentum) shared by boards of very different volume.
"""
import numpy as np
import pandas as pd

from ml.features import MIN_HISTORY, future_weeks, lag_features

LEVEL_WEEKS = 26


class XGBModel:
    name = "xgb"

    def __init__(self, **params):
        self.params = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, min_child_weight=3, random_state=0) | params

    def _row(self, board, history, week) -> dict:
        row = lag_features(history, week)
        for b in self.boards_:
            row[f"board_{b}"] = float(b == board)
        return row

    def fit(self, weekly: pd.DataFrame) -> "XGBModel":
        from xgboost import XGBRegressor

        self.boards_ = sorted(weekly.board.unique(), key=str)
        self.scale_, self.history_, self.last_week_ = {}, {}, {}
        X, y = [], []
        for board, g in weekly.sort_values("week").groupby("board"):
            scale = max(g.y.tail(LEVEL_WEEKS).mean(), 1e-6)
            values = (g.y / scale).to_list()
            for i in range(MIN_HISTORY, len(values)):
                X.append(self._row(board, values[:i], g.week.iloc[i]))
                y.append(values[i])
            self.scale_[board], self.history_[board] = scale, values
            self.last_week_[board] = g.week.max()
        self.columns_ = list(X[0])
        self.model_ = XGBRegressor(**self.params).fit(pd.DataFrame(X)[self.columns_], np.array(y))
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        rows = []
        for board in self.boards_:
            hist = list(self.history_[board])
            for h, week in enumerate(future_weeks(self.last_week_[board], horizon), start=1):
                x = pd.DataFrame([self._row(board, hist, week)])[self.columns_]
                p = max(0.0, float(self.model_.predict(x)[0]))
                hist.append(p)  # recursive: the forecast becomes the next lag
                rows.append((board, week, h, p * self.scale_[board]))
        return pd.DataFrame(rows, columns=["board", "week", "h", "yhat"])
