"""Prophet, one model per board: trend + yearly seasonality on weekly data."""
import logging

import pandas as pd

from ml.features import future_weeks


class ProphetModel:
    name = "prophet"

    def __init__(self, yearly_order: int = 6):
        # Two years of weekly data: a low Fourier order avoids fitting noise as seasonality.
        self.yearly_order = yearly_order

    def fit(self, weekly: pd.DataFrame) -> "ProphetModel":
        # Prophet logs "Importing plotly failed" on import; we never plot, so hide it.
        logging.getLogger("prophet.plot").disabled = True
        from prophet import Prophet

        # Quiet per-fit INFO lines and the "<730 days of history" warning (we have ~2 years).
        logging.getLogger("cmdstanpy").disabled = True
        logging.getLogger("prophet").setLevel(logging.ERROR)
        self.models_ = {}
        for board, g in weekly.groupby("board"):
            m = Prophet(yearly_seasonality=self.yearly_order, weekly_seasonality=False,
                        daily_seasonality=False)
            m.fit(g.rename(columns={"week": "ds"})[["ds", "y"]])
            self.models_[board] = (m, g.week.max())
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        out = []
        for board, (m, last) in self.models_.items():
            weeks = future_weeks(last, horizon)
            fc = m.predict(pd.DataFrame({"ds": weeks}))
            out.append(pd.DataFrame({"board": board, "week": weeks, "h": range(1, horizon + 1),
                                     "yhat": fc["yhat"].clip(lower=0).to_numpy()}))
        return pd.concat(out, ignore_index=True)
