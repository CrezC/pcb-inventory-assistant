"""Features, models and backtest on small hand-made series."""
import numpy as np
import pandas as pd
import pytest

from ml.backtest import horizon_totals, rolling_origin, summarize
from ml.features import lag_features, to_weekly
from ml.models import get_model
from ml.models.baseline import NaiveMean


def make_weekly(n_weeks=80, boards=("A", "B")):
    weeks = pd.date_range("2025-01-05", periods=n_weeks, freq="W-SUN")
    rng = np.random.default_rng(0)
    frames = []
    for i, b in enumerate(boards):
        y = 50 * (i + 1) * (1 + 0.3 * np.sin(2 * np.pi * np.arange(n_weeks) / 52)) + rng.normal(0, 3, n_weeks)
        frames.append(pd.DataFrame({"board": b, "week": weeks, "y": y.clip(0)}))
    return pd.concat(frames, ignore_index=True)


def test_to_weekly_sums_full_weeks_and_drops_partial_ones():
    days = pd.date_range("2025-01-01", "2025-01-26", freq="D")  # Wed .. Sun: first week partial
    daily = pd.DataFrame({"date": days, "board": "A", "quantity": 1})
    w = to_weekly(daily)
    assert list(w.week.dt.strftime("%Y-%m-%d")) == ["2025-01-12", "2025-01-19", "2025-01-26"]
    assert (w.y == 7).all()


def test_lag_features_only_use_history():
    f = lag_features([1, 2, 3, 4, 5], pd.Timestamp("2025-06-01"))
    assert f["lag_1"] == 5 and f["lag_4"] == 2 and np.isnan(f["lag_8"])
    assert f["roll_mean_4"] == pytest.approx(3.5)


def test_baseline_is_mean_of_last_four_weeks():
    weekly = make_weekly(10, ("A",))
    fc = NaiveMean().fit(weekly).predict(3)
    assert len(fc) == 3 and list(fc.h) == [1, 2, 3]
    assert fc.yhat.iloc[0] == pytest.approx(weekly.y.tail(4).mean())
    assert fc.week.iloc[0] == weekly.week.max() + pd.Timedelta(weeks=1)


def test_xgb_forecasts_every_board_and_horizon():
    weekly = make_weekly()
    fc = get_model("xgb").fit(weekly).predict(5)
    assert len(fc) == 10 and (fc.yhat >= 0).all()
    # Board B runs at ~2x board A; per-board scaling should keep that.
    ratio = fc[fc.board == "B"].yhat.mean() / fc[fc.board == "A"].yhat.mean()
    assert 1.5 < ratio < 2.5


def test_prophet_forecasts():
    pytest.importorskip("prophet")
    fc = get_model("prophet").fit(make_weekly(70, ("A",))).predict(4)
    assert len(fc) == 4 and (fc.yhat >= 0).all()


def test_backtest_never_scores_on_training_weeks():
    weekly = make_weekly()
    res = rolling_origin(weekly, ["baseline"], n_origins=5, horizon=3)
    assert (res.week > res.cutoff).all()
    assert len(res) == 5 * 3 * 2  # origins x horizon x boards, every horizon complete
    assert ((res.week - res.cutoff).dt.days // 7 == res.h).all()


def test_summary_keeps_baseline_unless_beaten():
    rows = pd.DataFrame({
        "model": ["baseline", "baseline", "fancy", "fancy"], "cutoff": pd.Timestamp("2025-01-05"),
        "board": ["A", "A", "A", "A"], "week": pd.to_datetime(["2025-01-12", "2025-01-19"] * 2),
        "h": [1, 2, 1, 2], "y": [10.0, 10.0, 10.0, 10.0], "yhat": [11.0, 9.0, 15.0, 15.0]})
    assert summarize(rows)["best_model"] == "baseline"
    totals = horizon_totals(rows)
    assert totals.set_index("model").loc["baseline", "yhat"] == 20.0
