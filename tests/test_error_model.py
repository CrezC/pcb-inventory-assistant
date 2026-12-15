"""Model-error safety stock and ABC classes."""
import pandas as pd
import pytest

from app.services.reorder import abc_classes, build_report, cycle_for_class, z_for_class
from ml.error_model import cumulative_part_errors, rolling_forecasts, sigma_lookup, sigma_table

WEEKS = pd.date_range("2025-01-05", periods=40, freq="W-SUN")
BOM = {"A": [("R1", 2)]}


def weekly_board(values):
    return pd.DataFrame({"board": "A", "week": WEEKS[:len(values)], "y": [float(v) for v in values]})


def test_cumulative_errors_sum_over_horizon():
    fc = pd.DataFrame({"board": "A", "cutoff": WEEKS[0], "week": WEEKS[1:4], "h": [1, 2, 3],
                       "yhat": [10.0, 10.0, 10.0]})
    actual = pd.DataFrame({"part_number": "R1", "week": WEEKS[1:3], "y": [24.0, 16.0]})  # week 3 not known yet
    e = cumulative_part_errors(fc, actual, BOM)
    assert list(e.h) == [1, 2]                     # no actuals for h=3 -> dropped
    assert list(e.err) == [24 - 20, 40 - 40]       # forecast x2 per board


def test_sigma_table_only_uses_errors_known_before_as_of():
    errors = pd.DataFrame({"cutoff": WEEKS[:10], "part_number": "R1", "h": 1,
                           "week": WEEKS[1:11], "err": [3.0] * 8 + [100.0, 100.0]})
    early = sigma_table(errors, as_of=WEEKS[9], min_errors=6)       # weeks 1..8 known
    assert early[("R1", 1)] == pytest.approx(3.0)
    late = sigma_table(errors, min_errors=6)
    assert late[("R1", 1)] > 3.0
    assert sigma_table(errors, as_of=WEEKS[5], min_errors=6) == {}  # too few errors yet


def test_sigma_lookup_scales_past_the_longest_horizon():
    f = sigma_lookup({("R1", 1): 2.0, ("R1", 4): 10.0})
    assert f("R1", 0.5) == 2.0
    assert f("R1", 3.2) == 10.0
    assert f("R1", 16) == pytest.approx(20.0)      # 10 x sqrt(16 / 4)
    assert f("R1", 2) is None and f("X9", 1) is None


def test_rolling_forecasts_fit_only_on_past():
    weekly = weekly_board(range(1, 31))
    fc = rolling_forecasts(weekly, "baseline", WEEKS[[10, 20]], horizon=2)
    first = fc[fc.cutoff == WEEKS[10]]
    assert first.yhat.iloc[0] == pytest.approx((8 + 9 + 10 + 11) / 4)  # weeks 7..10, values 8..11
    assert (fc.week > fc.cutoff).all()


def test_abc_classes_split_by_usage_value():
    classes = abc_classes({"mcu": 700, "ldo": 150, "cap": 100, "res": 50})
    # Class by cumulative share *before* the part: ldo starts at 70% -> A, cap at 85% -> B, res at 95% -> C
    assert classes == {"mcu": "A", "ldo": "A", "cap": "B", "res": "C"}
    assert z_for_class("A", 1.0) == 1.0 and z_for_class("B", 1.0) == 1.5 and z_for_class("C", 1.0) == 3.0
    assert z_for_class("C", 3.5) == 3.5            # C never gets less than A
    assert cycle_for_class("C") == 91 and cycle_for_class("A") == 28


def test_report_prefers_model_sigma_and_falls_back_to_naive():
    fc = pd.DataFrame({"part_number": ["P1"] * 3 + ["P2"] * 3, "week": list(WEEKS[:3]) * 2, "yhat": 70.0})
    hist = pd.DataFrame({"part_number": "P2", "week": WEEKS, "y": [60.0, 80.0] * 20})
    parts = {pn: dict(description="", on_hand=0, lead_time_days=14, unit_cost=1.0) for pn in ("P1", "P2")}
    lines = {x.part_number: x for x in build_report(
        fc, hist, parts, {}, z=1.0, model_sigma=lambda pn, rw: 50.0 if pn == "P1" else None,
        classes={"P1": "A", "P2": "C"})}
    assert lines["P1"].sigma_source == "model" and lines["P1"].safety_stock == pytest.approx(50.0)
    assert lines["P2"].sigma_source == "naive" and lines["P2"].z == 3.0
    # C part orders a quarter's supply: risk 21 days + 91-day cycle at 10/day, plus safety stock
    assert lines["P2"].order_up_to == pytest.approx(10 * (21 + 91) + lines["P2"].safety_stock, abs=0.1)
