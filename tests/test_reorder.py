"""Reorder arithmetic."""
import numpy as np
import pandas as pd
import pytest

from app.services.reorder import (build_report, demand_over_days, explode_to_parts, naive_error_sigma,
                                  order_quantity, plan_for_part)


def test_demand_over_days_prorates_and_extends():
    assert demand_over_days([70, 140], 7) == pytest.approx(70)
    assert demand_over_days([70, 140], 10.5) == pytest.approx(70 + 70)      # half of week 2
    assert demand_over_days([70, 140], 21) == pytest.approx(70 + 140 + 140)  # repeats last week
    assert demand_over_days([], 30) == 0


def test_sigma_is_zero_for_flat_demand_and_grows_with_horizon():
    assert naive_error_sigma([10] * 40, horizon_weeks=4) == 0
    noisy = list(20 + np.random.default_rng(0).normal(0, 5, 80))
    assert naive_error_sigma(noisy, horizon_weeks=3) > naive_error_sigma(noisy, horizon_weeks=1)
    assert naive_error_sigma([1, 2, 3], horizon_weeks=4) == 0  # not enough history


def test_plan_and_order_quantity():
    plan = plan_for_part([70] * 20, sigma_risk=20, lead_time_days=21, z=1.5, review_days=7, cycle_days=28)
    assert plan.lead_time_demand == pytest.approx(210)
    assert plan.safety_stock == pytest.approx(30)
    assert plan.reorder_point == pytest.approx(280 + 30)       # 28 days of demand + SS
    assert plan.order_up_to == pytest.approx(560 + 30)         # + 28-day cycle
    assert order_quantity(400, plan) == 0                       # above reorder point
    assert order_quantity(300, plan) == 290                     # up to 590


def test_explode_to_parts():
    board = pd.DataFrame({"board": ["A", "B"], "week": pd.Timestamp("2025-01-05"), "yhat": [10.0, 5.0]})
    parts = explode_to_parts(board, {"A": [("R1", 2), ("U1", 1)], "B": [("R1", 4)]}, "yhat")
    assert parts.set_index("part_number").yhat.to_dict() == {"R1": 40.0, "U1": 10.0}


def test_report_uses_reserved_stock_and_sorts_urgent_first():
    weeks = pd.date_range("2025-01-05", periods=4, freq="W-SUN")
    fc = pd.DataFrame({"part_number": ["P1"] * 4 + ["P2"] * 4, "week": list(weeks) * 2,
                       "yhat": [70.0] * 4 + [7.0] * 4})
    hist = pd.DataFrame({"part_number": [], "week": [], "y": []})
    parts = {"P1": dict(description="", on_hand=1000, lead_time_days=14, unit_cost=1.0),
             "P2": dict(description="", on_hand=1000, lead_time_days=14, unit_cost=1.0)}
    lines = build_report(fc, hist, parts, reserved={"P1": 900})
    assert [x.part_number for x in lines] == ["P1", "P2"]
    p1, p2 = lines
    assert p1.position == 100 and p1.reorder_now and p1.suggested_qty > 0
    assert p1.order_value == p1.suggested_qty * 1.0
    assert not p2.reorder_now and p2.days_of_cover == pytest.approx(1000)
