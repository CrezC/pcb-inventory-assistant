"""Unit tests for the pure shortage arithmetic."""
import pytest

from app.services.shortage import (compute_shortages, max_buildable, merge_requirements,
                                   requirements, summarize)

BOM = [("R1", 10), ("C1", 8), ("U1", 1)]


def test_requirements_scale_with_quantity():
    assert requirements(BOM, 5) == {"R1": 50, "C1": 40, "U1": 5}


def test_requirements_sum_duplicate_lines():
    assert requirements([("R1", 2), ("R1", 3)], 4) == {"R1": 20}


def test_requirements_reject_negative_quantity():
    with pytest.raises(ValueError):
        requirements(BOM, -1)


def test_shortage_is_need_minus_available():
    lines = compute_shortages({"R1": 50, "U1": 5}, {"R1": 100, "U1": 3})
    by_pn = {line.part_number: line for line in lines}
    assert by_pn["R1"].shortage == 0
    assert by_pn["U1"].shortage == 2
    assert lines[0].part_number == "U1"  # short parts first


def test_missing_part_counts_as_zero_stock():
    (line,) = compute_shortages({"X9": 4}, {})
    assert line.on_hand == 0 and line.shortage == 4


def test_reserved_stock_reduces_available():
    (line,) = compute_shortages({"R1": 50}, {"R1": 100}, reserved={"R1": 70})
    assert line.available == 30 and line.shortage == 20


def test_reserved_more_than_on_hand_floors_at_zero():
    (line,) = compute_shortages({"R1": 1}, {"R1": 5}, reserved={"R1": 9})
    assert line.available == 0 and line.shortage == 1


def test_max_buildable_is_limited_by_scarcest_part():
    assert max_buildable(BOM, {"R1": 100, "C1": 50, "U1": 3}) == 3   # U1 limits
    assert max_buildable(BOM, {"R1": 100, "C1": 50, "U1": 30}) == 6  # C1: 50 // 8
    assert max_buildable(BOM, {"R1": 100}) == 0


def test_merge_requirements():
    assert merge_requirements({"R1": 1}, {"R1": 2, "C1": 3}) == {"R1": 3, "C1": 3}


def test_summary_reports_longest_lead_time_of_short_parts_only():
    lines = compute_shortages({"R1": 5, "U1": 5}, {"R1": 0, "U1": 10},
                              info={"R1": ("res", 7), "U1": ("mcu", 45)})
    s = summarize(lines, None)
    assert not s.can_build
    assert s.total_shortage_lines == 1
    assert s.longest_lead_time_days == 7
