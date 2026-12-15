"""Sanity checks on the synthetic data (no DB)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
import generate_synthetic as g  # noqa: E402


def _world(seed=42):
    rng = np.random.default_rng(seed)
    parts = g.make_parts(rng)
    boards, bom = g.make_boms(parts, rng)
    history = g.make_build_history(boards, rng)
    parts = g.set_initial_stock(parts, bom, history, rng)
    return parts, boards, bom, history, g.make_messy_testset(parts, rng)


def test_formatters():
    assert g.fmt_res(10_000) == "10K" and g.fmt_res(4_700) == "4.7K" and g.fmt_res(0) == "0R"
    assert g.fmt_res_rkm(4_700) == "4K7"
    assert g.fmt_cap(100_000) == "100N" and g.fmt_cap(4_700_000) == "4U7"
    assert g.fmt_cap(100_000, "long") == "100nF" and g.fmt_cap(100_000, "micro") == "0.1uF"
    assert g.cap_eia_code(100_000) == "104" and g.cap_eia_code(4_700_000) == "475"


def test_world_shape():
    parts, boards, bom, history, messy = _world()
    assert len(parts) == 150 and parts.category.nunique() == 12
    assert len(boards) == 6
    assert set(bom.part_number) <= set(parts.part_number)
    assert not bom.duplicated(["board_name", "part_number"]).any()
    assert len(history) == 6 * g.HISTORY_DAYS and (history.quantity >= 0).all()
    assert len(messy) == 300 and set(messy.true_part_number) <= set(parts.part_number)
    assert (parts.on_hand >= 0).all()


def test_deterministic_for_a_seed():
    a, b = _world(1), _world(1)
    assert a[0].equals(b[0]) and a[3].equals(b[3]) and a[4].equals(b[4])


def test_sundays_have_no_builds():
    history = _world()[3]
    dates = history.date.astype("datetime64[ns]")
    assert history[dates.dt.weekday == 6].quantity.sum() == 0
