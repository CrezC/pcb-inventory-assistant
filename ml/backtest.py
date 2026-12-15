"""Rolling-origin backtest.

Take the last `origins` cutoff weeks that still have `horizon` weeks of
actuals after them. For each cutoff, fit on weeks <= cutoff and forecast the
next `horizon` weeks, so every forecast is scored on weeks the model never saw.

Two scores per model:
  * weekly    - error on each forecast week (MAPE, WAPE, MAE, bias)
  * total     - error on the summed demand over the whole horizon, per board.
                This is what a reorder decision uses (demand over lead time),
                so it picks the winner.
The winner must beat the naive baseline on `total` WAPE; otherwise the
baseline is kept.

    python -m ml.backtest                       # all models, 13 origins, 8-week horizon
    python -m ml.backtest --models baseline,xgb
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features import ROOT, load_history_csv, to_weekly
from ml.models import MODEL_NAMES, get_model

RESULTS_DIR = ROOT / "eval" / "results"
SUMMARY_JSON = RESULTS_DIR / "forecast_backtest.json"


def rolling_origin(weekly: pd.DataFrame, model_names, n_origins: int = 13,
                   horizon: int = 4) -> pd.DataFrame:
    """-> one row per (model, cutoff, board, week): y, yhat, h."""
    weeks = sorted(weekly.week.unique())
    last_cutoff = len(weeks) - 1 - horizon        # index of the last cutoff with a full horizon
    first_cutoff = last_cutoff - n_origins + 1
    if first_cutoff < 26:
        raise ValueError("not enough history for this many origins / this horizon")
    out = []
    for name in model_names:
        for k in range(first_cutoff, last_cutoff + 1):
            cutoff = weeks[k]
            fc = get_model(name).fit(weekly[weekly.week <= cutoff]).predict(horizon)
            fc = fc.merge(weekly, on=["board", "week"], how="inner")  # drop weeks past the data
            fc["model"], fc["cutoff"] = name, cutoff
            out.append(fc)
    return pd.concat(out, ignore_index=True)[["model", "cutoff", "board", "week", "h", "y", "yhat"]]


def score(df: pd.DataFrame) -> dict[str, float]:
    err = df.yhat - df.y
    nonzero = df.y > 0
    return {
        "mae": float(err.abs().mean()),
        "mape": float((err[nonzero].abs() / df.y[nonzero]).mean() * 100),
        "wape": float(err.abs().sum() / df.y.sum() * 100),
        "bias": float(err.sum() / df.y.sum() * 100),
        "n": int(len(df)),
    }


def horizon_totals(results: pd.DataFrame) -> pd.DataFrame:
    """Sum y and yhat over the horizon for each (model, cutoff, board)."""
    return results.groupby(["model", "cutoff", "board"], as_index=False)[["y", "yhat"]].sum()


def summarize(results: pd.DataFrame) -> dict:
    weekly = {m: score(g) for m, g in results.groupby("model")}
    total = {m: score(g) for m, g in horizon_totals(results).groupby("model")}
    by_h = {m: {int(h): score(gh)["wape"] for h, gh in g.groupby("h")} for m, g in results.groupby("model")}
    best = "baseline" if "baseline" in total else min(total, key=lambda m: total[m]["wape"])
    others = {m: s for m, s in total.items() if m != "baseline"}
    if "baseline" in total and others:
        cand = min(others, key=lambda m: others[m]["wape"])
        if others[cand]["wape"] < total["baseline"]["wape"]:
            best = cand
    return {"weekly": weekly, "horizon_total": total, "wape_by_horizon": by_h, "best_model": best}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--origins", type=int, default=13)
    ap.add_argument("--horizon", type=int, default=8)
    args = ap.parse_args(argv)

    weekly = to_weekly(load_history_csv())
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    timings = {}
    frames = []
    for name in names:
        t0 = time.perf_counter()
        frames.append(rolling_origin(weekly, [name], args.origins, args.horizon))
        timings[name] = round(time.perf_counter() - t0, 1)
    results = pd.concat(frames, ignore_index=True)

    summary = summarize(results) | {
        "origins": args.origins, "horizon_weeks": args.horizon,
        "test_weeks": [str(results.week.min().date()), str(results.week.max().date())],
        "fit_seconds": timings,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "forecast_backtest.csv", index=False)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))

    print(f"Backtest: {args.origins} origins x {args.horizon}-week horizon, "
          f"test weeks {summary['test_weeks'][0]} .. {summary['test_weeks'][1]}")
    print(f"{'':10} {'--------- weekly ---------':>27}   {'--- %d-week total ---' % args.horizon:>23}")
    print(f"{'model':10} {'MAPE%':>7} {'WAPE%':>7} {'MAE':>7} {'bias%':>7}   {'WAPE%':>7} {'MAE':>7} {'secs':>6}")
    for m, w in summary["weekly"].items():
        t = summary["horizon_total"][m]
        print(f"{m:10} {w['mape']:7.1f} {w['wape']:7.1f} {w['mae']:7.2f} {w['bias']:7.1f}   "
              f"{t['wape']:7.1f} {t['mae']:7.1f} {timings[m]:6.1f}")
    print(f"WAPE by horizon: { {m: {h: round(v, 1) for h, v in d.items()} for m, d in summary['wape_by_horizon'].items()} }")
    print(f"best model: {summary['best_model']}  (written to {SUMMARY_JSON.relative_to(ROOT)})")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
