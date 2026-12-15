"""Simulate reorder policies on the last 26 weeks of real (synthetic) demand.

Every part used on a BOM starts with the same stock. Each day, parts are
consumed by that day's actual builds (board builds x BOM); unmet demand counts
as a stockout day for that part. Every Monday each policy reviews stock and
may order, and orders arrive after the part's lead time.

Policies
  fixed +Nd        the spreadsheet rule: reorder point = avg daily use x (lead time + N days),
                   order 28 days of average use (C parts: 91 days, as for the forecast
                   policy, so order counts compare fairly). Average from the 52 weeks
                   before the test. Run with several N to trace its trade-off curve.
  forecast:<model> app.services.reorder (the same code as the API), with that model's
                   board forecast refit every Monday on history up to that day. Run at
                   several safety factors z, so policies are compared as trade-off curves
                   (stockouts vs stock held), not at one arbitrary setting.
                   sigma=model sizes safety stock from the model's own walk-forward errors,
                   using only errors observable before each review (ml/error_model.py);
                   sigma=naive uses the naive forecast's error for every model.
                   +abc: z and lot size by ABC class (C parts: 99.9%, a quarter's supply);
                   z in the label is the A-part z.

Cost = stock held x holding rate (cost of capital, space, obsolescence) over the
test window + purchase orders x cost per order (admin, receiving). Both are
assumptions: change them with --holding-rate and --order-cost.

    python -m ml.simulate_reorder
    python -m ml.simulate_reorder --models baseline,xgb --weeks 26
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from app.services import reorder
from ml import error_model
from ml.backtest import RESULTS_DIR
from ml.features import ROOT, load_history_csv, to_weekly
from ml.models import MODEL_NAMES

SEED_DIR = ROOT / "data" / "seed"
FIXED_BUFFER_DAYS = 14


def load_world():
    daily = load_history_csv()
    parts = pd.read_csv(SEED_DIR / "parts.csv").set_index("part_number")
    bom_df = pd.read_csv(SEED_DIR / "bom_lines.csv")
    bom = {b: list(zip(g.part_number, g.qty_per_board)) for b, g in bom_df.groupby("board_name")}
    return daily, parts, bom


def part_daily_demand(daily: pd.DataFrame, bom: dict) -> pd.DataFrame:
    """-> dates x part_number matrix of units consumed."""
    lines = pd.DataFrame([(b, pn, q) for b, ls in bom.items() for pn, q in ls],
                         columns=["board", "part_number", "qty"])
    m = daily.merge(lines, on="board")
    m["units"] = m.quantity * m.qty
    return m.pivot_table(index="date", columns="part_number", values="units", aggfunc="sum", fill_value=0)


def simulate(policy: str, demand: pd.DataFrame, parts: pd.DataFrame, start: pd.Timestamp,
             fixed_mu: pd.Series, init: np.ndarray, forecasts: dict | None,
             part_weekly_hist: pd.DataFrame | None, buffer_days: int = FIXED_BUFFER_DAYS,
             z: float = reorder.Z_95, sigma_fns: dict | None = None, detail: bool = False,
             classes: dict | None = None) -> dict:
    pns = list(demand.columns)
    lead = parts.loc[pns, "lead_time_days"].to_numpy()
    cost = parts.loc[pns, "unit_cost"].to_numpy()
    on_hand = init.astype(float).copy()
    pipeline: dict[pd.Timestamp, np.ndarray] = {}
    days = demand.index[demand.index >= start]
    stockout_days = units_short = units_demanded = orders = 0
    inv_value = []
    part_stockouts = np.zeros(len(pns))
    part_value = np.zeros(len(pns))
    for day in days:
        on_hand += pipeline.pop(day, 0)
        if day.weekday() == 0:  # Monday review
            on_order = sum(pipeline.values()) if pipeline else np.zeros(len(pns))
            position = on_hand + on_order
            qty = np.zeros(len(pns))
            if policy == "fixed":
                mu = fixed_mu[pns].to_numpy()
                rop = mu * (lead + buffer_days)
                cycle = np.array([reorder.cycle_for_class(CLASSES.get(pn)) for pn in pns])
                qty = np.where(position <= rop, np.ceil(mu * cycle), 0)
            else:
                rates = forecasts[day]
                hist = part_weekly_hist[part_weekly_hist.index < day]
                for i, pn in enumerate(pns):
                    rw = reorder.risk_weeks(int(lead[i]))
                    sigma = sigma_fns[day](pn, rw) if sigma_fns else None
                    if sigma is None:
                        sigma = reorder.naive_error_sigma(hist[pn].to_list(), rw)
                    cls = classes.get(pn) if classes else None
                    plan = reorder.plan_for_part(rates.get(pn, [0.0]), sigma, int(lead[i]),
                                                 reorder.z_for_class(cls, z), reorder.REVIEW_DAYS,
                                                 reorder.cycle_for_class(cls) if classes else reorder.CYCLE_DAYS)
                    qty[i] = reorder.order_quantity(position[i], plan)
            for i in np.flatnonzero(qty > 0):
                arrive = day + pd.Timedelta(days=int(lead[i]))
                pipeline.setdefault(arrive, np.zeros(len(pns)))[i] += qty[i]
                orders += 1
        d = demand.loc[day].to_numpy()
        short = np.maximum(d - on_hand, 0)
        stockout_days += int((short > 0).sum())
        part_stockouts += short > 0
        units_short += short.sum()
        units_demanded += d.sum()
        on_hand = np.maximum(on_hand - d, 0)
        inv_value.append(float((on_hand * cost).sum()))
        part_value += on_hand * cost
    part_days = len(days) * len(pns)
    by_class = (pd.Series(part_stockouts, index=pns).groupby(pd.Series(CLASSES)).sum()
                .reindex(["A", "B", "C"], fill_value=0).astype(int).to_dict())
    return {"stockout_part_days": stockout_days,
            "stockout_rate_pct": round(100 * stockout_days / part_days, 2),
            "fill_rate_pct": round(100 * (1 - units_short / units_demanded), 2),
            "avg_inventory_value": round(float(np.mean(inv_value)), 2),
            "orders_placed": orders,
            "stockout_part_days_by_class": by_class,
            **({"per_part": pd.DataFrame({"stockout_days": part_stockouts,
                                          "avg_value": part_value / len(days)}, index=pns)}
               if detail else {})}


def walk_forward(weekly: pd.DataFrame, model: str, reviews, horizon: int, bom: dict,
                 part_actual: pd.DataFrame) -> tuple[dict, dict]:
    """One model fit per weekly cutoff, reused twice:

    forecasts {review Monday: {part_number: [weekly rates]}} - fit on weeks before that Monday
    sigmas    {review Monday: f(part, risk_weeks)} - model RMSE from cutoffs whose actuals
              were already known on that Monday
    """
    err_h = math.ceil(reorder.risk_weeks(int(max(v for v in LEAD.values()))))
    first = reviews[0] - pd.Timedelta(days=1) - pd.Timedelta(weeks=error_model.ERROR_WINDOW + err_h)
    cutoffs = [w for w in sorted(weekly.week.unique()) if first <= w < reviews[-1]]
    rolling = error_model.rolling_forecasts(weekly, model, cutoffs, horizon)
    errors = error_model.cumulative_part_errors(rolling[rolling.h <= err_h], part_actual, bom)
    forecasts, sigmas = {}, {}
    for day in reviews:
        fc = rolling[rolling.cutoff == day - pd.Timedelta(days=1)]
        part = reorder.explode_to_parts(fc, bom, "yhat")
        forecasts[day] = {pn: g.sort_values("week").yhat.to_list() for pn, g in part.groupby("part_number")}
        sigmas[day] = error_model.sigma_lookup(error_model.sigma_table(errors, as_of=day))
    return forecasts, sigmas


LEAD: dict[str, int] = {}
CLASSES: dict[str, str] = {}   # ABC class per part, from usage value before the test window


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--weeks", type=int, default=26)
    ap.add_argument("--fixed-buffers", default="14,21,28,35,42",
                    help="buffer days for the fixed rule; more than one shows its cost/stockout trade-off")
    ap.add_argument("--holding-rate", type=float, default=0.25, help="annual holding cost / stock value")
    ap.add_argument("--order-cost", type=float, default=25.0, help="cost per purchase order line, $")
    ap.add_argument("--variants", default="model+abc,model,naive",
                    help="safety-stock variants: model+abc, model, naive (sigma source, +abc = z by class)")
    ap.add_argument("--z", default="0.75,1.0,1.65,2.33",
                    help="safety factors for forecast policies (1.0 ~84%%, 1.65 ~95%%, 2.33 ~99%% cycle service)")
    args = ap.parse_args(argv)

    daily, parts, bom = load_world()
    weekly = to_weekly(daily)
    demand = part_daily_demand(daily, bom)
    last_week = weekly.week.max()
    start = last_week - pd.Timedelta(weeks=args.weeks) + pd.Timedelta(days=1)   # a Monday
    demand = demand[demand.index <= last_week]
    reviews = [d for d in demand.index if d >= start and d.weekday() == 0]

    before = demand[(demand.index < start) & (demand.index >= start - pd.Timedelta(weeks=52))]
    fixed_mu = before.mean()
    lead = parts.loc[demand.columns, "lead_time_days"].to_numpy()
    init = np.ceil(fixed_mu.to_numpy() * (lead + FIXED_BUFFER_DAYS + reorder.CYCLE_DAYS / 2))

    LEAD.update(parts.loc[demand.columns, "lead_time_days"].astype(int).to_dict())
    CLASSES.update(reorder.abc_classes((fixed_mu * 365 * parts.loc[demand.columns, "unit_cost"]).to_dict()))
    part_actual = reorder.explode_to_parts(weekly, bom, "y")
    part_weekly = part_actual.pivot(index="week", columns="part_number", values="y").fillna(0)
    horizon = math.ceil((int(parts.lead_time_days.max()) + reorder.REVIEW_DAYS + reorder.CYCLE_DAYS) / 7) + 1

    results = {f"fixed +{b}d": simulate("fixed", demand, parts, start, fixed_mu, init, None, None, int(b))
               for b in args.fixed_buffers.split(",")}
    for m in [m.strip() for m in args.models.split(",") if m.strip()]:
        t0 = time.perf_counter()
        fcs, sigmas = walk_forward(weekly, m, reviews, horizon, bom, part_actual)
        for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
            src, _, abc = variant.partition("+")
            for z in [float(v) for v in args.z.split(",")]:
                results[f"forecast:{m} {variant} z={z:g}"] = simulate(
                    "forecast", demand, parts, start, fixed_mu, init, fcs, part_weekly, z=z,
                    sigma_fns=sigmas if src == "model" else None, classes=CLASSES if abc else None)
        print(f"  {m}: {time.perf_counter() - t0:.1f}s")

    for r in results.values():
        r["holding_cost"] = round(r["avg_inventory_value"] * args.holding_rate * args.weeks / 52, 2)
        r["ordering_cost"] = round(r["orders_placed"] * args.order_cost, 2)
        r["total_cost"] = round(r["holding_cost"] + r["ordering_cost"], 2)
    summary = {"weeks": args.weeks, "holding_rate": args.holding_rate, "order_cost": args.order_cost, "start": str(start.date()), "end": str(last_week.date()),
               "parts": demand.shape[1],
               "abc_counts": pd.Series(CLASSES).value_counts().sort_index().to_dict(),
               "policies": results}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "reorder_simulation.json").write_text(json.dumps(summary, indent=2))

    print(f"Reorder simulation: {summary['start']} .. {summary['end']}, {demand.shape[1]} parts, "
          f"ABC {summary['abc_counts']}")
    print(f"cost: holding {args.holding_rate:.0%}/yr, ${args.order_cost:g} per order, over {args.weeks} weeks")
    print(f"{'policy':34} {'stockout pt-days':>16} {'A/B/C':>11} {'fill%':>7} {'avg inv $':>10} "
          f"{'orders':>7} {'cost $':>8}")
    for name, r in results.items():
        c = r["stockout_part_days_by_class"]
        print(f"{name:34} {r['stockout_part_days']:16d} {c['A']:>3}/{c['B']:>3}/{c['C']:>3} "
              f"{r['fill_rate_pct']:7.2f} {r['avg_inventory_value']:10.0f} {r['orders_placed']:7d} "
              f"{r['total_cost']:8.0f}")


if __name__ == "__main__":
    main()
