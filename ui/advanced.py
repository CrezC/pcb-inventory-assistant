"""Advanced pages: model choice, safety settings and test results, for whoever maintains the forecasts."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from common import APIError, board_picker, get, money, show_error

ROOT = Path(__file__).resolve().parent.parent
SIM_JSON = ROOT / "eval" / "results" / "reorder_simulation.json"


def model_picker(key: str) -> str | None:
    info = get("/forecast/models")
    options = info["models"]
    return st.selectbox("Model", options, index=options.index(info["default"]), key=key,
                        help="Default is the backtest winner")


def forecast_page():
    st.title("Demand forecast")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        bid = board_picker(key="fc_board")
    with c2:
        model = model_picker("fc_model")
    weeks = c3.slider("Weeks ahead", 1, 26, 8)
    with st.spinner("Fitting..."):
        try:
            f = get(f"/forecast/boards/{bid}", (("weeks", weeks), ("model", model), ("history_weeks", 52)))
        except APIError as e:
            show_error(e)
            return
    hist = pd.DataFrame(f["history"]).assign(series="actual")
    fc = pd.DataFrame(f["forecast"]).assign(series=f"forecast ({model})")
    # Join the lines so the forecast starts where the history ends.
    bridge = hist.tail(1).assign(series=fc.series.iloc[0])
    df = pd.concat([hist, bridge, fc])
    chart = (alt.Chart(df).mark_line(point=True)
             .encode(x=alt.X("week:T", title="Week ending"), y=alt.Y("quantity:Q", title="Boards built"),
                     color=alt.Color("series:N", title=None), strokeDash=alt.StrokeDash("series:N", legend=None),
                     tooltip=["week:T", "series:N", alt.Tooltip("quantity:Q", format=".1f")])
             .properties(height=380))
    st.altair_chart(chart, width="stretch")
    a, b, c = st.columns(3)
    a.metric("Last 4 weeks (actual)", f"{hist.quantity.tail(4).sum():.0f}")
    b.metric("Next 4 weeks (forecast)", f"{fc.quantity.head(4).sum():.0f}")
    c.metric(f"Next {weeks} weeks (forecast)", f"{fc.quantity.sum():.0f}")
    st.caption("Weekly builds. Part demand = board forecast x BOM, which drives the Reorder page.")


def reorder_page():
    st.title("Reorder suggestions")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        model = model_picker("ro_model")
    z = c2.select_slider("Safety factor z (A parts)", [0.75, 1.0, 1.28, 1.65, 2.05, 2.33, 3.0], value=1.65,
                         help="1.65 is about 95% protection per order cycle")
    abc = c3.toggle("ABC service levels", value=True,
                    help="Cheap C parts: 99.9% and a quarter's supply per order")
    show_all = c4.toggle("Show parts not due", value=False)
    params = (("model", model), ("z", z), ("abc", str(abc).lower()), ("only_reorder", str(not show_all).lower()))
    with st.spinner("Computing (the first call per model backtests it, ~20 s for xgb, ~1 min for prophet)..."):
        try:
            df = pd.DataFrame(get("/forecast/reorder", params))
        except APIError as e:
            show_error(e)
            return
    if df.empty:
        st.success("Nothing needs ordering.")
        return
    due = df[df.reorder_now]
    a, b, c = st.columns(3)
    a.metric("Parts to order", len(due))
    b.metric("Order value", money(due.order_value.sum()))
    c.metric("Under a week of cover", int((due.days_of_cover.fillna(1e9) < 7).sum()))

    cols = ["part_number", "description", "abc_class", "on_hand", "reserved", "days_of_cover", "lead_time_days",
            "lead_time_demand", "safety_stock", "reorder_point", "suggested_qty", "order_value", "sigma_source"]
    st.dataframe(df[cols], hide_index=True, width="stretch", height=480,
                 column_config={"order_value": st.column_config.NumberColumn(format="$%.2f"),
                                "days_of_cover": st.column_config.NumberColumn(format="%.1f"),
                                "lead_time_demand": st.column_config.NumberColumn(format="%.0f"),
                                "safety_stock": st.column_config.NumberColumn(format="%.0f"),
                                "reorder_point": st.column_config.NumberColumn(format="%.0f")})
    st.download_button("Download as CSV", due[cols].to_csv(index=False), "reorder.csv", "text/csv")
    st.caption("Open purchase orders aren't tracked yet: a part already on order will show up again.")


def results_page():
    st.title("Model results")
    info = get("/forecast/models")
    bt = info.get("backtest")
    st.subheader("Forecast backtest")
    if not bt:
        st.info("No backtest yet. Run `python -m ml.backtest` in the project folder.")
    else:
        st.caption(f"{bt['origins']} origins x {bt['horizon_weeks']}-week horizon, test weeks "
                   f"{bt['test_weeks'][0]} to {bt['test_weeks'][1]}. Winner: **{bt['best_model']}**.")
        rows = [{"model": m, "weekly WAPE %": w["wape"], "weekly MAPE %": w["mape"],
                 f"{bt['horizon_weeks']}-week total WAPE %": bt["horizon_total"][m]["wape"],
                 "bias %": w["bias"]} for m, w in bt["weekly"].items()]
        st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")
        by_h = pd.DataFrame([{"model": m, "weeks ahead": int(h), "WAPE %": v}
                             for m, d in bt["wape_by_horizon"].items() for h, v in d.items()])
        st.altair_chart(alt.Chart(by_h).mark_line(point=True).encode(
            x="weeks ahead:O", y=alt.Y("WAPE %:Q", scale=alt.Scale(zero=False)), color="model:N")
            .properties(height=260, title="Error by forecast horizon (lower is better)"),
            width="stretch")

    st.subheader("Reorder policy simulation")
    if not SIM_JSON.exists():
        st.info("No simulation yet. Run `python -m ml.simulate_reorder` in the project folder.")
        return
    sim = json.loads(SIM_JSON.read_text())
    rows = []
    for name, r in sim["policies"].items():
        family = "fixed rule" if name.startswith("fixed") else name.split(" z=")[0].replace("forecast:", "")
        rows.append({"policy": name, "family": family, "stockout part-days": r["stockout_part_days"],
                     "avg stock $": r["avg_inventory_value"], "orders": r["orders_placed"],
                     "cost $": r.get("total_cost")})
    df = pd.DataFrame(rows)
    st.caption(f"{sim['start']} to {sim['end']}, {sim['parts']} parts. Each point is one setting; "
               "down and left is better.")
    families = sorted(df.family.unique())
    pick = st.multiselect("Policies", families,
                          default=[f for f in families if f in ("fixed rule", "xgb model+abc", "xgb naive")])
    view = df[df.family.isin(pick)]
    st.altair_chart(alt.Chart(view).mark_line(point=True).encode(
        x=alt.X("cost $:Q", scale=alt.Scale(zero=False), title="Cost over the test window ($)"),
        y=alt.Y("stockout part-days:Q"), color="family:N",
        tooltip=["policy", "stockout part-days", "cost $", "orders", "avg stock $"])
        .properties(height=340), width="stretch")
    st.dataframe(view.drop(columns="family"), hide_index=True, width="stretch",
                 column_config={"avg stock $": st.column_config.NumberColumn(format="$%.0f"),
                                "cost $": st.column_config.NumberColumn(format="$%.0f")})
