"""PCB Inventory Assistant dashboard.

A front end for the FastAPI app: every number comes from the API, so the
dashboard and the API can't disagree. Start the API first, then:

    python -m uvicorn app.main:app --reload
    python -m streamlit run ui/streamlit_app.py

Set API_URL to point at an API somewhere other than http://localhost:8000.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ROOT = Path(__file__).resolve().parent.parent
SIM_JSON = ROOT / "eval" / "results" / "reorder_simulation.json"

st.set_page_config(page_title="PCB Inventory Assistant", page_icon="🔧", layout="wide")


# --- API helpers ---------------------------------------------------------------
class APIError(Exception):
    def __init__(self, status: int, detail):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def call(method: str, path: str, **kwargs):
    try:
        r = httpx.request(method, API_URL + path, timeout=300, **kwargs)
    except httpx.TransportError:
        st.error(f"Can't reach the API at {API_URL}. Start it in the project folder with:")
        st.code("python -m uvicorn app.main:app --reload", language="powershell")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise APIError(r.status_code, detail)
    return r.json()


@st.cache_data(ttl=60, show_spinner=False)
def get(path: str, params: tuple = ()):
    """Cached GET. params is a tuple of pairs so it can be hashed."""
    return call("GET", path, params=dict(params))


def refresh():
    st.cache_data.clear()


def show_error(e: APIError):
    if isinstance(e.detail, dict):
        st.error(e.detail.get("message", "Request refused"))
        if "shortages" in e.detail:
            st.dataframe(pd.DataFrame(e.detail["shortages"].items(), columns=["part_number", "short by"]),
                         hide_index=True)
    else:
        st.error(str(e.detail))


def parts_df() -> pd.DataFrame:
    df = pd.DataFrame(get("/parts", (("limit", 1000),)))
    df["stock_value"] = df.on_hand * df.unit_cost
    return df


def boards() -> dict[int, str]:
    return {b["id"]: f"{b['name']} rev {b['revision']}" for b in get("/boards")}


def board_picker(label: str = "Board", key: str | None = None) -> int:
    names = boards()
    return st.selectbox(label, list(names), format_func=names.get, key=key)


def money(x: float) -> str:
    return f"${x:,.0f}"


SHORT_STYLE = "background-color: rgba(255, 75, 75, 0.18)"


# --- Pages -----------------------------------------------------------------------
def overview():
    st.title("Overview")
    parts = parts_df()
    names = boards()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Parts", len(parts))
    c2.metric("Stock value", money(parts.stock_value.sum()))
    c3.metric("Boards", len(names))
    planned = get("/builds/orders", (("status", "planned"),))
    c4.metric("Planned build orders", len(planned))

    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("What can we build right now?")
        rows = []
        for bid, name in names.items():
            chk = call("POST", "/builds/check", json={"board_id": bid, "quantity": 1})
            per = {ln["part_number"]: ln for ln in chk["lines"]}
            limit = min(per.values(), key=lambda ln: ln["available"] // max(ln["required"], 1))
            rows.append({"board": name, "max buildable": chk["max_buildable"],
                         "limited by": limit["part_number"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("From stock on hand; planned orders not reserved.")

    with right:
        st.subheader("Order now")
        with st.spinner("Loading reorder suggestions (the first call per model takes ~20 s)..."):
            try:
                lines = get("/forecast/reorder")
            except APIError as e:
                show_error(e)
                return
        if not lines:
            st.success("Nothing needs ordering this week.")
            return
        df = pd.DataFrame(lines)
        st.metric("Parts to order / total value", f"{len(df)} / {money(df.order_value.sum())}")
        st.dataframe(df[["part_number", "abc_class", "days_of_cover", "lead_time_days", "suggested_qty",
                         "order_value"]].head(10),
                     hide_index=True, width="stretch",
                     column_config={"order_value": st.column_config.NumberColumn(format="$%.2f"),
                                    "days_of_cover": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Most urgent first. Full list on the Reorder page.")


def inventory():
    st.title("Inventory")
    parts = parts_df()

    f1, f2, f3 = st.columns([2, 1, 1])
    q = f1.text_input("Search part #, MPN or description")
    cats = f2.multiselect("Category", sorted(parts.category.unique()))
    low = f3.number_input("Only stock below", min_value=0, value=0, step=50, help="0 = no filter")
    view = parts
    if q:
        m = (view.part_number.str.contains(q, case=False) | view.mpn.fillna("").str.contains(q, case=False)
             | view.description.str.contains(q, case=False))
        view = view[m]
    if cats:
        view = view[view.category.isin(cats)]
    if low:
        view = view[view.on_hand < low]

    st.caption(f"{len(view)} parts, stock value {money(view.stock_value.sum())}")
    st.dataframe(
        view[["part_number", "description", "category", "on_hand", "location", "unit_cost",
              "lead_time_days", "stock_value", "mpn"]],
        hide_index=True, width="stretch", height=380,
        column_config={"unit_cost": st.column_config.NumberColumn(format="$%.4f"),
                       "stock_value": st.column_config.NumberColumn(format="$%.2f")})

    st.divider()
    st.subheader("Part detail and stock movements")
    pn = st.selectbox("Part", view.part_number.tolist() or parts.part_number.tolist())
    part = get(f"/parts/{pn}")
    a, b, c, d = st.columns(4)
    a.metric("On hand", f"{part['on_hand']:,}")
    b.metric("Location", part["location"] or "-")
    c.metric("Lead time", f"{part['lead_time_days']} days")
    d.metric("Unit cost", f"${part['unit_cost']:.4f}")

    form_col, hist_col = st.columns([1, 1.4])
    with form_col:
        with st.form("movement", clear_on_submit=True):
            st.markdown("**Record a stock movement**")
            reason = st.radio("Reason", ["receive", "consume", "adjust"], horizontal=True,
                              help="adjust takes a signed quantity, e.g. -3 after a recount")
            qty = st.number_input("Quantity", value=0, step=1)
            ref = st.text_input("Reference (PO number, recount, ...)")
            if st.form_submit_button("Save", type="primary"):
                try:
                    call("POST", f"/parts/{pn}/movements",
                         json={"reason": reason, "quantity": int(qty), "reference": ref or None})
                    refresh()
                    st.success(f"Saved: {reason} {int(qty)} of {pn}")
                    st.rerun()
                except APIError as e:
                    show_error(e)
        with st.expander("Edit location, cost or lead time"):
            with st.form("edit"):
                loc = st.text_input("Location", part["location"] or "")
                cost = st.number_input("Unit cost ($)", value=float(part["unit_cost"]), min_value=0.0,
                                       format="%.4f")
                lead = st.number_input("Lead time (days)", value=int(part["lead_time_days"]), min_value=0)
                if st.form_submit_button("Update part"):
                    call("PATCH", f"/parts/{pn}",
                         json={"location": loc or None, "unit_cost": cost, "lead_time_days": int(lead)})
                    refresh()
                    st.rerun()
    with hist_col:
        st.markdown("**Movement history**")
        hist = pd.DataFrame(get(f"/parts/{pn}/movements"))
        st.dataframe(hist[["created_at", "reason", "quantity", "reference"]], hide_index=True,
                     width="stretch", height=260)


def boms_page():
    st.title("Boards & BOMs")
    bid = board_picker()
    board = get(f"/boards/{bid}")
    parts = parts_df().set_index("part_number")
    bom = pd.DataFrame(board["bom_lines"])
    bom = bom.join(parts[["description", "category", "on_hand", "unit_cost"]], on="part_number")
    bom["cost per board"] = bom.qty_per_board * bom.unit_cost
    a, b, c = st.columns(3)
    a.metric("BOM lines", len(bom))
    b.metric("Components per board", int(bom.qty_per_board.sum()))
    c.metric("Parts cost per board", f"${bom['cost per board'].sum():.2f}")
    if board["description"]:
        st.caption(board["description"])
    st.dataframe(bom[["part_number", "description", "category", "qty_per_board", "refdes", "on_hand",
                      "cost per board"]],
                 hide_index=True, width="stretch", height=520,
                 column_config={"cost per board": st.column_config.NumberColumn(format="$%.3f")})


def shortage_table(result: dict):
    df = pd.DataFrame(result["lines"])
    styled = df.style.apply(lambda r: [SHORT_STYLE if r.shortage > 0 else ""] * len(r), axis=1)
    st.dataframe(styled, hide_index=True, width="stretch", height=420)


def build_check():
    st.title("Build check")
    single, plan = st.tabs(["One build", "Several builds together"])

    with single:
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            bid = board_picker(key="check_board")
        qty = c2.number_input("Quantity", min_value=1, value=50, step=10)
        reserve = c3.toggle("Reserve stock for planned orders", value=False)
        r = call("POST", "/builds/check",
                 json={"board_id": bid, "quantity": int(qty), "include_open_orders": reserve})
        if r["can_build"]:
            st.success(f"Yes: enough stock for {qty}. Up to {r['max_buildable']} can be built.")
        else:
            st.error(f"Short on {r['total_shortage_lines']} parts. Only {r['max_buildable']} can be built "
                     f"now. Earliest full kit if ordered today: ~{r['longest_lead_time_days']} days "
                     f"({date.today() + timedelta(days=r['longest_lead_time_days']):%d %b}).")
        shortage_table(r)

    with plan:
        st.caption("Builds share the same stock: two that pass alone can fail together.")
        names = boards()
        default = pd.DataFrame({"board": [names[min(names)]], "quantity": [30]})
        edited = st.data_editor(
            default, num_rows="dynamic", hide_index=True,
            column_config={"board": st.column_config.SelectboxColumn(options=list(names.values()),
                                                                     required=True),
                           "quantity": st.column_config.NumberColumn(min_value=1, step=1, required=True)})
        by_name = {v: k for k, v in names.items()}
        builds = [{"board_id": by_name[b], "quantity": int(q)}
                  for b, q in zip(edited.board, edited.quantity) if b in by_name and pd.notna(q)]
        if builds:
            r = call("POST", "/builds/check-plan", json={"builds": builds})
            if r["can_build"]:
                st.success("The whole plan fits in current stock.")
            else:
                st.error(f"The plan is short on {r['total_shortage_lines']} parts "
                         f"(longest lead time {r['longest_lead_time_days']} days).")
            shortage_table(r)


def orders_page():
    st.title("Build orders")
    names = boards()
    with st.form("new_order", clear_on_submit=True):
        st.markdown("**Plan a build**")
        c1, c2, c3 = st.columns([2, 1, 1])
        bid = c1.selectbox("Board", list(names), format_func=names.get)
        qty = c2.number_input("Quantity", min_value=1, value=20)
        due = c3.date_input("Due", value=date.today() + timedelta(days=14))
        if st.form_submit_button("Create order", type="primary"):
            o = call("POST", "/builds/orders", json={"board_id": bid, "quantity": int(qty),
                                                    "due_date": due.isoformat()})
            refresh()
            st.success(f"Order #{o['id']} planned.")

    status = st.segmented_control("Show", ["planned", "completed", "cancelled", "all"], default="planned")
    params = () if status in (None, "all") else (("status", status),)
    orders = pd.DataFrame(get("/builds/orders", params))
    if orders.empty:
        st.info("No orders here yet.")
        return
    orders["board"] = orders.board_id.map(names)
    st.dataframe(orders[["id", "board", "quantity", "due_date", "status", "created_at"]],
                 hide_index=True, width="stretch")

    planned = orders[orders.status == "planned"]
    if planned.empty:
        return
    st.markdown("**Act on a planned order**")
    st.caption("Completing an order takes its parts out of stock and adds the build to the forecast history. "
               "The forecast counts it once the week is over.")
    c1, c2, c3 = st.columns([2, 1, 1])
    oid = c1.selectbox("Order", planned.id.tolist(),
                       format_func=lambda i: f"#{i}: {planned.set_index('id').loc[i, 'quantity']} x "
                                             f"{planned.set_index('id').loc[i, 'board']}")
    if c2.button("Complete (consume stock)", type="primary", width="stretch"):
        try:
            call("POST", f"/builds/orders/{oid}/complete")
            refresh()
            st.success(f"Order #{oid} completed; parts deducted from stock.")
            st.rerun()
        except APIError as e:
            show_error(e)
    if c3.button("Cancel order", width="stretch"):
        call("POST", f"/builds/orders/{oid}/cancel")
        refresh()
        st.rerun()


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


# --- Part matching -------------------------------------------------------------------
EXAMPLE_LINES = """100x RC0603FR-0710KL (cut tape)
250x 104 0603 ceramic
50x 10K res
R 4K7 063
10x BAT54S schottky
5x LDO 3.3V 800MA SOT-223"""


def split_qty(line: str) -> tuple[int, str]:
    """'100x RC0603...' -> (100, line). Lines without a quantity get 0."""
    m = re.match(r"\s*(\d+)\s*[xX]\s+", line)
    return (int(m[1]), line) if m else (0, line)


def match_page():
    st.title("Match messy part names")
    st.caption("Paste invoice lines, a packing slip or a customer BOM, one part per line. "
               "Clear lines are matched by rules; Claude looks at the unsure ones. "
               "Only confident matches are ticked; check the rest before receiving.")
    text = st.text_area("Lines", EXAMPLE_LINES, height=180)
    use_llm = st.toggle("Ask Claude about unsure lines", value=True,
                        help="Needs `ant auth login` or ANTHROPIC_API_KEY where the API runs.")
    if st.button("Match", type="primary"):
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            st.warning("Paste at least one line.")
            return
        with st.spinner("Matching..."):
            try:
                st.session_state.match = call("POST", "/match", json={"lines": lines, "use_llm": use_llm})
            except APIError as e:
                show_error(e)
                return
    res = st.session_state.get("match")
    if not res:
        return
    if res.get("note"):
        st.info(res["note"])
    results = res["results"]
    def status(r):
        if not r["needs_review"]:
            return "ok"
        return "confirm" if r["source"] == "llm" and r["confidence"] == "medium" else "check"

    statuses = [status(r) for r in results]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lines", len(results))
    c2.metric("Matched with confidence", statuses.count("ok"))
    c3.metric("Claude's guess, confirm it", statuses.count("confirm"))
    c4.metric("Need a person to choose", statuses.count("check"))
    st.caption("ok: ticked for you. confirm: Claude's likely pick (usually a typo); tick it if it's right. "
               "check: several parts fit; pick the right one.")

    all_parts = parts_df().part_number.tolist()
    rows = []
    for r, stat in zip(results, statuses):
        qty, _ = split_qty(r["text"])
        rows.append({"receive": not r["needs_review"] and qty > 0, "line": r["text"].strip(),
                     "part_number": r["part_number"], "qty": qty,
                     "status": stat,
                     "by": r["source"], "confidence": r["confidence"], "why": r["reason"],
                     "other candidates": ", ".join(c["part_number"] for c in r["candidates"][:4]
                                                   if c["part_number"] != r["part_number"])})
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, width="stretch", key="match_editor",
        disabled=["line", "status", "by", "confidence", "why", "other candidates"],
        column_config={
            "receive": st.column_config.CheckboxColumn("Receive?", width="small"),
            "part_number": st.column_config.SelectboxColumn("Part #", options=all_parts, width="medium"),
            "qty": st.column_config.NumberColumn("Qty", min_value=0, step=1, width="small"),
        })
    pick = edited[edited.receive & edited.part_number.notna() & (edited.qty > 0)]
    st.download_button("Download as CSV", edited.to_csv(index=False), "matched_lines.csv", "text/csv")
    ref = st.text_input("Reference for the stock movements", "invoice")
    if st.button(f"Receive {len(pick)} ticked lines into stock", disabled=pick.empty):
        for row in pick.itertuples():
            call("POST", f"/parts/{row.part_number}/movements",
                 json={"reason": "receive", "quantity": int(row.qty), "reference": ref})
        refresh()
        st.success(f"Received {int(pick.qty.sum())} pieces across {len(pick)} parts.")


# --- Navigation --------------------------------------------------------------------
# --- Assistant -----------------------------------------------------------------------
EXAMPLE_QUESTIONS = [
    "Can we build 50 RF-AMP-100 next week?",
    "What should I order this week, and how much will it cost?",
    "Which boards use the 10K 0603 resistor, and how many do we have?",
    "If we build 30 LED-DRV-400 and 40 MCU-CTRL-200, what's short?",
]


def show_turn(turn: dict):
    st.markdown(turn["reply"] or "_(no answer)_")
    if turn.get("error"):
        st.warning(turn["error"])
    calls = turn.get("tool_calls") or []
    if calls:
        with st.expander(f"How it answered: {len(calls)} tool call{'s' if len(calls) != 1 else ''}"):
            for c in calls:
                args = ", ".join(f"{k}={v!r}" for k, v in c["input"].items())
                status = "error" if c["is_error"] else ("ran" if c["ran"] else f"not run ({c['permission']})")
                st.markdown(f"`{c['name']}({args})` · {status}")
    bits = []
    if turn.get("session_cost_usd") is not None:
        bits.append(f"chat cost so far ${turn['session_cost_usd']:.2f} (list price)")
    if turn.get("trace_url"):
        bits.append(f"[trace in the Console]({turn['trace_url']})")
    if bits:
        st.caption(" · ".join(bits))


def assistant_page():
    st.title("Ask the assistant")
    st.caption("Ask about stock, BOMs, builds, forecasts and reorders in plain language. Claude "
               "answers by calling read-only tools on this database, so it can't change anything.")
    chat = st.session_state.setdefault("chat", {"session_id": None, "messages": []})
    if st.button("New chat", disabled=not chat["messages"]):
        st.session_state.chat = {"session_id": None, "messages": []}
        st.rerun()

    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                show_turn(m["turn"])
            else:
                st.markdown(m["text"])

    question = st.chat_input("e.g. Can we build 50 RF-AMP-100 next week?")
    if not chat["messages"]:
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if cols[i % 2].button(q, key=f"ex{i}", width="stretch"):
                question = q
    if not question:
        return
    chat["messages"].append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Looking it up..."):
                turn = call("POST", "/agent/chat",
                            json={"message": question, "session_id": chat["session_id"]})
        except APIError as e:
            chat["messages"].pop()
            if e.status == 503:
                st.info(str(e.detail))
            else:
                show_error(e)
            return
        chat["session_id"] = turn["session_id"]
        chat["messages"].append({"role": "assistant", "turn": turn})
        show_turn(turn)


pages = st.navigation({
    "Assistant": [st.Page(assistant_page, title="Ask the assistant", icon="💬", url_path="ask")],
    "Inventory": [st.Page(overview, title="Overview", icon="📊", default=True),
                  st.Page(inventory, title="Parts & stock", icon="📦", url_path="parts"),
                  st.Page(boms_page, title="Boards & BOMs", icon="🧩", url_path="boms")],
    "Production": [st.Page(build_check, title="Build check", icon="✅", url_path="check"),
                   st.Page(orders_page, title="Build orders", icon="🛠️", url_path="orders")],
    "Planning": [st.Page(forecast_page, title="Forecast", icon="📈", url_path="forecast"),
                 st.Page(reorder_page, title="Reorder", icon="🛒", url_path="reorder"),
                 st.Page(results_page, title="Model results", icon="🧪", url_path="results")],
    "Purchasing": [st.Page(match_page, title="Match part names", icon="🔎", url_path="match")],
})
with st.sidebar:
    st.caption(f"API: {API_URL}")
    if st.button("Refresh data", width="stretch"):
        refresh()
        st.rerun()
pages.run()
