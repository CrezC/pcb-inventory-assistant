"""The everyday pages, written for people who know the shop, not the software.

Each page is one job. Every number comes from the API.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from common import (CATEGORY_NAMES, APIError, boards, call, category_name, done, get, go, local_time, money,
                    parts_df, plural, price, refresh, show_done, show_error)


def day(d: date) -> str:
    return f"{d:%a} {d.day} {d:%b}" + (f" {d.year}" if d.year != date.today().year else "")


def no_boards() -> bool:
    """True (with a way forward) when there is nothing to build yet."""
    if boards():
        return False
    st.info("There are no boards yet. Add your first one to get started.")
    if st.button("Add a board", type="primary"):
        go("boards")
    return True


# --- Home ------------------------------------------------------------------------
JOBS = [
    ("receive", ":material/local_shipping:", "A delivery arrived", "Paste the packing slip and add it to stock."),
    ("check", ":material/fact_check:", "Can we build it?", "See if there are enough parts for a build."),
    ("order", ":material/shopping_cart:", "What should I order?", "A shopping list, most urgent first."),
    ("parts", ":material/search:", "Find a part", "How many we have, and which shelf it's on."),
    ("builds", ":material/build:", "Plan or finish a build", "Finishing a build takes its parts out of stock."),
    ("ask", ":material/chat:", "Ask a question", "Type it in your own words."),
]


def home():
    st.title("What would you like to do?")
    show_done()
    for start in (0, 3):
        for col, (page, icon, title, text) in zip(st.columns(3), JOBS[start:start + 3]):
            with col.container(border=True, height="stretch"):
                if st.button(title, icon=icon, key=f"job_{page}", width="stretch", type="primary"):
                    go(page)
                st.markdown(text)

    st.subheader("Needs attention", divider="gray")
    parts = parts_df()
    planned = get("/builds/orders", (("status", "planned"),))
    out = parts[parts.on_hand <= 0]
    late = [o for o in planned if o["due_date"] and date.fromisoformat(o["due_date"]) < date.today()]
    names = boards()
    if not out.empty:
        shown = ", ".join(out.part_number.head(5)) + (" and more" if len(out) > 5 else "")
        st.warning(f"**Out of stock:** {shown}", icon=":material/inventory_2:")
    for o in late:
        st.warning(f"**Build #{o['id']} is overdue:** {o['quantity']} × {names.get(o['board_id'])}, due "
                   f"{day(date.fromisoformat(o['due_date']))}.", icon=":material/schedule:")
    if names:
        with st.spinner("Checking what needs ordering. The first time after starting takes about 20 seconds..."):
            try:
                lines = get("/forecast/reorder")
            except APIError:  # no build history yet
                lines = None
        if lines:
            total = sum(x["order_value"] for x in lines)
            st.info(f"**{plural(len(lines), 'part')} should be ordered**, about {money(total)} in total. "
                    "See *What to order*.", icon=":material/shopping_cart:")
        elif lines == [] and out.empty and not late:
            st.success("Everything looks good. Nothing needs ordering.", icon=":material/check_circle:")

    if names:
        st.subheader("What we could build today", divider="gray")
        rows = []
        for bid, name in names.items():
            chk = call("POST", "/builds/check", json={"board_id": bid, "quantity": 1, "include_open_orders": True})
            if chk["lines"]:
                first = min(chk["lines"], key=lambda x: x["available"] // max(x["required"], 1))
                rows.append({"Board": name, "We could build": max(chk["max_buildable"], 0),
                             "Runs out first": f"{first['part_number']} ({first['description']})"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("For each board on its own, after setting aside parts for builds already planned.")


# --- Find a part -------------------------------------------------------------------
def parts_page():
    st.title("Parts")
    show_done()
    find, add = st.tabs(["Find a part", "Add a new part"])
    with find:
        find_part()
    with add:
        add_part()


def find_part():
    parts = parts_df()
    if parts.empty:
        st.info("There are no parts yet. Use the *Add a new part* tab.")
        return
    labels = {p.part_number: f"{p.part_number}  ·  {p.description}" for p in parts.itertuples()}
    pn = st.selectbox("Which part?", list(labels), format_func=labels.get, index=None, key="part_pick",
                      placeholder="Click here and type, for example: 10K 0603")
    if pn:
        part_detail(pn)
        return

    with st.container(horizontal=True, vertical_alignment="bottom"):
        kinds = st.multiselect("Show only", sorted(parts.category.unique(), key=category_name),
                               format_func=category_name, placeholder="All kinds of parts")
        only_out = st.toggle("Only parts that are out of stock")
    view = parts[parts.category.isin(kinds)] if kinds else parts
    view = view[view.on_hand <= 0] if only_out else view
    st.dataframe(
        pd.DataFrame({"Part": view.part_number, "What it is": view.description,
                      "Kind": view.category.map(category_name), "In stock": view.on_hand,
                      "Shelf": view.location.fillna("-"), "Price each": view.unit_cost.map(price),
                      "Delivery takes": view.lead_time_days.map(lambda d: plural(int(d), "day"))}),
        hide_index=True, width="stretch", height=460)
    st.caption(f"{plural(len(view), 'part')}, worth {money(view.stock_value.sum())}.")


REASONS = {"receive": "Arrived", "consume": "Used", "adjust": "Count corrected"}


def reference_text(ref: str | None) -> str:
    if not ref:
        return ""
    if ref == "initial-count":
        return "Starting stock"
    return f"Build #{ref[6:]}" if ref.startswith("order:") else ref


def part_detail(pn: str):
    try:
        part = get(f"/parts/{pn}")
    except APIError as e:
        show_error(e)
        return
    st.subheader(part["description"])
    a, b, c, d = st.columns(4)
    a.metric("In stock", f"{part['on_hand']:,}")
    b.metric("Shelf", part["location"] or "Not set")
    c.metric("Price each", price(part["unit_cost"]))
    d.metric("Delivery takes", plural(part["lead_time_days"], "day"))

    st.markdown("**What happened?**")
    arrived, used, counted, details = st.tabs(["Some arrived", "Some were used or lost", "I counted them",
                                               "Change details"])
    with arrived, st.form(f"arrived_{pn}", clear_on_submit=True, border=False):
        n = st.number_input("How many arrived?", min_value=1, value=None, step=1, placeholder="Type a number")
        ref = st.text_input("Order or invoice number (optional)")
        if st.form_submit_button("Add to stock", type="primary"):
            move(pn, "receive", n, ref, lambda now: f"Added {n:,} × {pn}. There are now {now:,}.")
    with used, st.form(f"used_{pn}", clear_on_submit=True, border=False):
        n = st.number_input("How many were used or lost?", min_value=1, value=None, step=1,
                            placeholder="Type a number")
        why = st.text_input("What for? (optional)", placeholder="For example: repair, dropped, sample")
        if st.form_submit_button("Take out of stock", type="primary"):
            move(pn, "consume", n, why, lambda now: f"Took out {n:,} × {pn}. There are now {now:,}.")
        st.caption("Finishing a planned build does this for you.")
    with counted, st.form(f"counted_{pn}", clear_on_submit=True, border=False):
        n = st.number_input("How many are really on the shelf?", min_value=0, value=None, step=1,
                            placeholder=f"The computer says {part['on_hand']:,}")
        if st.form_submit_button("Correct the count", type="primary"):
            if n is None:
                st.warning("Type how many you counted first.")
            else:
                # Compare with stock right now, not with what this page loaded earlier.
                now = call("GET", f"/parts/{pn}")["on_hand"]
                if n == now:
                    st.success(f"The count is already right: {now:,}.")
                else:
                    move(pn, "adjust", int(n) - now, "recount",
                         lambda after: f"Corrected {pn} from {now:,} to {after:,}.")
    with details, st.form(f"edit_{pn}", border=False):
        shelf = st.text_input("Shelf", part["location"] or "")
        cost = st.number_input("Price each ($)", value=float(part["unit_cost"]), min_value=0.0, format="%.4f")
        lead = st.number_input("Days for delivery", value=int(part["lead_time_days"]), min_value=0)
        if st.form_submit_button("Save", type="primary"):
            try:
                call("PATCH", f"/parts/{pn}", json={"location": shelf.strip() or None, "unit_cost": cost,
                                                    "lead_time_days": int(lead)})
            except APIError as e:
                show_error(e)
            else:
                done(f"Saved the details of {pn}.")

    with st.expander("History of this part"):
        hist = get(f"/parts/{pn}/movements")
        if hist:
            st.dataframe(pd.DataFrame([{"When": local_time(m["created_at"]), "What": REASONS[m["reason"]],
                                        "Change": f"{m['quantity']:+,}", "Note": reference_text(m["reference"])}
                                       for m in hist]),
                         hide_index=True, width="stretch",
                         column_config={"When": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm")})
        else:
            st.caption("Nothing yet.")


def move(pn: str, reason: str, quantity: int | None, ref: str, message):
    if quantity is None:
        st.warning("Type a number first.")
        return
    try:
        call("POST", f"/parts/{pn}/movements",
             json={"reason": reason, "quantity": int(quantity), "reference": ref.strip() or None})
        now = call("GET", f"/parts/{pn}")["on_hand"]
    except APIError as e:
        if e.status == 409:
            st.error(f"There are only {call('GET', f'/parts/{pn}')['on_hand']:,} in stock, so {quantity:,} can't be "
                     "taken out. If the shelf says otherwise, use *I counted them* first.")
        else:
            show_error(e)
        return
    done(message(now))


def add_part():
    known = parts_df().category.unique().tolist()
    kinds = list(CATEGORY_NAMES) + [c for c in known if c not in CATEGORY_NAMES]
    with st.form("add_part", border=False):
        a, b = st.columns(2)
        pn = a.text_input("Part number *", placeholder="RES-0603-10K", help="Your own name for it. It can't be "
                          "changed later.")
        kind = b.selectbox("Kind *", kinds, format_func=category_name, index=None, placeholder="Choose one")
        what = st.text_input("What is it? *", placeholder="Resistor 10K 1% 0603")
        a, b, c = st.columns(3)
        count = a.number_input("How many do you have now?", min_value=0, value=0, step=1)
        shelf = b.text_input("Shelf", placeholder="A1-05")
        lead = c.number_input("Days for delivery", min_value=0, value=14, step=1)
        a, b, c = st.columns(3)
        cost = a.number_input("Price each ($)", min_value=0.0, value=0.0, format="%.4f")
        maker = b.text_input("Maker")
        mpn = c.text_input("Maker's part number", help="Printed on the reel or bag. It helps match deliveries.")
        if st.form_submit_button("Add this part", type="primary"):
            pn = pn.strip().upper()
            if not (pn and kind and what.strip()):
                st.warning("Please fill in the part number, the kind and what it is.")
                return
            if not re.fullmatch(r"[A-Z0-9._+\-]+", pn):
                st.warning("Use only letters, numbers, dots and dashes in the part number (no spaces or slashes).")
                return
            try:
                call("POST", "/parts", json={
                    "part_number": pn, "category": kind, "description": what.strip(), "on_hand": int(count),
                    "location": shelf.strip() or None, "lead_time_days": int(lead), "unit_cost": cost,
                    "manufacturer": maker.strip() or None, "mpn": mpn.strip() or None})
            except APIError as e:
                show_error(e)
            else:
                done(f"Added {pn}. You can now find it in the list and use it on boards.")


# --- Deliveries --------------------------------------------------------------------
EXAMPLE_LINES = """100x RC0603FR-0710KL (cut tape)
250x 104 0603 ceramic
50x 10K res
R 4K7 063
10x BAT54S schottky
5x LDO 3.3V 800MA SOT-223"""

STATUS_NAMES = {"ok": "Sure", "count": "Sure, but how many?", "confirm": "Likely, please check", "check": "Not sure, please choose"}


def split_qty(line: str) -> int:
    """'100x RC0603...' -> 100. Lines without a quantity get 0."""
    m = re.match(r"\s*(\d+)\s*[xX]\s+", line)
    return int(m[1]) if m else 0


def status_of(r: dict) -> str:
    if not r["needs_review"]:
        return "ok" if split_qty(r["text"]) else "count"
    return "confirm" if r["source"] == "llm" and r["confidence"] == "medium" else "check"


def use_example():
    st.session_state["delivery_text"] = EXAMPLE_LINES


def receive_page():
    st.title("A delivery arrived")
    if st.session_state.pop("delivery_done", False):  # start empty, so the same slip isn't added again
        st.session_state["delivery_text"] = st.session_state["delivery_ref"] = ""
    show_done()
    st.markdown("**Step 1. Copy the lines from the packing slip or invoice and paste them here**, one part per line. "
                "Messy names are fine.")
    text = st.text_area("Delivery lines", key="delivery_text", height=170, label_visibility="collapsed",
                        placeholder="100x RC0603FR-0710KL\n250x 104 0603 ceramic\n50x 10K resistor")
    with st.container(horizontal=True):
        find = st.button("Find these parts", type="primary", icon=":material/search:")
        st.button("Show me an example", on_click=use_example)
    if find:
        lines = [x for x in text.splitlines() if x.strip()]
        if not lines:
            st.warning("Paste at least one line first.")
            return
        if len(lines) > 200:
            st.warning(f"That's {len(lines)} lines. Please do at most 200 at a time.")
            return
        with st.spinner("Matching names to your parts..."):
            try:
                st.session_state["match"] = call("POST", "/match", json={"lines": lines})
            except APIError as e:
                show_error(e)
                return
        st.session_state["match_id"] = st.session_state.get("match_id", 0) + 1
    res = st.session_state.get("match")
    if not res:
        return

    st.divider()
    results = res["results"]
    statuses = [status_of(r) for r in results]
    st.markdown("**Step 2. Check the list.** Lines we're sure about are already ticked. For the others, choose the "
                "right part, type how many arrived, and tick the box. Double-click a cell to change it.")
    if res.get("note"):
        st.caption("Claude isn't connected on this computer, so more lines than usual need your help.")
    unsure = len(statuses) - statuses.count("ok")
    st.markdown(f":green-badge[{statuses.count('ok')} sure] :orange-badge[{unsure} to check]")

    parts = parts_df()
    labels = {p.part_number: f"{p.part_number}  ·  {p.description}" for p in parts.itertuples()}
    back = {v: k for k, v in labels.items()}
    rows = [{"add": s == "ok", "line": r["text"].strip(),
             "part": labels.get(r["part_number"]), "qty": split_qty(r["text"]) or None, "status": STATUS_NAMES[s],
             "other": ", ".join(c["part_number"] for c in r["candidates"][:4]
                                if c["part_number"] != r["part_number"]) if r["needs_review"] else ""}
            for r, s in zip(results, statuses)]
    if not any(r["other"] for r in rows):
        rows = [{k: v for k, v in r.items() if k != "other"} for r in rows]
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, width="stretch", key=f"delivery_{st.session_state.get('match_id', 0)}",
        disabled=["line", "status", "other"],
        column_config={
            "add": st.column_config.CheckboxColumn("Add?", width="small"),
            "line": st.column_config.TextColumn("On the slip"),
            "part": st.column_config.SelectboxColumn("Your part", options=list(back),
                                                     width="medium"),
            "qty": st.column_config.NumberColumn("How many", min_value=1, step=1),
            "status": st.column_config.TextColumn("How sure?"),
            "other": st.column_config.TextColumn("Could also be"),
        })
    ticked = edited[edited["add"].fillna(False).astype(bool)]
    pick = ticked[ticked.part.notna() & (ticked.qty.fillna(0) > 0)]
    if len(pick) < len(ticked):
        st.warning(f"{plural(len(ticked) - len(pick), 'ticked line')} still needs a part or a number, "
                   "and won't be added.")

    st.markdown("**Step 3. Add them to stock.**")
    ref = st.text_input("Order or invoice number (optional)", key="delivery_ref")
    if st.button(f"Add {plural(len(pick), 'ticked line')} to stock", type="primary", disabled=pick.empty,
                 icon=":material/add:"):
        added = 0
        for row in pick.itertuples():
            try:
                call("POST", f"/parts/{back[row.part]}/movements",
                     json={"reason": "receive", "quantity": int(row.qty), "reference": ref.strip() or "delivery"})
            except APIError as e:
                refresh()
                show_error(e)
                st.error(f"Stopped at “{row.line}”. The {added} ticked lines before it were added, so don't add "
                         "those again.")
                return
            added += 1
        skipped = len(results) - added
        # Forget the list, so pressing the button twice can't add the delivery twice.
        del st.session_state["match"]
        st.session_state["delivery_done"] = True
        done(f"Added {int(pick.qty.sum()):,} pieces ({plural(added, 'line')}) to stock."
             + (f" {plural(skipped, 'line was', 'lines were')} not added." if skipped else ""))


# --- Can we build it? -----------------------------------------------------------------
def missing_parts(result: dict):
    short = [x for x in result["lines"] if x["shortage"] > 0]
    if short:
        st.markdown("**Parts we're missing**")
        st.dataframe(pd.DataFrame([{"Part": x["part_number"], "What it is": x["description"],
                                    "Need": x["required"], "Have": max(x["available"], 0),
                                    "Missing": x["shortage"], "Delivery takes": plural(x["lead_time_days"], "day")}
                                   for x in short]), hide_index=True, width="stretch")
    with st.expander("Show every part for this build"):
        st.dataframe(pd.DataFrame([{"Part": x["part_number"], "What it is": x["description"],
                                    "Need": x["required"], "In stock": x["on_hand"],
                                    "Set aside for planned builds": x["reserved"]}
                                   for x in result["lines"]]), hide_index=True, width="stretch")


def ready_by(result: dict) -> str:
    days = result["longest_lead_time_days"]
    return f"If you order today, everything should be here around **{day(date.today() + timedelta(days=days))}**."


def check_page():
    st.title("Can we build it?")
    show_done()
    if no_boards():
        return
    names = boards()
    one, several = st.tabs(["One board", "Several boards together"])
    with one:
        a, b = st.columns([2, 1])
        bid = a.selectbox("Which board?", list(names), format_func=names.get, key="check_board")
        qty = int(b.number_input("How many?", min_value=1, value=10, step=1, key="check_qty"))
        reserve = st.toggle("Leave parts aside for builds already planned", value=True, key="check_reserve")
        r = call("POST", "/builds/check", json={"board_id": bid, "quantity": qty, "include_open_orders": reserve})
        if not r["lines"]:
            st.info("This board has no parts list yet, so there's nothing to check.")
        else:
            most = max(r["max_buildable"], 0)
            if r["can_build"]:
                st.success(f"**Yes.** There are enough parts for {qty:,}. The most we could build is {most:,}.",
                           icon=":material/check_circle:")
            else:
                st.error(f"**Not yet.** We can build {most:,} of the {qty:,}. "
                         f"{plural(r['total_shortage_lines'], 'part is', 'parts are')} missing. {ready_by(r)}",
                         icon=":material/cancel:")
            if st.button(f"Plan this build of {qty:,}", icon=":material/event:"):
                st.session_state["plan_board"], st.session_state["plan_qty"] = bid, qty
                go("builds")
            missing_parts(r)

    with several:
        st.markdown("Builds share the same shelves: two that each fit may not fit together.")
        by_name = {v: k for k, v in names.items()}
        first = list(by_name)[0]
        edited = st.data_editor(
            pd.DataFrame({"board": [first], "qty": [10]}), num_rows="dynamic", hide_index=True, key="several",
            column_config={"board": st.column_config.SelectboxColumn("Board", options=list(by_name), required=True,
                                                                     width="large"),
                           "qty": st.column_config.NumberColumn("How many", min_value=1, step=1, required=True)})
        st.caption("Click the empty row at the bottom to add another board.")
        builds = [{"board_id": by_name[b], "quantity": int(q)} for b, q in zip(edited.board, edited.qty)
                  if b in by_name and pd.notna(q)]
        if builds:
            r = call("POST", "/builds/check-plan", json={"builds": builds})
            if r["can_build"]:
                st.success("**Yes.** There are enough parts for all of these.", icon=":material/check_circle:")
            else:
                st.error(f"**Not yet.** {plural(r['total_shortage_lines'], 'part is', 'parts are')} missing. "
                         f"{ready_by(r)}", icon=":material/cancel:")
            missing_parts(r)
            st.caption("This doesn't set parts aside for builds already planned.")


# --- Builds ------------------------------------------------------------------------------
@st.dialog("Finish this build?")
def finish_dialog(order: dict, name: str):
    st.markdown(f"This records **{order['quantity']} × {name}** as built today and takes their parts out of stock. "
                "It can't be undone with one click.")
    if st.button("Yes, it's built", type="primary", width="stretch"):
        try:
            call("POST", f"/builds/orders/{order['id']}/complete")
        except APIError as e:
            show_error(e)
        else:
            done(f"Build #{order['id']} is finished: {order['quantity']} × {name}. Its parts were taken out of stock.")


@st.dialog("Cancel this build?")
def cancel_dialog(order: dict, name: str):
    st.markdown(f"**{order['quantity']} × {name}** won't be built. Stock doesn't change.")
    if st.button("Yes, cancel the build", type="primary", width="stretch"):
        try:
            call("POST", f"/builds/orders/{order['id']}/cancel")
        except APIError as e:
            show_error(e)
        else:
            done(f"Build #{order['id']} is cancelled.")


def builds_page():
    st.title("Builds")
    show_done()
    if no_boards():
        return
    names = boards()
    with st.form("plan"):
        st.markdown("**Plan a new build**")
        a, b, c = st.columns([2, 1, 1])
        ids = list(names)
        wanted = st.session_state.get("plan_board")
        bid = a.selectbox("Which board?", ids, format_func=names.get,
                          index=ids.index(wanted) if wanted in ids else 0)
        qty = b.number_input("How many?", min_value=1, value=st.session_state.get("plan_qty", 10), step=1)
        due = c.date_input("Needed by", value=date.today() + timedelta(days=14))
        if st.form_submit_button("Plan this build", type="primary"):
            try:
                o = call("POST", "/builds/orders", json={"board_id": bid, "quantity": int(qty),
                                                         "due_date": due.isoformat() if due else None})
            except APIError as e:
                show_error(e)
            else:
                st.session_state.pop("plan_board", None)
                st.session_state.pop("plan_qty", None)
                done(f"Planned build #{o['id']}: {int(qty)} × {names[bid]}.")

    st.subheader("Planned", divider="gray")
    orders = get("/builds/orders")
    planned = [o for o in orders if o["status"] == "planned"]
    if not planned:
        st.caption("Nothing is planned.")
    for o in planned:
        name = names.get(o["board_id"], "?")
        with st.container(border=True):
            a, b, c = st.columns([3, 1.2, 1.2], vertical_alignment="center")
            due = f"needed by {day(date.fromisoformat(o['due_date']))}" if o["due_date"] else "no date set"
            a.markdown(f"**{o['quantity']} × {name}**  \nBuild #{o['id']}, {due}")
            if b.button("It's built", key=f"finish_{o['id']}", type="primary", width="stretch"):
                finish_dialog(o, name)
            if c.button("Cancel build", key=f"cancel_{o['id']}", width="stretch"):
                cancel_dialog(o, name)

    past = [o for o in orders if o["status"] != "planned"]
    if past:
        with st.expander(f"Past builds ({len(past)})"):
            st.dataframe(pd.DataFrame([{"Build": f"#{o['id']}", "Board": names.get(o["board_id"], "?"),
                                        "How many": o["quantity"],
                                        "Result": "Built" if o["status"] == "completed" else "Cancelled"}
                                       for o in reversed(past)]), hide_index=True, width="stretch")
    st.caption("Mark every build when it's finished. The order suggestions learn from them.")


# --- What to order ----------------------------------------------------------------------------
def order_page():
    st.title("What to order")
    st.markdown("Based on how fast parts are used and how long delivery takes.")
    with st.spinner("Working it out. The first time after starting takes about 20 seconds..."):
        try:
            lines = get("/forecast/reorder")
        except APIError as e:
            if e.status == 404:
                st.info("There isn't enough build history yet to suggest orders. Mark builds as finished on the "
                        "*Builds* page, and suggestions will appear after the first full week (Monday to Sunday).")
            else:
                show_error(e)
            return
    if not lines:
        st.success("Nothing needs ordering right now.", icon=":material/check_circle:")
        return

    def urgent(x):
        return x["days_of_cover"] is not None and x["days_of_cover"] < x["lead_time_days"]

    a, b, c = st.columns(3)
    a.metric("Parts to order", len(lines))
    b.metric("Total cost", money(sum(x["order_value"] for x in lines)))
    c.metric("Urgent", sum(map(urgent, lines)), help="Stock is expected to run out before a new order could arrive.")
    df = pd.DataFrame([{
        "When": "Urgent" if urgent(x) else "This week", "Part": x["part_number"], "What it is": x["description"],
        "Order this many": x["suggested_qty"], "Cost": x["order_value"], "In stock": x["on_hand"],
        "Lasts about": "?" if x["days_of_cover"] is None else plural(round(x["days_of_cover"]), "day"),
        "Delivery takes": plural(x["lead_time_days"], "day")}
        for x in sorted(lines, key=lambda x: not urgent(x))])
    st.dataframe(df, hide_index=True, width="stretch", height=min(480, 38 + 35 * len(df)),
                 column_config={"Cost": st.column_config.NumberColumn(format="$%.2f")})
    # utf-8-sig, so Excel shows symbols such as Ω correctly.
    st.download_button("Download this list for Excel", df.to_csv(index=False).encode("utf-8-sig"),
                       f"parts-to-order-{date.today():%Y-%m-%d}.csv", "text/csv", type="primary",
                       icon=":material/download:")
    st.warning("**Already ordered some of these?** The program doesn't know about orders on their way, so a part "
               "stays on this list until it arrives and you add it to stock.", icon=":material/info:")


# --- Boards ----------------------------------------------------------------------------------
def boards_page():
    st.title("Boards")
    show_done()
    see, add = st.tabs(["See a board", "Add a new board"])
    with see:
        see_board()
    with add:
        add_board()


def see_board():
    names = boards()
    if not names:
        st.info("There are no boards yet. Use the *Add a new board* tab.")
        return
    bid = st.selectbox("Which board?", list(names), format_func=names.get, key="see_board")
    board = get(f"/boards/{bid}")
    if board["description"]:
        st.caption(board["description"])
    if not board["bom_lines"]:
        st.info("This board has no parts list.")
        return
    bom = pd.DataFrame(board["bom_lines"]).join(
        parts_df().set_index("part_number")[["description", "on_hand", "unit_cost"]], on="part_number")
    a, b, c = st.columns(3)
    a.metric("Different parts", len(bom))
    b.metric("Pieces per board", int(bom.qty_per_board.sum()))
    c.metric("Parts cost per board", price((bom.qty_per_board * bom.unit_cost).sum()))
    st.dataframe(pd.DataFrame({"Part": bom.part_number, "What it is": bom.description,
                               "Per board": bom.qty_per_board, "Position on the board": bom.refdes.fillna(""),
                               "In stock": bom.on_hand}), hide_index=True, width="stretch", height=460)


def add_board():
    parts = parts_df()
    if parts.empty:
        st.info("Add your parts first, on the *Parts* page. A board is a list of parts.")
        return
    names = boards()
    labels = {p.part_number: f"{p.part_number}  ·  {p.description}" for p in parts.itertuples()}
    back = {v: k for k, v in labels.items()}
    copy = st.selectbox("Start from", [None, *names], format_func=lambda i: "An empty list" if i is None
                        else f"A copy of {names[i]}", help="For a new version of a board, copy the old one and "
                        "change what's different.")
    a, b = st.columns([2, 1])
    name = a.text_input("Board name *", placeholder="LED-DRV-500", key="new_board_name")
    rev = b.text_input("Version", value="A", key="new_board_rev")
    what = st.text_input("What is it?", placeholder="LED driver for the garden lamp", key="new_board_what")
    lines = get(f"/boards/{copy}")["bom_lines"] if copy else []
    start = pd.DataFrame({"part": pd.Series([labels[x["part_number"]] for x in lines], dtype="str"),
                          "qty": pd.Series([x["qty_per_board"] for x in lines], dtype="Int64"),
                          "ref": pd.Series([x["refdes"] or "" for x in lines], dtype="str")})
    st.markdown("**Parts on one board** (double-click the empty row to add a part)")
    edited = st.data_editor(
        start, num_rows="dynamic", hide_index=True, width="stretch", key=f"new_board_{copy}",
        column_config={"part": st.column_config.SelectboxColumn("Part", options=list(back), width="large"),
                       "qty": st.column_config.NumberColumn("Per board", min_value=1, step=1),
                       "ref": st.column_config.TextColumn("Position on the board (optional)")})
    if st.button("Save this board", type="primary"):
        rows = edited[edited.part.notna() | edited.qty.notna()]
        name, rev = name.strip().upper(), rev.strip().upper() or "A"
        if not name:
            st.warning("Give the board a name.")
        elif rows.empty:
            st.warning("Add at least one part.")
        elif rows.part.isna().any() or rows.qty.isna().any():
            st.warning("Every row needs both a part and how many.")
        elif rows.part.duplicated().any():
            twice = back[rows.part[rows.part.duplicated()].iloc[0]]
            st.warning(f"{twice} is in the list twice. Put the total on one row.")
        else:
            try:
                call("POST", "/boards", json={
                    "name": name, "revision": rev, "description": what.strip() or None,
                    "lines": [{"part_number": back[r.part], "qty_per_board": int(r.qty),
                               "refdes": r.ref if isinstance(r.ref, str) and r.ref.strip() else None}
                              for r in rows.itertuples()]})
            except APIError as e:
                show_error(e)
            else:
                done(f"Saved {name} rev {rev} with {plural(len(rows), 'part')}.")


# --- Ask a question ---------------------------------------------------------------------------
def example_questions() -> list[str]:
    names = [n.split(" rev ")[0] for n in boards().values()]
    if not names:
        return []
    out = [f"Can we build 50 {names[0]} next week?", "What should I order this week, and what will it cost?",
           "Which parts are out of stock?"]
    if len(names) > 1:
        out.append(f"If we build 30 {names[0]} and 40 {names[1]}, what's missing?")
    return out


def show_turn(turn: dict):
    st.markdown(turn["reply"] or "_(no answer)_")
    if turn.get("error"):
        st.warning(turn["error"])
    if turn.get("session_cost_usd") is not None:
        st.caption(f"This chat has cost about ${turn['session_cost_usd']:.2f} so far.")
    if not st.session_state.get("advanced"):
        return
    calls = turn.get("tool_calls") or []
    if calls:
        with st.expander(f"How it answered: {plural(len(calls), 'tool call')}"):
            for c in calls:
                args = ", ".join(f"{k}={v!r}" for k, v in c["input"].items())
                status = "error" if c["is_error"] else ("ran" if c["ran"] else f"not run ({c['permission']})")
                st.markdown(f"`{c['name']}({args})` · {status}")
    if turn.get("trace_url"):
        st.caption(f"[Trace in the Console]({turn['trace_url']})")


def ask_page():
    st.title("Ask a question")
    st.markdown("Ask about stock, builds or orders in your own words. It looks up the answer in your data. "
                "It can't change anything.")
    chat = st.session_state.setdefault("chat", {"session_id": None, "messages": []})
    if chat["messages"] and st.button("Start over", icon=":material/refresh:"):
        st.session_state["chat"] = {"session_id": None, "messages": []}
        st.rerun()

    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                show_turn(m["turn"])
            else:
                st.markdown(m["text"])

    question = st.chat_input("Type your question here")
    if not chat["messages"]:
        examples = st.empty()
        with examples.container():
            st.caption("Or try one of these:")
            for i, q in enumerate(example_questions()):
                if st.button(q, key=f"ex{i}"):
                    question = q
        if question:
            examples.empty()
    if not question:
        return
    chat["messages"].append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Looking it up. This takes about 10 seconds..."):
                turn = call("POST", "/agent/chat", json={"message": question, "session_id": chat["session_id"]})
        except APIError as e:
            chat["messages"].pop()
            if e.status == 503:
                st.info("Questions aren't switched on for this computer yet. Everything else works without them.")
                with st.expander("For the person who set this up"):
                    st.markdown(str(e.detail))
            else:
                show_error(e)
            return
        chat["session_id"] = turn["session_id"]
        chat["messages"].append({"role": "assistant", "turn": turn})
        show_turn(turn)
