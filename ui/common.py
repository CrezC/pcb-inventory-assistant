"""Shared by all pages: API calls, plain-language names, messages that survive a rerun."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

CATEGORY_NAMES = {
    "resistor": "Resistor", "capacitor": "Capacitor", "inductor": "Inductor", "diode": "Diode", "led": "LED",
    "transistor": "Transistor", "ic_mcu": "Chip: microcontroller", "ic_power": "Chip: power",
    "ic_rf": "Chip: radio", "connector": "Connector", "crystal": "Crystal", "mechanical": "Mechanical",
    "other": "Other",
}


class APIError(Exception):
    def __init__(self, status: int, detail):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def call(method: str, path: str, **kwargs):
    try:
        r = httpx.request(method, API_URL + path, timeout=300, **kwargs)
    except httpx.TransportError:
        st.error("The inventory program isn't running.", icon=":material/power_off:")
        st.markdown("Close the black window if it's open, then double-click **Start PCB Inventory** again. "
                    "Your data is safe.")
        with st.expander("Technical details"):
            st.markdown(f"No answer from the API at {API_URL}. To start it by hand, in the project folder:")
            st.code("python -m uvicorn app.main:app", language="powershell")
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
    if isinstance(e.detail, dict) and "shortages" in e.detail:
        st.error("There aren't enough parts in stock for this build. Nothing was changed.")
        st.dataframe(pd.DataFrame(e.detail["shortages"].items(), columns=["Part", "Short by"]), hide_index=True)
    elif isinstance(e.detail, list):  # a form value the API refused
        st.error("Please check: " + "; ".join(f"{d['loc'][-1]}: {d['msg']}" for d in e.detail))
    else:
        st.error(str(e.detail))


def done(message: str):
    """Reload with fresh data and show `message` at the top of the page."""
    refresh()
    st.session_state["done_message"] = message
    st.rerun()


def show_done():
    message = st.session_state.pop("done_message", None)
    if message:
        st.success(message, icon=":material/check_circle:")


def go(page: str):
    """Open another page by its short name (see streamlit_app.py)."""
    st.switch_page(st.session_state["pages"][page])


def parts_df() -> pd.DataFrame:
    df = pd.DataFrame(get("/parts", (("limit", 1000),)))
    if df.empty:
        return pd.DataFrame(columns=["part_number", "description", "category", "on_hand", "location", "unit_cost",
                                     "lead_time_days", "mpn", "stock_value"])
    df["stock_value"] = df.on_hand * df.unit_cost
    return df


def boards() -> dict[int, str]:
    return {b["id"]: f"{b['name']} rev {b['revision']}" for b in get("/boards")}


def board_picker(label: str = "Board", key: str | None = None) -> int:
    names = boards()
    return st.selectbox(label, list(names), format_func=names.get, key=key)


def category_name(c: str) -> str:
    return CATEGORY_NAMES.get(c, c.replace("_", " ").capitalize())


def money(x: float) -> str:
    return f"${x:,.0f}"


def price(x: float) -> str:
    """Parts can cost a fraction of a cent, so keep the digits that matter."""
    return f"${x:,.2f}" if x >= 0.1 or x == 0 else f"${x:.4f}"


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def local_time(stamp: str) -> datetime:
    """The API stores UTC without a zone; show the clock on the wall."""
    return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
