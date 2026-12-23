"""PCB Inventory: the app people use, in the browser.

Double-click "Start PCB Inventory.bat" (or run `python start.py`) to start it
together with the API. By hand, in two terminals:

    python -m uvicorn app.main:app --reload
    python -m streamlit run ui/streamlit_app.py

Everyday pages are in friendly.py; the technical ones in advanced.py appear
when "Show advanced pages" is on. Set API_URL if the API is somewhere else.
"""
from __future__ import annotations

import streamlit as st

import advanced
import friendly
from common import refresh

st.set_page_config(page_title="PCB Inventory", page_icon=":material/memory:", layout="wide")


def page(fn, title: str, icon: str, path: str, default: bool = False):
    return st.Page(fn, title=title, icon=f":material/{icon}:", url_path=path, default=default)


pages = {
    "home": page(friendly.home, "Home", "home", "home", default=True),
    "ask": page(friendly.ask_page, "Ask a question", "chat", "ask"),
    "receive": page(friendly.receive_page, "A delivery arrived", "local_shipping", "delivery"),
    "parts": page(friendly.parts_page, "Parts", "search", "parts"),
    "order": page(friendly.order_page, "What to order", "shopping_cart", "order"),
    "check": page(friendly.check_page, "Can we build it?", "fact_check", "check"),
    "builds": page(friendly.builds_page, "Builds", "build", "builds"),
    "boards": page(friendly.boards_page, "Boards", "developer_board", "boards"),
}
st.session_state["pages"] = pages
menu = {"": [pages["home"], pages["ask"]],
        "Stock": [pages["receive"], pages["parts"], pages["order"]],
        "Building": [pages["check"], pages["builds"], pages["boards"]]}
if st.session_state.get("advanced"):
    menu["Advanced"] = [page(advanced.forecast_page, "Forecast", "show_chart", "forecast"),
                        page(advanced.reorder_page, "Reorder settings", "tune", "reorder"),
                        page(advanced.results_page, "Model results", "science", "results")]

current = st.navigation(menu)
with st.sidebar:
    if st.button("Refresh", icon=":material/refresh:", width="stretch"):
        refresh()
        st.rerun()
    st.toggle("Show advanced pages", key="advanced", help="Forecast charts, reorder settings and model test results.")
current.run()
