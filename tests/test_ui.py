"""Drive the everyday pages like a person would, against the temporary database."""
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

UI = Path(__file__).resolve().parent.parent / "ui"
sys.path.insert(0, str(UI))

import common  # noqa: E402
import friendly  # noqa: E402


@pytest.fixture()
def shop(seeded, monkeypatch):
    client, board_id = seeded

    def request(method, url, timeout=None, **kw):
        return client.request(method, url.removeprefix(common.API_URL), **kw)

    monkeypatch.setattr(common.httpx, "request", request)
    common.refresh()
    yield client, board_id
    common.refresh()


def open_page(name):
    at = AppTest.from_string(f"import friendly\nfriendly.{name}()", default_timeout=30).run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def number(at, label):
    return next(n for n in at.number_input if n.label == label)


def text(at, label):
    return next(t for t in at.text_input if t.label == label)


def on_hand(client, pn="RES-0603-10K"):
    return client.get(f"/parts/{pn}").json()["on_hand"]


@pytest.mark.parametrize("page", ["home", "parts_page", "receive_page", "check_page", "builds_page", "order_page",
                                  "boards_page", "ask_page"])
def test_every_page_opens_with_and_without_data(client, monkeypatch, page):
    monkeypatch.setattr(common.httpx, "request",
                        lambda m, url, timeout=None, **kw: client.request(m, url.removeprefix(common.API_URL), **kw))
    common.refresh()
    open_page(page)                      # a brand-new, empty shop
    client.post("/parts", json={"part_number": "R1", "description": "r", "category": "resistor"})
    client.post("/boards", json={"name": "B", "lines": [{"part_number": "R1", "qty_per_board": 1}]})
    client.post("/boards", json={"name": "NO-PARTS", "lines": []})
    common.refresh()
    open_page(page)


def pick_part(at, pn="RES-0603-10K"):
    at.selectbox(key="part_pick").set_value(pn).run()
    assert not at.exception
    return at


def test_stock_arrives_and_is_used(shop):
    client, _ = shop
    at = pick_part(open_page("parts_page"))
    number(at, "How many arrived?").set_value(25)
    button(at, "Add to stock").click().run()
    assert on_hand(client) == 125 and "now 125" in at.success[0].value

    number(at, "How many were used or lost?").set_value(5)
    button(at, "Take out of stock").click().run()
    assert on_hand(client) == 120
    number(at, "How many were used or lost?").set_value(999)
    button(at, "Take out of stock").click().run()
    assert on_hand(client) == 120 and "only 120" in at.error[0].value


def test_counting_sets_stock_to_what_was_counted(shop):
    client, _ = shop
    at = pick_part(open_page("parts_page"))
    client.post("/parts/RES-0603-10K/movements", json={"reason": "receive", "quantity": 50})  # after the page loaded
    number(at, "How many are really on the shelf?").set_value(70)
    button(at, "Correct the count").click().run()
    assert on_hand(client) == 70
    last = client.get("/parts/RES-0603-10K/movements").json()[0]
    assert (last["quantity"], last["reason"], last["reference"]) == (-80, "adjust", "recount")
    button(at, "Correct the count").click().run()   # empty box: nothing happens
    assert on_hand(client) == 70 and at.warning


def test_add_part(shop):
    client, _ = shop
    at = open_page("parts_page")
    button(at, "Add this part").click().run()
    assert at.warning
    text(at, "Part number *").set_value("led-red ")
    text(at, "What is it? *").set_value("Red LED")
    at.selectbox[1].set_value("led")
    number(at, "How many do you have now?").set_value(12)
    button(at, "Add this part").click().run()
    assert not at.exception
    assert client.get("/parts/LED-RED").json()["on_hand"] == 12


def test_part_number_that_would_break_links_is_refused(shop):
    client, _ = shop
    at = open_page("parts_page")
    text(at, "Part number *").set_value("A/B")
    text(at, "What is it? *").set_value("x")
    at.selectbox[1].set_value("led")
    button(at, "Add this part").click().run()
    assert at.warning and len(client.get("/parts").json()) == 3


def test_delivery_is_added_once(shop):
    client, _ = shop
    at = open_page("receive_page")
    at.text_area[0].set_value("20x RES-0603-10K\nRES-0603-10K").run()   # the 2nd line has no quantity
    button(at, "Find these parts").click().run()
    assert not at.exception
    button(at, "Add 1 ticked line to stock").click().run()
    assert on_hand(client) == 120
    assert "Added 20 pieces (1 line)" in at.success[0].value and "1 line was not added" in at.success[0].value
    assert not [b for b in at.button if "ticked" in b.label]            # the list is gone: no second click
    assert at.text_area[0].value == ""


def test_check_then_plan(shop):
    client, board_id = shop
    at = open_page("check_page")
    at.number_input(key="check_qty").set_value(3).run()
    assert "Yes." in at.success[0].value
    at.number_input(key="check_qty").set_value(7).run()
    assert "can build 3 of the 7" in at.error[0].value and "2 parts are missing" in at.error[0].value
    client.post("/builds/orders", json={"board_id": board_id, "quantity": 2})
    at.number_input(key="check_qty").set_value(3).run()                 # 2 of the 3 chips are promised
    assert "can build 1 of the 3" in at.error[0].value


def test_finish_a_build_asks_first(shop):
    client, board_id = shop
    order = client.post("/builds/orders", json={"board_id": board_id, "quantity": 2}).json()
    at = open_page("builds_page")
    at.button(key=f"finish_{order['id']}").click().run()
    assert on_hand(client) == 100                                       # only the question so far
    button(at, "Yes, it's built").click().run()
    assert on_hand(client) == 80 and "is finished" in at.success[0].value


def test_new_version_of_a_board_from_a_copy(shop):
    client, board_id = shop
    at = open_page("boards_page")
    at.selectbox[1].set_value(board_id).run()
    text(at, "Board name *").set_value("mcu-ctrl-200")
    button(at, "Save this board").click().run()
    assert "already exists" in at.error[0].value                        # version A is taken
    text(at, "Version").set_value("b")
    button(at, "Save this board").click().run()
    assert not at.exception and "Saved MCU-CTRL-200 rev B with 3 parts" in at.success[0].value
    new = next(b for b in client.get("/boards").json() if b["revision"] == "B")
    lines = lambda i: [(x["part_number"], x["qty_per_board"]) for x in client.get(f"/boards/{i}").json()["bom_lines"]]
    assert lines(new["id"]) == lines(board_id)


def test_questions_switched_off_is_explained(shop, monkeypatch):
    from agent import runner

    def off(*a, **k):
        raise runner.AgentUnavailable("setup steps")
    monkeypatch.setattr(runner, "run_turn", off)
    at = open_page("ask_page")
    at.chat_input[0].set_value("Anything short?").run()
    assert not at.exception and "aren't switched on" in at.info[0].value


def test_order_page_explains_missing_history_then_lists_parts(shop):
    from tests.test_api import _add_history
    client, board_id = shop
    assert "enough build history" in open_page("order_page").info[0].value
    _add_history(board_id)
    common.refresh()
    at = open_page("order_page")
    assert at.metric[0].value == "3"
    assert at.dataframe[0].value["When"].tolist()[0] == "Urgent"


def test_words():
    assert friendly.split_qty("100x RC0603") == 100 and friendly.split_qty("RC0603") == 0
    assert common.price(0.0031) == "$0.0031" and common.price(2.5) == "$2.50" and common.price(0) == "$0.00"
    assert friendly.reference_text("order:12") == "Build #12"
    assert str(date.today().year + 1) in friendly.day(date.today() + timedelta(days=366))
