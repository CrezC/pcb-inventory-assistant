"""Builds completed in the app feed the forecast."""
from datetime import date, timedelta

import pytest

from app.db import SessionLocal
from app.models import BuildHistory, CompletedBuild, Order
from app.services import forecasting

MONDAY = date(2026, 3, 2)


@pytest.fixture()
def today(monkeypatch):
    def set_today(d):
        monkeypatch.setattr(forecasting, "_today", lambda: d)
    return set_today


def imported(board_id, first, days, per_day=4):
    with SessionLocal() as db:
        db.add_all(BuildHistory(board_id=board_id, date=first + timedelta(days=i), quantity=per_day)
                   for i in range(days))
        db.commit()


def built(board_id, day, quantity):
    with SessionLocal() as db:
        order = Order(board_id=board_id, quantity=quantity, status="completed")
        db.add(order)
        db.flush()
        db.add(CompletedBuild(order_id=order.id, board_id=board_id, date=day, quantity=quantity))
        db.commit()


def weekly():
    with SessionLocal() as db:
        w = forecasting.weekly_history(db)
    return {(r.board, r.week.date()): r.y for r in w.itertuples()}


def test_completing_an_order_records_the_build_once(seeded):
    client, board_id = seeded
    order = client.post("/builds/orders", json={"board_id": board_id, "quantity": 2}).json()
    url = f"/builds/orders/{order['id']}/complete"
    assert client.post(url).status_code == 200
    assert client.post(url).status_code == 409
    with SessionLocal() as db:
        rows = db.query(CompletedBuild).all()
        assert [(r.order_id, r.board_id, r.quantity, r.date) for r in rows] == [
            (order["id"], board_id, 2, date.today())]


def test_refused_order_records_nothing(seeded):
    client, board_id = seeded
    order = client.post("/builds/orders", json={"board_id": board_id, "quantity": 5}).json()
    assert client.post(f"/builds/orders/{order['id']}/complete").status_code == 409
    with SessionLocal() as db:
        assert db.query(CompletedBuild).count() == 0


def test_days_without_builds_are_zero_and_the_open_week_waits(seeded, today):
    _, b = seeded
    imported(b, MONDAY - timedelta(weeks=2), 14)                 # 2 full weeks, 28 each
    built(b, MONDAY, 5)
    built(b, MONDAY + timedelta(days=3), 7)
    built(b, MONDAY + timedelta(days=15), 9)
    sunday = MONDAY + timedelta(days=6)

    today(sunday)                                                # week still open
    assert len(weekly()) == 2
    today(MONDAY + timedelta(weeks=3))
    w = weekly()
    assert w[b, sunday] == 12                                    # 5 + 7, five idle days
    assert w[b, sunday + timedelta(weeks=1)] == 0                # nothing built all week
    assert w[b, sunday + timedelta(weeks=2)] == 9


def test_gap_after_the_import_is_unknown_not_zero(seeded, today):
    _, b = seeded
    imported(b, MONDAY - timedelta(weeks=6), 21)                 # stops 3 weeks before the first app build
    built(b, MONDAY + timedelta(days=1), 10)                     # a Tuesday: that week is only partly known
    built(b, MONDAY + timedelta(days=8), 30)
    today(MONDAY + timedelta(weeks=2))
    assert list(weekly().values()) == [28, 28, 28, 30]


def test_forecast_updates_when_the_week_closes(seeded, today):
    client, b = seeded
    imported(b, MONDAY - timedelta(weeks=30), 210)
    params = {"model": "baseline", "weeks": 1}
    url = f"/forecast/boards/{b}"
    today(MONDAY)
    assert client.get(url, params=params).json()["forecast"][0]["quantity"] == 28
    built(b, MONDAY, 68)
    assert client.get(url, params=params).json()["forecast"][0]["quantity"] == 28   # week open
    today(MONDAY + timedelta(weeks=1))
    f = client.get(url, params=params).json()["forecast"][0]
    assert f == {"week": (MONDAY + timedelta(days=13)).isoformat(), "quantity": 38}  # (28*3 + 68) / 4
    today(MONDAY + timedelta(weeks=2))                           # an idle week changes it with no new rows
    assert client.get(url, params=params).json()["forecast"][0]["quantity"] == 31    # (28*2 + 68 + 0) / 4


@pytest.mark.parametrize("model", ["baseline", "xgb", "prophet"])
@pytest.mark.parametrize("weeks", [1, 2, 5])
def test_shop_with_only_app_builds_gets_a_forecast(seeded, today, model, weeks):
    client, b = seeded
    for i in range(weeks):
        built(b, MONDAY + timedelta(weeks=i), 14)
    today(MONDAY + timedelta(weeks=weeks))
    f = client.get(f"/forecast/boards/{b}", params={"model": model, "weeks": 2}).json()
    assert [x["quantity"] for x in f["forecast"]] == [14, 14]
    r = client.get("/forecast/reorder", params={"model": model})
    assert r.status_code == 200 and r.json()


def test_new_board_uses_baseline_beside_an_established_one(seeded, today):
    client, old = seeded
    new = client.post("/boards", json={"name": "NEW", "lines": [
        {"part_number": "RES-0603-10K", "qty_per_board": 1}]}).json()["id"]
    imported(old, MONDAY - timedelta(weeks=60), 420)
    built(new, MONDAY, 21)
    today(MONDAY + timedelta(weeks=1))
    assert weekly()[old, MONDAY + timedelta(days=6)] == 0        # established board: a real idle week
    with SessionLocal() as db:
        fc = forecasting.forecast_boards(db, "xgb", 2)
    assert fc[fc.board == new].yhat.tolist() == [21, 21]
    assert len(fc[fc.board == old]) == 2
