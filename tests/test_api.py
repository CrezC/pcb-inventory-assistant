"""API tests against a temporary SQLite database."""


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_create_and_search_parts(seeded):
    client, _ = seeded
    assert client.post("/parts", json={"part_number": "RES-0603-10K", "description": "dup",
                                       "category": "resistor"}).status_code == 409
    hits = client.get("/parts", params={"q": "stm32"}).json()
    assert [p["part_number"] for p in hits] == ["IC-STM32F103C8T6"]
    low = client.get("/parts", params={"low_stock_below": 10}).json()
    assert [p["part_number"] for p in low] == ["IC-STM32F103C8T6"]


def test_movements_update_on_hand_and_cannot_go_negative(seeded):
    client, _ = seeded
    pn = "IC-STM32F103C8T6"
    r = client.post(f"/parts/{pn}/movements", json={"reason": "receive", "quantity": 7})
    assert r.status_code == 201 and r.json()["quantity"] == 7
    assert client.get(f"/parts/{pn}").json()["on_hand"] == 10
    r = client.post(f"/parts/{pn}/movements", json={"reason": "consume", "quantity": 11})
    assert r.status_code == 409
    r = client.post(f"/parts/{pn}/movements", json={"reason": "receive", "quantity": -1})
    assert r.status_code == 422
    history = client.get(f"/parts/{pn}/movements").json()
    assert sum(m["quantity"] for m in history) == 10  # opening balance + receipt


def test_board_rejects_unknown_parts(client):
    r = client.post("/boards", json={"name": "X", "lines": [{"part_number": "NOPE", "qty_per_board": 1}]})
    assert r.status_code == 422


def test_build_check(seeded):
    client, board_id = seeded
    ok = client.post("/builds/check", json={"board_id": board_id, "quantity": 3}).json()
    assert ok["can_build"] and ok["max_buildable"] == 3

    short = client.post("/builds/check", json={"board_id": board_id, "quantity": 7}).json()
    assert not short["can_build"]
    by_pn = {line["part_number"]: line for line in short["lines"]}
    assert by_pn["IC-STM32F103C8T6"]["shortage"] == 4     # 7 - 3
    assert by_pn["CAP-0603-100N-50V"]["shortage"] == 6    # 56 - 50
    assert by_pn["RES-0603-10K"]["shortage"] == 0         # 70 <= 100
    assert short["longest_lead_time_days"] == 45

    assert client.post("/builds/check", json={"board_id": 999, "quantity": 1}).status_code == 404


def test_open_orders_reserve_stock(seeded):
    client, board_id = seeded
    client.post("/builds/orders", json={"board_id": board_id, "quantity": 2})
    r = client.post("/builds/check", json={"board_id": board_id, "quantity": 2,
                                           "include_open_orders": True}).json()
    mcu = next(line for line in r["lines"] if line["part_number"] == "IC-STM32F103C8T6")
    assert mcu["reserved"] == 2 and mcu["available"] == 1 and mcu["shortage"] == 1


def test_plan_check_sums_builds(seeded):
    client, board_id = seeded
    r = client.post("/builds/check-plan", json={"builds": [
        {"board_id": board_id, "quantity": 2}, {"board_id": board_id, "quantity": 2}]}).json()
    assert not r["can_build"] and r["max_buildable"] is None


def test_complete_order_consumes_stock(seeded):
    client, board_id = seeded
    order = client.post("/builds/orders", json={"board_id": board_id, "quantity": 2}).json()
    r = client.post(f"/builds/orders/{order['id']}/complete")
    assert r.status_code == 200 and r.json()["status"] == "completed"
    assert client.get("/parts/RES-0603-10K").json()["on_hand"] == 80
    assert client.get("/parts/IC-STM32F103C8T6").json()["on_hand"] == 1
    assert client.post(f"/builds/orders/{order['id']}/complete").status_code == 409


def test_complete_order_refused_when_short(seeded):
    client, board_id = seeded
    order = client.post("/builds/orders", json={"board_id": board_id, "quantity": 5}).json()
    r = client.post(f"/builds/orders/{order['id']}/complete")
    assert r.status_code == 409
    assert r.json()["detail"]["shortages"] == {"IC-STM32F103C8T6": 2}
    assert client.get("/parts/RES-0603-10K").json()["on_hand"] == 100  # nothing consumed


def test_replace_bom(seeded):
    client, board_id = seeded
    r = client.put(f"/boards/{board_id}/lines", json=[{"part_number": "RES-0603-10K", "qty_per_board": 2}])
    assert r.status_code == 200
    assert r.json()["bom_lines"] == [{"part_number": "RES-0603-10K", "qty_per_board": 2, "refdes": None}]


# --- Forecast / reorder ------------------------------------------------------
def _add_history(board_id, weeks=60, per_day=4):
    from datetime import date, timedelta

    from app.db import SessionLocal
    from app.models import BuildHistory

    start = date(2025, 1, 6)  # a Monday
    with SessionLocal() as db:
        db.add_all(BuildHistory(board_id=board_id, date=start + timedelta(days=i), quantity=per_day)
                   for i in range(weeks * 7))
        db.commit()


def test_reorder_needs_history(seeded):
    client, _ = seeded
    assert client.get("/forecast/reorder", params={"model": "baseline"}).status_code == 404


def test_reorder_and_board_forecast(seeded):
    client, board_id = seeded
    _add_history(board_id)  # 28 boards/week, flat
    fc = client.get(f"/forecast/boards/{board_id}", params={"model": "baseline", "weeks": 3}).json()
    assert [w["quantity"] for w in fc["forecast"]] == [28.0, 28.0, 28.0]
    assert len(fc["history"]) == 12

    params = {"model": "baseline", "only_reorder": False, "abc": False}
    lines = client.get("/forecast/reorder", params=params).json()
    by_pn = {line["part_number"]: line for line in lines}
    mcu = by_pn["IC-STM32F103C8T6"]  # 28/week, 3 on hand, 45-day lead time
    assert mcu["next_week_demand"] == 28.0
    assert mcu["safety_stock"] == 0 and mcu["sigma_source"] == "model"  # flat history: the model is never wrong
    assert mcu["reorder_now"] and mcu["suggested_qty"] == round(28 / 7 * (45 + 7 + 28)) - 3

    # Default: ABC on. Test parts have no unit cost, so all are C: z=3 and a 91-day lot.
    mcu = next(x for x in client.get("/forecast/reorder", params={"model": "baseline"}).json()
               if x["part_number"] == "IC-STM32F103C8T6")
    assert mcu["abc_class"] == "C" and mcu["z"] == 3.0
    assert mcu["suggested_qty"] == round(28 / 7 * (45 + 7 + 91)) - 3
    assert all(line["reorder_now"] for line in
               client.get("/forecast/reorder", params={"model": "baseline"}).json())


def test_forecast_rejects_unknown_model(seeded):
    client, board_id = seeded
    assert client.get("/forecast/reorder", params={"model": "magic"}).status_code == 422
    assert client.get("/forecast/boards/999", params={"model": "baseline"}).status_code == 404
