import os
import tempfile
from pathlib import Path

import pytest

# Point the app at a throwaway DB before app.db is imported.
_TMP = Path(tempfile.mkdtemp()) / "test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP.as_posix()}"

from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base, engine  # noqa: E402
from app.main import app  # noqa: E402

PARTS = [
    {"part_number": "RES-0603-10K", "description": "Resistor 10K 0603", "category": "resistor",
     "on_hand": 100, "lead_time_days": 7},
    {"part_number": "CAP-0603-100N-50V", "description": "Cap 100nF 0603", "category": "capacitor",
     "on_hand": 50, "lead_time_days": 7},
    {"part_number": "IC-STM32F103C8T6", "description": "MCU", "category": "ic_mcu",
     "on_hand": 3, "lead_time_days": 45},
]


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def seeded(client):
    for p in PARTS:
        assert client.post("/parts", json=p).status_code == 201
    r = client.post("/boards", json={
        "name": "MCU-CTRL-200", "revision": "A",
        "lines": [{"part_number": "RES-0603-10K", "qty_per_board": 10},
                  {"part_number": "CAP-0603-100N-50V", "qty_per_board": 8},
                  {"part_number": "IC-STM32F103C8T6", "qty_per_board": 1}],
    })
    assert r.status_code == 201, r.text
    return client, r.json()["id"]
