from fastapi.testclient import TestClient

import app.main as m

client = TestClient(m.app)

GOOD = {"students_on_campus": 3000, "menu_price_rs": 70, "temp_c": 28.0,
        "exam_days_left": 20, "special_dishes": 3,
        "queue_minutes_yesterday": 20.0, "day_type": "weekday", "block": "A-Block"}


class DummyModel:
    def predict(self, X):
        return [412.0]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(monkeypatch):
    monkeypatch.setattr(m, "get_model", lambda: DummyModel())
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200 and r.json()["prediction"] == 412.0


def test_temp_too_high_rejected():
    assert client.post("/predict", json={**GOOD, "temp_c": 80}).status_code == 422


def test_queue_below_one_rejected():
    assert client.post("/predict", json={**GOOD, "queue_minutes_yesterday": 0.5}).status_code == 422