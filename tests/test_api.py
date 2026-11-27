"""API smoke + behaviour tests.   pytest -q   (needs trained models: python backend/train.py)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
os.environ.setdefault("DB_PATH", "/tmp/earlylens_test.db")
import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_and_schema():
    assert client.get("/api/health").json()["status"] == "ok"
    sch = client.get("/api/schema").json()
    assert {f["name"] for f in sch["fields"]} >= {"G1", "G2", "studytime", "subject"}
    assert set(sch["tiers"]) == {"T0", "T1", "T2"}


@pytest.mark.parametrize("stage", ["T0", "T1", "T2"])
def test_predict_all_stages(stage):
    r = client.post("/api/predict", json={"stage": stage, "features": {}, "alpha": 0.1})
    assert r.status_code == 200, r.text
    j = r.json()
    assert 0 <= j["risk_probability"] <= 1
    assert j["uncertainty"]["decision"] in {"at_risk", "on_track", "uncertain"}
    assert j["explanation"] and "plans" in j["counterfactuals"]


def test_grades_drive_risk():
    low = client.post("/api/predict", json={"stage": "T2", "features": {"G1": 16, "G2": 17}}).json()["risk_probability"]
    high = client.post("/api/predict", json={"stage": "T2", "features": {"G1": 6, "G2": 5, "failures": 2}}).json()["risk_probability"]
    assert high > 0.5 > low


def test_validation_errors():
    r = client.post("/api/predict", json={"stage": "T1", "features": {"G1": 99, "sex": "X"}})
    assert r.status_code == 422
    assert client.post("/api/predict", json={"stage": "T9"}).status_code == 422


def test_counterfactual_never_worsens_risk():
    j = client.post("/api/predict", json={"stage": "T0", "features": {"studytime": 1, "failures": 2, "Walc": 5, "goout": 5, "Dalc": 3}}).json()
    cf = j["counterfactuals"]
    for p in cf["plans"]:
        assert p["new_risk"] <= cf["baseline"] + 1e-9


def test_results_and_history():
    assert "benchmark" in client.get("/api/results").json()
    assert isinstance(client.get("/api/history").json(), list)
    assert client.get("/").status_code == 200
