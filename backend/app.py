"""EarlyLens API (FastAPI). Serves the trained models, results and the dashboard.

    uvicorn app:app --app-dir backend --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import MODEL_DIR, OUT_DIR, ROOT, TIER_LABELS, TIER_RAW_INPUTS
from model import ALPHAS  # noqa: F401  (import registers classes for unpickling)
from schema import FIELDS, validate

app = FastAPI(title="EarlyLens API", version="1.0.0",
              description="Stage-aware, uncertainty-calibrated, fairness-audited early-warning for student academic risk.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DB_PATH = os.environ.get("DB_PATH", str(OUT_DIR / "predictions.db"))
_db_lock = threading.Lock()


def _db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, stage TEXT, "
                "probability REAL, decision TEXT, subject TEXT, payload TEXT)")
    return con


def _log(stage, p, decision, subject, payload):
    try:
        with _db_lock:
            con = _db()
            con.execute("INSERT INTO predictions(ts,stage,probability,decision,subject,payload) VALUES (?,?,?,?,?,?)",
                        (time.time(), stage, p, decision, subject, json.dumps(payload)))
            con.commit(); con.close()
    except Exception:       # logging must never break prediction
        pass


@lru_cache(maxsize=4)
def get_model(stage: str):
    path = MODEL_DIR / f"earlylens_{stage}.joblib"
    if not path.exists():
        raise HTTPException(503, f"Model for stage {stage} not found. Run: python backend/train.py")
    return joblib.load(path)


@lru_cache(maxsize=1)
def get_results():
    p = OUT_DIR / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


class PredictIn(BaseModel):
    stage: str = Field("T1", pattern="^T[012]$")
    features: dict = Field(default_factory=dict)
    alpha: float = Field(0.10, ge=0.01, le=0.5)
    explain: bool = True
    counterfactuals: bool = True
    target_risk: float | None = Field(None, ge=0.01, le=0.99)


def _risk_row(stage, features):
    row, errs = validate(stage, features)
    if errs:
        raise HTTPException(422, {"errors": errs})
    return row


@app.get("/api/health")
def health():
    ok = {s: (MODEL_DIR / f"earlylens_{s}.joblib").exists() for s in TIER_LABELS}
    return {"status": "ok" if all(ok.values()) else "degraded", "models": ok}


@app.get("/api/schema")
def schema():
    return {"fields": FIELDS, "tiers": TIER_LABELS, "tier_inputs": TIER_RAW_INPUTS,
            "alphas": list(ALPHAS)}


@app.get("/api/examples")
def examples():
    p = OUT_DIR / "examples.json"
    return json.loads(p.read_text()) if p.exists() else []


@app.get("/api/results")
def results():
    return get_results()


@app.post("/api/predict")
def predict(req: PredictIn):
    m = get_model(req.stage)
    row = _risk_row(req.stage, req.features)
    df = pd.DataFrame([row])
    p_raw, p_cal = m.predict_proba_df(df)
    p = float(p_cal[0])
    out = {
        "stage": req.stage, "stage_label": TIER_LABELS[req.stage],
        "risk_probability": round(p, 4), "raw_stack_probability": round(float(p_raw[0]), 4),
        "decision_threshold": round(m.threshold, 3), "flagged_at_threshold": bool(p >= m.threshold),
        "uncertainty": m.decide(p, req.alpha),
        "calibration_set_size": m.n_cal,
        "disclaimer": "Decision support only. Model-based association, not causation; a human must review every flag.",
    }
    if req.explain:
        out["explanation"] = m.explain(df)
    if req.counterfactuals:
        out["counterfactuals"] = m.counterfactuals(row, target=req.target_risk)
    _log(req.stage, p, out["uncertainty"]["decision"], row.get("subject"), row)
    return out


@app.get("/api/history")
def history(limit: int = 15):
    with _db_lock:
        con = _db()
        rows = con.execute("SELECT id, ts, stage, probability, decision, subject FROM predictions ORDER BY id DESC LIMIT ?",
                           (min(max(limit, 1), 100),)).fetchall()
        con.close()
    return [{"id": r[0], "ts": r[1], "stage": r[2], "probability": r[3], "decision": r[4], "subject": r[5]} for r in rows]


@app.exception_handler(Exception)
async def unhandled(_, exc):
    return JSONResponse({"detail": f"Internal error: {type(exc).__name__}"}, status_code=500)


FRONTEND = ROOT / "frontend"
if (OUT_DIR / "figures").exists():
    app.mount("/figures", StaticFiles(directory=OUT_DIR / "figures"), name="figures")
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
