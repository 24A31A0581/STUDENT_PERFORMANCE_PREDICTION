# EarlyLens — early-warning for student academic risk

Stage-aware, uncertainty-calibrated, fairness-audited prediction of whether a student will fail (final grade < 10/20),
with exact TreeSHAP explanations and constrained what-if advice. FastAPI backend + dependency-free dashboard.

Data: UCI Student Performance (Cortez & Silva 2008, CC BY 4.0): 395 math + 649 Portuguese records (bundled in `data/`).

## Run it
```bash
pip install -r requirements-train.txt
python backend/train.py          # ~7 min on 2 cores: benchmark, Optuna, proposed model, fairness, final models
python backend/plots.py          # figures -> outputs/figures
pytest -q tests
uvicorn app:app --app-dir backend --port 8000     # http://localhost:8000  (API docs: /docs)
```
Trained models and results are already included, so you can skip straight to `uvicorn` (serving needs only `requirements.txt`).

## Deploy
Push this folder to GitHub, then on Render: New → Blueprint → select repo (uses `render.yaml` + `Dockerfile`).
Works on any Docker host (Railway, Fly.io, Hugging Face Spaces: set `PORT`). Predictions are logged to SQLite at `DB_PATH`
(ephemeral on free tiers).

## What was measured (15-fold StratifiedGroupKFold: 5 folds x 3 repeats; groups = same student across both subjects)
| Stage | Best single model (PR-AUC) | Proposed stack (PR-AUC) |
|---|---|---|
| T0 enrolment | SVM 0.518 | 0.505 |
| T1 after period 1 | CatBoost 0.795 (Optuna-tuned XGBoost 0.815, nested CV) | 0.792 |
| T2 after period 2 | CatBoost 0.922 | 0.914 |

- Honest result: the proposed stack is **not significantly better** than the best single models on discrimination
  (Nadeau-Bengio p = 0.81 vs best baseline at T1). Tuned XGBoost is +0.020 over best baseline (p = 0.053, borderline).
- What it adds: calibrated probabilities (ECE 0.052 vs 0.104 XGBoost / 0.108 LightGBM defaults), conformal sets with measured
  coverage (target 90% -> 90.0%, at-risk class 91.6%), earlier-stage prediction, explanations, advice, audit.
- Lead time matters most: T0 -> T1 adds +0.287 PR-AUC (p < 0.001); T1 -> T2 adds +0.123.
- Fairness (T1): no significant sex or address TPR gap; **age**: students >=18 are caught more often than <=16
  (TPR 0.88 vs 0.71; gap 0.168, 95% CI 0.08-0.29); removing sensitive features or reweighing did not fix it.
- Design note: the first version held out 20% of students for calibration (PR-AUC 0.784); the deployed cross-fit version (0.792)
  was adopted after seeing that result on the same folds, so treat its small gain as mildly optimistic. Both are reported.

## Limitations
Small data from two schools; absences may include later weeks; counterfactuals are associations, not causal effects; conformal
coverage from cross-fitting is empirical, not a formal guarantee; decision support only.

## Layout
`backend/` core.py (data, tiers, conformal), model.py (stack + calibration + SHAP + counterfactuals), train.py, app.py, plots.py ·
`frontend/` dashboard · `models/` trained · `outputs/` results.json, figures · `tests/`
