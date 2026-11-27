"""EarlyLens core: data loading, stage-aware feature tiers, model factories,
metrics, calibration, Mondrian conformal prediction.

Everything here is shared by training (train.py) and serving (app.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

PASS_MARK = 10          # Portuguese grading: final grade G3 < 10 (of 20) = fail
SEED = 42

# Columns that identify a student across the two subject files (Cortez & Silva)
ID_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
           "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]

# ---------------------------------------------------------------- feature tiers
# T0: known at enrolment (background, habits, past failures)  -> longest lead time
# T1: + first-period grade G1 and absences recorded so far
# T2: + second-period grade G2                                 -> shortest lead time
BASE_FEATURES = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc",
    "health", "subject",
]
ENGINEERED_T0 = ["parent_edu", "alc_total", "social_load"]
TIER_FEATURES = {
    "T0": BASE_FEATURES + ENGINEERED_T0,
    "T1": BASE_FEATURES + ENGINEERED_T0 + ["absences", "G1", "log_absences"],
    "T2": BASE_FEATURES + ENGINEERED_T0 + ["absences", "G1", "log_absences",
                                           "G2", "grade_trend"],
}
# Raw (user-supplied) inputs per tier, before engineering
TIER_RAW_INPUTS = {
    "T0": BASE_FEATURES,
    "T1": BASE_FEATURES + ["absences", "G1"],
    "T2": BASE_FEATURES + ["absences", "G1", "G2"],
}
TIER_LABELS = {
    "T0": "T0 · Enrolment (no grades yet)",
    "T1": "T1 · After period 1 (G1 + absences)",
    "T2": "T2 · After period 2 (G1, G2)",
}
SENSITIVE = ["sex", "address", "age_band"]

# What a teacher/student can realistically change -> used by counterfactual engine
ACTIONABLE = {
    "studytime": {"type": "ordinal", "values": [1, 2, 3, 4], "direction": "up",
                  "label": "Weekly study time (1:<2h, 2:2-5h, 3:5-10h, 4:>10h)"},
    "absences": {"type": "count", "values": [0, 2, 4, 6, 8, 10, 15, 20],
                 "direction": "down", "label": "Absences"},
    "paid": {"type": "binary", "values": ["no", "yes"], "direction": "up",
             "label": "Extra paid classes"},
    "schoolsup": {"type": "binary", "values": ["no", "yes"], "direction": "up",
                  "label": "Extra school support"},
    "famsup": {"type": "binary", "values": ["no", "yes"], "direction": "up",
               "label": "Family educational support"},
    "goout": {"type": "ordinal", "values": [1, 2, 3, 4, 5], "direction": "down",
              "label": "Going out with friends (1-5)"},
    "Dalc": {"type": "ordinal", "values": [1, 2, 3, 4, 5], "direction": "down",
             "label": "Workday alcohol (1-5)"},
    "Walc": {"type": "ordinal", "values": [1, 2, 3, 4, 5], "direction": "down",
             "label": "Weekend alcohol (1-5)"},
}


def _read(path: Path, subject: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", quotechar='"')
    for c in ("G1", "G2", "G3"):
        df[c] = pd.to_numeric(df[c])
    df["subject"] = subject
    return df


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row-wise features (no fitted state -> no leakage)."""
    d = df.copy()
    d["parent_edu"] = (d["Medu"] + d["Fedu"]) / 2.0
    d["alc_total"] = d["Dalc"] + d["Walc"]
    d["social_load"] = d["goout"] + d["freetime"]
    if "absences" in d:
        d["log_absences"] = np.log1p(d["absences"])
    if "G1" in d and "G2" in d:
        d["grade_trend"] = d["G2"] - d["G1"]
    return d


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 16, 17, 99], labels=["<=16", "17", ">=18"]).astype(str)


def load_data() -> pd.DataFrame:
    """Math + Portuguese merged; adds target, group id and engineered features."""
    df = pd.concat([_read(DATA_DIR / "student-mat.csv", "math"),
                    _read(DATA_DIR / "student-por.csv", "portuguese")],
                   ignore_index=True)
    # Same student can appear in both files -> shared group id so that a student
    # is NEVER in train and test at once (prevents identity leakage).
    key = df[ID_KEYS].astype(str).agg("|".join, axis=1)
    df["group"] = pd.factorize(key)[0]
    df["y"] = (df["G3"] < PASS_MARK).astype(int)     # 1 = at risk (fails)
    df["age_band"] = age_band(df["age"])
    return add_engineered(df)


# --------------------------------------------------------------- preprocessing
def make_preprocessor(columns: list[str], df_ref: pd.DataFrame) -> ColumnTransformer:
    cat = [c for c in columns if not pd.api.types.is_numeric_dtype(df_ref[c])]
    num = [c for c in columns if c not in cat]
    return ColumnTransformer(
        [("num", StandardScaler(), num),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
        verbose_feature_names_out=False)


def model_factory(name: str, seed: int = SEED, **kw):
    """Default ('baseline') hyper-parameters; kw overrides for tuned versions."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    f = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=3000, **kw),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=seed, **kw),
        "Random Forest": lambda: RandomForestClassifier(**{"n_estimators": 300, "random_state": seed, "n_jobs": 1, **kw}),
        "SVM (RBF)": lambda: SVC(probability=True, random_state=seed, **kw),
        "KNN": lambda: KNeighborsClassifier(**kw),
        "Naive Bayes": lambda: GaussianNB(**kw),
        "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=seed, **kw),
        "XGBoost": lambda: XGBClassifier(**{"n_estimators": 200, "eval_metric": "logloss", "random_state": seed,
                                         "n_jobs": 1, "verbosity": 0, **kw}),
        "LightGBM": lambda: LGBMClassifier(**{"n_estimators": 200, "random_state": seed, "n_jobs": 1,
                                           "verbose": -1, **kw}),
        "CatBoost": lambda: CatBoostClassifier(iterations=200, random_seed=seed, verbose=0,
                                               thread_count=1, allow_writing_files=False, **kw),
        "ANN (MLP)": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1500,
                                           random_state=seed, **kw),
    }
    return f[name]()


MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "KNN",
               "Naive Bayes", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost", "ANN (MLP)"]


def make_pipeline(name: str, columns: list[str], df_ref: pd.DataFrame, **kw) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(columns, df_ref)),
                     ("clf", model_factory(name, **kw))])


# ---------------------------------------------------------------------- metrics
def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_bins(y, p, bins: int = 10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.sum():
            out.append({"conf": float(p[m].mean()), "acc": float(y[m].mean()), "n": int(m.sum())})
    return out


def score_all(y, p, thr: float = 0.5) -> dict:
    y = np.asarray(y)
    pred = (p >= thr).astype(int)
    return {
        "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "tp": int(((pred == 1) & (y == 1)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()), "tn": int(((pred == 0) & (y == 0)).sum()),
    }


def best_f1_threshold(y, p) -> float:
    ts = np.linspace(0.05, 0.95, 91)
    f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f))])


# ------------------------------------------------------------------ calibration
class PlattCalibrator:
    """Sigmoid calibration on the logit of an uncalibrated probability."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.lr.fit(self._logit(p), y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(self._logit(p))[:, 1]


# ------------------------------------------------------------ conformal (Mondrian)
class MondrianConformal:
    """Class-conditional split conformal prediction for binary labels.

    Non-conformity score of (x, y):  s = 1 - p(y | x).
    For each class k and level alpha, q_k = the ceil((n_k+1)(1-alpha))/n_k empirical
    quantile of calibration scores of class-k examples. Label k is in the prediction
    set of x iff 1 - p(k | x) <= q_k. Guarantees P(y in C(x) | y = k) >= 1 - alpha
    under exchangeability (per class).
    """

    def fit(self, p_pos, y):
        p_pos, y = np.asarray(p_pos), np.asarray(y)
        self.scores = {1: np.sort(1 - p_pos[y == 1]), 0: np.sort(p_pos[y == 0])}
        return self

    def qhat(self, k: int, alpha: float) -> float:
        s = self.scores[k]
        n = len(s)
        level = int(np.ceil((n + 1) * (1 - alpha)))
        return float("inf") if level > n else float(s[level - 1])

    def sets(self, p_pos, alpha: float):
        p_pos = np.asarray(p_pos)
        q1, q0 = self.qhat(1, alpha), self.qhat(0, alpha)
        in1 = (1 - p_pos) <= q1
        in0 = p_pos <= q0                      # 1 - p(0|x) = p_pos
        return in0, in1

    def to_dict(self):
        return {"scores1": self.scores[1].tolist(), "scores0": self.scores[0].tolist()}

    @classmethod
    def from_dict(cls, d):
        o = cls()
        o.scores = {1: np.array(d["scores1"]), 0: np.array(d["scores0"])}
        return o


def conformal_summary(y, p_pos, cp: MondrianConformal, alpha: float) -> dict:
    y = np.asarray(y)
    in0, in1 = cp.sets(p_pos, alpha)
    covered = np.where(y == 1, in1, in0)
    single = in0 ^ in1
    both = in0 & in1
    empty = ~in0 & ~in1
    unc = both | empty
    pred_single = np.where(in1, 1, 0)
    return {
        "alpha": alpha,
        "coverage": float(covered.mean()),
        "coverage_at_risk": float(covered[y == 1].mean()) if (y == 1).any() else None,
        "coverage_pass": float(covered[y == 0].mean()) if (y == 0).any() else None,
        "singleton_rate": float(single.mean()),
        "uncertain_rate": float(unc.mean()),
        "selective_accuracy": float((pred_single[single] == y[single]).mean()) if single.any() else None,
        "n": int(len(y)),
        "n_cov": int(covered.sum()), "n_single": int(single.sum()),
        "n_single_correct": int((pred_single[single] == y[single]).sum()),
    }


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t
