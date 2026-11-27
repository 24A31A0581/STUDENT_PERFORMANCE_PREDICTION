"""The EarlyLens model: stage-aware stacked ensemble + Platt calibration +
Mondrian conformal layer + local explanations + constrained counterfactuals."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from core import (ACTIONABLE, TIER_FEATURES, MondrianConformal, PlattCalibrator,
                  add_engineered, best_f1_threshold, make_preprocessor)

warnings.filterwarnings("ignore", category=FutureWarning)
ALPHAS = (0.05, 0.10, 0.20)
STACK_BASES = ["Logistic Regression", "Random Forest", "SVM (RBF)", "XGBoost", "LightGBM"]


def _base_pipelines(cols, df_ref, pos_weight: float, seed: int):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    def P(clf):
        return Pipeline([("prep", make_preprocessor(cols, df_ref)), ("clf", clf)])
    return [
        ("Logistic Regression", P(LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))),
        ("Random Forest", P(RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                                                   class_weight="balanced_subsample",
                                                   random_state=seed, n_jobs=1))),
        ("SVM (RBF)", P(SVC(C=1.0, probability=True, class_weight="balanced", random_state=seed))),
        ("XGBoost", P(XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                                    colsample_bytree=0.7, scale_pos_weight=pos_weight,
                                    eval_metric="logloss", random_state=seed, n_jobs=1, verbosity=0))),
        ("LightGBM", P(LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=8,
                                      min_child_samples=10, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.7, class_weight="balanced",
                                      random_state=seed, n_jobs=1, verbose=-1))),
    ]


class EarlyLensModel:
    """calibration="crossfit" (default, deployed): meta-learner, Platt scaler, threshold and
    conformal scores are all fitted on *out-of-fold* stack predictions for every training
    student, so the base models can use 100% of the training data.
    calibration="holdout": the earlier design — 20% of students are held out for calibration
    (kept for the ablation in the report)."""

    def __init__(self, tier: str, seed: int = 42, calibration: str = "crossfit"):
        self.tier, self.seed, self.calibration = tier, seed, calibration
        self.cols = TIER_FEATURES[tier]

    # --------------------------------------------------------------- training
    def _oof_matrix(self, est, X, y, groups):
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=self.seed).split(X, y, groups))
        return np.column_stack([cross_val_predict(clone(p), X, y, cv=inner, method="predict_proba")[:, 1]
                                for _, p in est])

    def fit(self, df: pd.DataFrame, y, groups):
        y = np.asarray(y); groups = np.asarray(groups)
        X = df[self.cols].reset_index(drop=True)
        if self.calibration == "holdout":
            tr, ca = next(StratifiedGroupKFold(5, shuffle=True, random_state=self.seed).split(X, y, groups))
        else:
            tr = ca = np.arange(len(X))
        Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y[tr], groups[tr]
        pos_w = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
        est = _base_pipelines(self.cols, X, pos_w, self.seed)
        self.names = [n for n, _ in est]
        Z = self._oof_matrix(est, Xtr, ytr, gtr)               # out-of-fold base predictions
        self.meta = LogisticRegression(C=1.0, max_iter=2000).fit(Z, ytr)
        self.bases = {n: clone(p).fit(Xtr, ytr) for n, p in est}
        if self.calibration == "holdout":
            p_stack = self._stack_proba(X.iloc[ca])
            yca = y[ca]
        else:
            p_stack, yca = self.meta.predict_proba(Z)[:, 1], ytr   # honest OOF stack output
        self.platt = PlattCalibrator().fit(p_stack, yca)
        p_cal = self.platt.predict(p_stack)
        self.threshold = best_f1_threshold(yca, p_cal)
        self.conformal = MondrianConformal().fit(p_cal, yca)
        self.n_cal, self.n_cal_pos = len(yca), int(yca.sum())
        self._build_explainer_map()
        return self

    def _stack_proba(self, X):
        Z = np.column_stack([self.bases[n].predict_proba(X)[:, 1] for n in self.names])
        return self.meta.predict_proba(Z)[:, 1]

    # ------------------------------------------------------------- inference
    def _prep_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        d = add_engineered(df)
        return d[self.cols].reset_index(drop=True)

    def predict_proba_df(self, df: pd.DataFrame):
        """Returns (raw stack probability, calibrated probability)."""
        X = self._prep_frame(df)
        p_raw = self._stack_proba(X)
        return p_raw, self.platt.predict(p_raw)

    def decide(self, p_cal: float, alpha: float) -> dict:
        in0, in1 = self.conformal.sets(np.array([p_cal]), alpha)
        in0, in1 = bool(in0[0]), bool(in1[0])
        if in1 and not in0:
            label, text = "at_risk", "At risk (confident)"
        elif in0 and not in1:
            label, text = "on_track", "On track (confident)"
        else:
            label, text = "uncertain", "Uncertain — refer to counsellor"
        return {"alpha": alpha, "decision": label, "decision_text": text,
                "prediction_set": [k for k, v in (("on_track", in0), ("at_risk", in1)) if v]}

    # ---------------------------------------------------------- explanations
    def _build_explainer_map(self):
        pipe = self.bases["LightGBM"]
        prep = pipe.named_steps["prep"]
        origins = []
        for name, trans, cols in prep.transformers_:
            if name == "num":
                origins += list(cols)
            elif name == "cat":
                for c, cats in zip(cols, trans.categories_):
                    origins += [c] * len(cats)
        self.origins = origins

    def explain(self, df_row: pd.DataFrame, top: int = 8) -> list[dict]:
        """Exact TreeSHAP contributions (log-odds) of the LightGBM component,
        summed over one-hot columns back to the original features."""
        X = self._prep_frame(df_row)
        pipe = self.bases["LightGBM"]
        Z = pipe.named_steps["prep"].transform(X)
        contrib = pipe.named_steps["clf"].predict(Z, pred_contrib=True)[0][:-1]
        agg: dict[str, float] = {}
        for o, v in zip(self.origins, contrib):
            agg[o] = agg.get(o, 0.0) + float(v)
        items = sorted(agg.items(), key=lambda kv: -abs(kv[1]))[:top]
        return [{"feature": k, "value": _py(X.iloc[0][k]), "shap": round(v, 4)} for k, v in items]

    # ------------------------------------------------------- counterfactuals
    def counterfactuals(self, row: dict, target: float | None = None, max_changes: int = 3,
                        n_plans: int = 3) -> dict:
        """Minimal-cost changes to ACTIONABLE features that push calibrated risk
        below `target` (default: the model's decision threshold). Model-based what-if
        analysis, NOT a causal claim."""
        target = self.threshold if target is None else target
        base = pd.DataFrame([row])
        p0 = float(self.predict_proba_df(base)[1][0])
        if p0 <= target:   # already below the intervention threshold: nothing to recommend
            return {"baseline": round(p0, 4), "target": round(float(target), 4), "reached": True, "plans": []}
        opts: dict[str, list] = {}
        for f, spec in ACTIONABLE.items():
            if f not in row:
                continue
            cur, vals = row[f], spec["values"]
            if spec["type"] == "binary":
                alts = [v for v in vals if v != cur and (v == "yes") == (spec["direction"] == "up")]
            elif spec["direction"] == "up":
                alts = [v for v in vals if v > cur]
            else:
                alts = [v for v in vals if v < cur]
            if alts:
                opts[f] = alts
        feats = list(opts)
        rows, meta = [], []
        for k in range(1, max_changes + 1):
            for sub in itertools.combinations(feats, k):
                for combo in itertools.product(*[opts[f] for f in sub]):
                    r = dict(row)
                    cost = 0.0
                    for f, v in zip(sub, combo):
                        r[f] = v
                        cost += _cost(f, row[f], v)
                    rows.append(r); meta.append((sub, combo, cost))
        if not rows:
            return {"baseline": p0, "target": target, "plans": [], "reached": p0 <= target}
        P = self.predict_proba_df(pd.DataFrame(rows))[1]
        best: dict[tuple, tuple] = {}
        for (sub, combo, cost), p in zip(meta, P):
            ok = p <= target
            key = sub
            cand = (not ok, cost if ok else p, cost, p, combo)
            if key not in best or cand < best[key]:
                best[key] = cand
        ranked = sorted(best.items(), key=lambda kv: kv[1][:2])
        reached_any = any(not v[0] for _, v in ranked)
        plans = []
        for sub, (notok, _, cost, p, combo) in ranked:
            if reached_any and notok:
                continue
            plans.append({
                "changes": [{"feature": f, "label": ACTIONABLE[f]["label"], "from": _py(row[f]),
                             "to": _py(v)} for f, v in zip(sub, combo)],
                "new_risk": round(float(p), 4), "cost": round(float(cost), 3), "reaches_target": bool(not notok)})
            if len(plans) >= n_plans:
                break
        return {"baseline": round(p0, 4), "target": round(float(target), 4), "reached": bool(p0 <= target),
                "plans": plans}


def _cost(f, cur, new):
    spec = ACTIONABLE[f]
    if spec["type"] == "binary":
        return 1.0
    vals = spec["values"]
    span = max(vals) - min(vals)
    return abs(float(new) - float(cur)) / span


def _py(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    return v
