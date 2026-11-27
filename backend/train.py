"""Reproducible experiment + training pipeline for EarlyLens.

    python backend/train.py            # everything (≈ 15-25 min on 2 cores)
    python backend/train.py --stage benchmark|timing|tuned|proposed|fairness|final
    python backend/train.py --quick    # tiny smoke run (not for reporting)

All numbers written to outputs/results.json are MEASURED by this script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from core import (ACTIONABLE, MODEL_DIR, MODEL_NAMES, OUT_DIR, SEED, SENSITIVE, TIER_FEATURES,
                  TIER_LABELS, TIER_RAW_INPUTS, MondrianConformal, conformal_summary,
                  load_data, make_pipeline, reliability_bins, score_all, timed)
from model import ALPHAS, EarlyLensModel

N_SPLITS, N_REPEATS = 5, 3
RES_PATH = OUT_DIR / "results.json"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece"]


# ------------------------------------------------------------------- utilities
def get_folds(df, quick=False):
    reps = 1 if quick else N_REPEATS
    folds = []
    for r in range(reps):
        sgk = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=r)
        for k, (tr, te) in enumerate(sgk.split(df, df["y"], df["group"])):
            folds.append((r, k, tr, te))
    return folds


def load_results():
    return json.loads(RES_PATH.read_text()) if RES_PATH.exists() else {}


def save_results(res):
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    RES_PATH.write_text(json.dumps(res, indent=1))


def agg(fold_scores: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        v = np.array([f[m] for f in fold_scores], float)
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "folds": v.tolist()}
    for c in ("tp", "fp", "fn", "tn"):
        out[c] = int(sum(f[c] for f in fold_scores))
    return out


def nb_test(a, b):
    """Nadeau-Bengio corrected resampled paired t-test (+ Wilcoxon)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    J = len(d)
    ratio = 1.0 / (N_SPLITS - 1)                      # n_test / n_train
    var = d.var(ddof=1)
    if var == 0:
        return {"mean_diff": float(d.mean()), "t": None, "p_nb": None, "ci95": [float(d.mean())] * 2,
                "p_wilcoxon": None, "n_folds": J, "wins": int((d > 0).sum())}
    se = np.sqrt((1.0 / J + ratio) * var)
    t = d.mean() / se
    p = 2 * (1 - stats.t.cdf(abs(t), J - 1))
    h = stats.t.ppf(0.975, J - 1) * se
    try:
        pw = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        pw = None
    return {"mean_diff": float(d.mean()), "t": float(t), "p_nb": float(p),
            "ci95": [float(d.mean() - h), float(d.mean() + h)], "p_wilcoxon": pw,
            "n_folds": J, "wins": int((d > 0).sum())}


# ------------------------------------------------------------------- benchmark
def _bench_fold(df, tr, te, tier, name):
    cols = TIER_FEATURES[tier]
    pipe = make_pipeline(name, cols, df)
    pipe.fit(df.iloc[tr][cols], df.iloc[tr]["y"])
    p = pipe.predict_proba(df.iloc[te][cols])[:, 1]
    return score_all(df.iloc[te]["y"].values, p, 0.5)


def stage_benchmark(df, res, quick):
    folds = get_folds(df, quick)
    out = {}
    for tier in TIER_FEATURES:
        out[tier] = {}
        for name in MODEL_NAMES:
            t = time.time()
            sc = Parallel(n_jobs=2)(delayed(_bench_fold)(df, tr, te, tier, name) for _, _, tr, te in folds)
            out[tier][name] = agg(sc)
            print(f"[bench] {tier} {name:20s} PR-AUC={out[tier][name]['pr_auc']['mean']:.3f} "
                  f"ROC={out[tier][name]['roc_auc']['mean']:.3f} ({time.time()-t:.0f}s)", flush=True)
    res["benchmark"] = out
    res["cv"] = {"n_splits": N_SPLITS, "n_repeats": 1 if quick else N_REPEATS, "n_folds": len(folds),
                 "splitter": "StratifiedGroupKFold (groups = student identity across both subjects)"}


def stage_timing(df, res, quick):
    sgk = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=0)
    tr, te = next(sgk.split(df, df["y"], df["group"]))
    cols = TIER_FEATURES["T1"]
    out = {}
    for name in MODEL_NAMES:
        fits, preds = [], []
        for _ in range(3):
            pipe = make_pipeline(name, cols, df)
            _, tf = timed(pipe.fit, df.iloc[tr][cols], df.iloc[tr]["y"])
            _, tp = timed(pipe.predict_proba, df.iloc[te][cols])
            fits.append(tf); preds.append(tp)
        out[name] = {"fit_s": float(np.median(fits)), "predict_ms_per_student": float(np.median(preds) / len(te) * 1000),
                     "n_train": int(len(tr)), "n_test": int(len(te))}
        print(f"[timing] {name:20s} fit={out[name]['fit_s']:.3f}s  pred={out[name]['predict_ms_per_student']:.3f} ms/student", flush=True)
    res["timing"] = out


# ------------------------------------------------------------------ Optuna nested
def _suggest(name, trial, pos_w):
    if name == "Logistic Regression":
        return dict(C=trial.suggest_float("C", 1e-3, 1e2, log=True),
                    class_weight=trial.suggest_categorical("cw", [None, "balanced"]))
    if name == "Random Forest":
        return dict(max_depth=trial.suggest_int("max_depth", 3, 20),
                    min_samples_leaf=trial.suggest_int("msl", 1, 10),
                    max_features=trial.suggest_categorical("mf", ["sqrt", "log2", 0.5]),
                    class_weight=trial.suggest_categorical("cw", [None, "balanced_subsample"]))
    if name == "XGBoost":
        return dict(max_depth=trial.suggest_int("max_depth", 2, 6),
                    learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
                    n_estimators=trial.suggest_int("n", 100, 400),
                    subsample=trial.suggest_float("ss", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("cs", 0.4, 1.0),
                    min_child_weight=trial.suggest_int("mcw", 1, 10),
                    reg_lambda=trial.suggest_float("l2", 1e-2, 10, log=True),
                    scale_pos_weight=trial.suggest_float("spw", 1.0, pos_w * 1.5))
    if name == "LightGBM":
        return dict(num_leaves=trial.suggest_int("leaves", 4, 32),
                    learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
                    n_estimators=trial.suggest_int("n", 100, 400),
                    min_child_samples=trial.suggest_int("mcs", 5, 40),
                    subsample=trial.suggest_float("ss", 0.5, 1.0), subsample_freq=1,
                    colsample_bytree=trial.suggest_float("cs", 0.4, 1.0),
                    reg_lambda=trial.suggest_float("l2", 1e-2, 10, log=True),
                    class_weight=trial.suggest_categorical("cw", [None, "balanced"]))
    raise KeyError(name)


def _tuned_fold(df, tr, te, name, tier, n_trials, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    cols = TIER_FEATURES[tier]
    Xtr, ytr, gtr = df.iloc[tr][cols], df.iloc[tr]["y"].values, df.iloc[tr]["group"].values
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
    pos_w = float((ytr == 0).sum() / (ytr == 1).sum())

    def objective(trial):
        kw = _suggest(name, trial, pos_w)
        if name == "Random Forest":
            kw["n_estimators"] = 200
        s = []
        for a, b in inner:
            pipe = make_pipeline(name, cols, df, **kw)
            pipe.fit(Xtr.iloc[a], ytr[a])
            s.append(average_precision_score(ytr[b], pipe.predict_proba(Xtr.iloc[b])[:, 1]))
        return float(np.mean(s))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    kw = _suggest(name, optuna.trial.FixedTrial(study.best_params), pos_w)
    if name == "Random Forest":
        kw["n_estimators"] = 200
    pipe = make_pipeline(name, cols, df, **kw)
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(df.iloc[te][cols])[:, 1]
    return score_all(df.iloc[te]["y"].values, p, 0.5), study.best_params, float(study.best_value)


def stage_tuned(df, res, quick):
    folds = get_folds(df, quick)
    trials = 4 if quick else 20
    out = {}
    for name in ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]:
        t = time.time()
        r = Parallel(n_jobs=2)(delayed(_tuned_fold)(df, tr, te, name, "T1", trials, SEED + i)
                               for i, (_, _, tr, te) in enumerate(folds))
        out[name] = agg([x[0] for x in r])
        out[name]["best_params_per_fold"] = [x[1] for x in r]
        out[name]["inner_cv_pr_auc_mean"] = float(np.mean([x[2] for x in r]))
        out[name]["n_trials"] = trials
        print(f"[tuned] {name:20s} PR-AUC={out[name]['pr_auc']['mean']:.3f} inner={out[name]['inner_cv_pr_auc_mean']:.3f} ({time.time()-t:.0f}s)", flush=True)
    res["tuned_T1"] = out


# ---------------------------------------------------------------------- proposed
def _prop_fold(df, tr, te, tier, seed, calibration="crossfit"):
    m = EarlyLensModel(tier, seed=seed, calibration=calibration).fit(df.iloc[tr], df.iloc[tr]["y"].values, df.iloc[tr]["group"].values)
    yte = df.iloc[te]["y"].values
    p_raw, p_cal = m.predict_proba_df(df.iloc[te])
    sc_cal = score_all(yte, p_cal, m.threshold)
    sc_raw = score_all(yte, p_raw, 0.5)
    conf = {str(a): conformal_summary(yte, p_cal, m.conformal, a) for a in ALPHAS}
    sets = {str(a): [x.astype(int).tolist() for x in m.conformal.sets(p_cal, a)] for a in ALPHAS}
    return {"cal": sc_cal, "raw": sc_raw, "conf": conf, "thr": m.threshold, "te": te.tolist(),
            "p_raw": p_raw.tolist(), "p_cal": p_cal.tolist(), "sets": sets}


def stage_proposed(df, res, quick):
    folds = get_folds(df, quick)
    out = {}
    for tier in TIER_FEATURES:
        t = time.time()
        r = Parallel(n_jobs=2)(delayed(_prop_fold)(df, tr, te, tier, SEED + i) for i, (_, _, tr, te) in enumerate(folds))
        cal = agg([x["cal"] for x in r])
        raw = agg([x["raw"] for x in r])
        conf = {}
        for a in ALPHAS:
            rows = [x["conf"][str(a)] for x in r]
            conf[str(a)] = {k: float(np.mean([q[k] for q in rows if q[k] is not None])) for k in
                            ["coverage", "coverage_at_risk", "coverage_pass", "singleton_rate", "uncertain_rate", "selective_accuracy"]}
            tot_s = sum(q["n_single"] for q in rows)
            conf[str(a)]["selective_accuracy_pooled"] = float(sum(q["n_single_correct"] for q in rows) / max(tot_s, 1))
            conf[str(a)]["coverage_std"] = float(np.std([q["coverage"] for q in rows], ddof=1))
        # pooled OOF (average each student's repeated predictions) for reliability + fairness
        n = len(df)
        acc = {"p_raw": np.zeros(n), "p_cal": np.zeros(n), "cnt": np.zeros(n), "thr": np.zeros(n)}
        sets_acc = {str(a): {"in0": np.zeros(n), "in1": np.zeros(n)} for a in ALPHAS}
        for x in r:
            te = np.array(x["te"])
            acc["p_raw"][te] += x["p_raw"]; acc["p_cal"][te] += x["p_cal"]; acc["cnt"][te] += 1
            acc["thr"][te] += x["thr"]
            for a in ALPHAS:
                sets_acc[str(a)]["in0"][te] += x["sets"][str(a)][0]; sets_acc[str(a)]["in1"][te] += x["sets"][str(a)][1]
        c = acc["cnt"]
        np.savez_compressed(OUT_DIR / f"oof_proposed_{tier}.npz", y=df["y"].values, p_raw=acc["p_raw"] / c,
                            p_cal=acc["p_cal"] / c, thr=acc["thr"] / c, group=df["group"].values)
        y = df["y"].values
        out[tier] = {"cal": cal, "raw": raw, "conformal": conf,
                     "threshold_mean": float(np.mean([x["thr"] for x in r])),
                     "reliability_raw": reliability_bins(y, acc["p_raw"] / c),
                     "reliability_cal": reliability_bins(y, acc["p_cal"] / c),
                     "pooled_oof": {"brier_raw": float(np.mean((acc["p_raw"] / c - y) ** 2)),
                                    "brier_cal": float(np.mean((acc["p_cal"] / c - y) ** 2))}}
        print(f"[proposed] {tier} PR-AUC={cal['pr_auc']['mean']:.3f} ROC={cal['roc_auc']['mean']:.3f} "
              f"Brier raw/cal={raw['brier']['mean']:.3f}/{cal['brier']['mean']:.3f} "
              f"ECE raw/cal={raw['ece']['mean']:.3f}/{cal['ece']['mean']:.3f} ({time.time()-t:.0f}s)", flush=True)
    res["proposed"] = out


def stage_ablation(df, res, quick):
    """Hold-out calibration (v1, 20% of students withheld) vs cross-fit calibration (deployed)."""
    folds = get_folds(df, quick)
    r = Parallel(n_jobs=2)(delayed(_prop_fold)(df, tr, te, "T1", SEED + i, "holdout") for i, (_, _, tr, te) in enumerate(folds))
    cal = agg([x["cal"] for x in r]); raw = agg([x["raw"] for x in r])
    conf = {str(a): {k: float(np.mean([x["conf"][str(a)][k] for x in r])) for k in ["coverage", "coverage_at_risk", "coverage_pass", "singleton_rate", "uncertain_rate"]} for a in ALPHAS}
    res["ablation_holdout_T1"] = {"cal": cal, "raw": raw, "conformal": conf}
    print(f"[ablation] holdout T1 PR-AUC={cal['pr_auc']['mean']:.3f} Brier={cal['brier']['mean']:.3f}", flush=True)


def stage_stats(df, res):
    out = {}
    def best(tier):
        b = res["benchmark"][tier]
        return max(b, key=lambda k: b[k]["pr_auc"]["mean"])
    for tier in TIER_FEATURES:
        bb = best(tier)
        prop = res["proposed"][tier]["cal"]
        out[tier] = {"best_baseline": bb}
        out[tier]["proposed_vs_best_baseline"] = {m: nb_test(prop[m]["folds"], res["benchmark"][tier][bb][m]["folds"])
                                                  for m in ["pr_auc", "roc_auc", "brier"]}
        if tier == "T1" and "tuned_T1" in res:
            bo = max(res["tuned_T1"], key=lambda k: res["tuned_T1"][k]["pr_auc"]["mean"])
            out[tier]["best_optimized"] = bo
            opt = res["tuned_T1"][bo]
            out[tier]["optimized_vs_best_baseline"] = {m: nb_test(opt[m]["folds"], res["benchmark"][tier][bb][m]["folds"])
                                                      for m in ["pr_auc", "roc_auc", "brier"]}
            out[tier]["proposed_vs_best_optimized"] = {m: nb_test(prop[m]["folds"], opt[m]["folds"])
                                                      for m in ["pr_auc", "roc_auc", "brier"]}
        if tier == "T1" and "ablation_holdout_T1" in res:
            out[tier]["crossfit_vs_holdout"] = {m: nb_test(prop[m]["folds"], res["ablation_holdout_T1"]["cal"][m]["folds"]) for m in ["pr_auc", "roc_auc", "brier"]}
    nxt = {"T0": "T1", "T1": "T2"}
    out["lead_time"] = {f"{a}->{b}": nb_test(res["proposed"][b]["cal"]["pr_auc"]["folds"],
                                            res["proposed"][a]["cal"]["pr_auc"]["folds"]) for a, b in nxt.items()}
    res["stats"] = out


# --------------------------------------------------------------------- fairness
def _group_metrics(y, pred, mask):
    yy, pp = y[mask], pred[mask]
    pos, neg = (yy == 1).sum(), (yy == 0).sum()
    return {"n": int(mask.sum()), "prevalence": float(yy.mean()), "selection_rate": float(pp.mean()),
            "tpr": float(((pp == 1) & (yy == 1)).sum() / pos) if pos else None,
            "fpr": float(((pp == 1) & (yy == 0)).sum() / neg) if neg else None,
            "precision": float(((pp == 1) & (yy == 1)).sum() / max(pp.sum(), 1))}


def _gaps(y, pred, attr):
    gm = {g: _group_metrics(y, pred, attr == g) for g in np.unique(attr)}
    gm = {g: v for g, v in gm.items() if v["n"] >= 20}
    tpr = [v["tpr"] for v in gm.values() if v["tpr"] is not None]
    fpr = [v["fpr"] for v in gm.values() if v["fpr"] is not None]
    sel = [v["selection_rate"] for v in gm.values()]
    return gm, {"tpr_gap": float(max(tpr) - min(tpr)), "fpr_gap": float(max(fpr) - min(fpr)),
                "dp_gap": float(max(sel) - min(sel))}


def _boot_ci(y, pred, attr, n=300, seed=0):
    rng = np.random.default_rng(seed)
    N = len(y); acc = {"tpr_gap": [], "fpr_gap": [], "dp_gap": []}
    for _ in range(n):
        i = rng.integers(0, N, N)
        try:
            _, g = _gaps(y[i], pred[i], attr[i])
        except ValueError:
            continue
        for k in acc: acc[k].append(g[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


def _kc_weights(y, attr):
    """Kamiran-Calders reweighing: w(g,c) = P(g)P(c)/P(g,c)."""
    w = np.ones(len(y))
    for g in np.unique(attr):
        for c in (0, 1):
            m = (attr == g) & (y == c)
            if m.sum():
                w[m] = (attr == g).mean() * (y == c).mean() / m.mean()
    return w


def _fair_fold(df, tr, te, variant, attr_name, seed):
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import Pipeline
    from core import make_preprocessor
    cols = list(TIER_FEATURES["T1"])
    if variant == "no_sensitive":
        cols = [c for c in cols if c not in ("sex", "age", "address")]
    prep = make_preprocessor(cols, df)
    clf = LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=8, min_child_samples=10, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.7, class_weight="balanced", random_state=seed,
                         n_jobs=1, verbose=-1)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    fit_kw = {}
    if variant == "reweighed":
        fit_kw["clf__sample_weight"] = _kc_weights(df.iloc[tr]["y"].values, df.iloc[tr][attr_name].values)
    pipe.fit(df.iloc[tr][cols], df.iloc[tr]["y"], **fit_kw)
    return te, pipe.predict_proba(df.iloc[te][cols])[:, 1]


def stage_fairness(df, res, quick):
    folds = get_folds(df, quick)
    y = df["y"].values
    variants = [("baseline", None), ("no_sensitive", None)] + [("reweighed", a) for a in SENSITIVE]
    oof = {}
    for v, a in variants:
        r = Parallel(n_jobs=2)(delayed(_fair_fold)(df, tr, te, v, a, SEED + i) for i, (_, _, tr, te) in enumerate(folds))
        p = np.zeros(len(df)); c = np.zeros(len(df))
        for te, pp in r:
            p[te] += pp; c[te] += 1
        oof[(v, a)] = p / c
    out = {"model": "LightGBM (balanced), tier T1, decision threshold 0.5", "attributes": {}}
    for attr_name in SENSITIVE:
        attr = df[attr_name].astype(str).values
        rows = {}
        for (v, a), p in oof.items():
            if v == "reweighed" and a != attr_name:
                continue
            pred = (p >= 0.5).astype(int)
            gm, g = _gaps(y, pred, attr)
            rows[v] = {"groups": gm, "gaps": g, "gap_ci95": _boot_ci(y, pred, attr, 100 if quick else 300),
                       "pr_auc": float(average_precision_score(y, p)), "overall_recall": float(pred[y == 1].mean())}
        out["attributes"][attr_name] = rows
    # audit of the PROPOSED model (its own per-fold thresholds, T1)
    z = np.load(OUT_DIR / "oof_proposed_T1.npz")
    pred = (z["p_cal"] >= z["thr"]).astype(int)
    out["proposed_audit_T1"] = {}
    for attr_name in SENSITIVE:
        attr = df[attr_name].astype(str).values
        gm, g = _gaps(y, pred, attr)
        out["proposed_audit_T1"][attr_name] = {"groups": gm, "gaps": g, "gap_ci95": _boot_ci(y, pred, attr, 100 if quick else 300)}
    res["fairness"] = out
    print("[fairness] done", flush=True)


# ------------------------------------------------------------------------ final
def stage_final(df, res):
    MODEL_DIR.mkdir(exist_ok=True)
    shap_info = {}
    for tier in TIER_FEATURES:
        t = time.time()
        m = EarlyLensModel(tier, seed=SEED).fit(df, df["y"].values, df["group"].values)
        joblib.dump(m, MODEL_DIR / f"earlylens_{tier}.joblib", compress=3)
        print(f"[final] {tier} fitted+saved ({time.time()-t:.0f}s) thr={m.threshold:.2f} n_cal={m.n_cal}/{m.n_cal_pos}", flush=True)
        if tier in ("T0", "T1", "T2"):
            # global importance = mean |TreeSHAP| of the LightGBM component over all students
            pipe = m.bases["LightGBM"]
            Z = pipe.named_steps["prep"].transform(m._prep_frame(df))
            C = pipe.named_steps["clf"].predict(Z, pred_contrib=True)[:, :-1]
            per = {}
            for o, col in zip(m.origins, C.T):
                per.setdefault(o, np.zeros(len(df)))
                per[o] += col
            shap_info[tier] = sorted(({"feature": k, "mean_abs_shap": float(np.abs(v).mean())} for k, v in per.items()),
                                     key=lambda d: -d["mean_abs_shap"])[:15]
            if tier == "T1":
                import shap  # offline cross-check of our exact TreeSHAP shortcut
                ex = shap.TreeExplainer(pipe.named_steps["clf"])
                sv = ex.shap_values(Z[:50])
                sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
                res.setdefault("checks", {})["tree_shap_matches_lightgbm_pred_contrib_maxabs"] = float(np.abs(sv - C[:50]).max())
    res["shap_global"] = shap_info
    # examples for the demo UI (real students; outcome known)
    rng = np.random.default_rng(7)
    idx = np.concatenate([rng.choice(df.index[df.y == 1], 12, replace=False),
                          rng.choice(df.index[df.y == 0], 18, replace=False)])
    ex = []
    for i in idx:
        r = df.loc[i]
        ex.append({"id": int(i), "subject": r["subject"], "actual_final_grade": int(r["G3"]), "actual_at_risk": int(r["y"]),
                   "inputs": {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in TIER_RAW_INPUTS["T2"]}})
    rng.shuffle(ex)
    (OUT_DIR / "examples.json").write_text(json.dumps(ex, indent=1))


def stage_dataset(df, res):
    res["dataset"] = {
        "source": "UCI Student Performance (Cortez & Silva, 2008), CC BY 4.0; mirrored files student-mat.csv + student-por.csv",
        "n_records": int(len(df)), "n_math": int((df.subject == "math").sum()), "n_portuguese": int((df.subject == "portuguese").sum()),
        "n_unique_students_groups": int(df.group.nunique()),
        "target": f"at-risk = final grade G3 < 10 (of 20)", "prevalence_at_risk": float(df.y.mean()),
        "prevalence_by_subject": {s: float(df[df.subject == s].y.mean()) for s in ("math", "portuguese")},
        "tier_labels": TIER_LABELS, "tier_features": {k: v for k, v in TIER_RAW_INPUTS.items()},
        "n_features_by_tier": {k: len(v) for k, v in TIER_FEATURES.items()},
        "g3_zero_count": int((df.G3 == 0).sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    df = load_data()
    res = load_results()
    t0 = time.time()
    stages = ["dataset", "benchmark", "timing", "tuned", "proposed", "ablation", "stats", "fairness", "final"] if a.stage == "all" else [a.stage]
    for s in stages:
        if s == "dataset": stage_dataset(df, res)
        elif s == "benchmark": stage_benchmark(df, res, a.quick)
        elif s == "timing": stage_timing(df, res, a.quick)
        elif s == "tuned": stage_tuned(df, res, a.quick)
        elif s == "proposed": stage_proposed(df, res, a.quick)
        elif s == "ablation": stage_ablation(df, res, a.quick)
        elif s == "stats": stage_stats(df, res)
        elif s == "fairness": stage_fairness(df, res, a.quick)
        elif s == "final": stage_final(df, res)
        save_results(res)
    res["run"] = {"seconds_last_run": time.time() - t0, "quick": a.quick, "seed": SEED}
    save_results(res)
    print("DONE", f"{time.time()-t0:.0f}s")
