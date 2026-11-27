"""Publication-style figures from outputs/results.json  ->  outputs/figures/*.png
    python backend/plots.py
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from core import OUT_DIR

FIG = OUT_DIR / "figures"; FIG.mkdir(exist_ok=True, parents=True)
R = json.loads((OUT_DIR / "results.json").read_text())
TIERS = ["T0", "T1", "T2"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
ACC, GREY = "#0f766e", "#8a9aa8"


def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.close()


# 1. model comparison per tier (PR-AUC)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
for ax, t in zip(axes, TIERS):
    B = R["benchmark"][t]
    names = sorted(B, key=lambda n: B[n]["pr_auc"]["mean"])
    ax.barh(names, [B[n]["pr_auc"]["mean"] for n in names], xerr=[B[n]["pr_auc"]["std"] for n in names], color=GREY, capsize=2)
    p = R["proposed"][t]["cal"]["pr_auc"]
    ax.barh(["Proposed stack"], [p["mean"]], xerr=[p["std"]], color=ACC, capsize=2)
    ax.set_title(f"{t}: PR-AUC (mean ± SD, {R['cv']['n_folds']} folds)"); ax.set_xlim(0, 1)
save("01_model_comparison_pr_auc.png")

# 2. lead-time curve
fig, ax = plt.subplots(figsize=(6, 4))
for label, vals, col in (("Best single model", [(R["benchmark"][t][R["stats"][t]["best_baseline"]]["pr_auc"]) for t in TIERS], GREY),
                         ("Proposed stack", [R["proposed"][t]["cal"]["pr_auc"] for t in TIERS], ACC)):
    ax.errorbar(TIERS, [v["mean"] for v in vals], yerr=[v["std"] for v in vals], marker="o", capsize=3, label=label, color=col)
ax.set_ylabel("PR-AUC (at-risk class)"); ax.set_title("Lead time vs. performance"); ax.legend(); ax.set_ylim(0, 1)
save("02_lead_time_curve.png")

# 3. baseline / optimized / proposed @T1 across metrics
T1b = R["stats"]["T1"]["best_baseline"]; bo = R["stats"]["T1"].get("best_optimized")
rows = [(f"Baseline ({T1b})", R["benchmark"]["T1"][T1b])]
if bo: rows.append((f"Optimized ({bo})", R["tuned_T1"][bo]))
rows.append(("Proposed", R["proposed"]["T1"]["cal"]))
metrics = ["pr_auc", "roc_auc", "brier", "ece"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, m in zip(axes, metrics):
    ax.bar([r[0].split(" (")[0] for r in rows], [r[1][m]["mean"] for r in rows], yerr=[r[1][m]["std"] for r in rows], color=[GREY, "#5b7c99", ACC][-len(rows):], capsize=3)
    ax.set_title(m.upper().replace("_", "-") + (" (lower = better)" if m in ("brier", "ece") else ""))
save("03_baseline_optimized_proposed.png")

# 4. reliability diagrams
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, t in zip(axes, TIERS):
    P = R["proposed"][t]
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for k, c, lab in (("reliability_raw", GREY, "stack output"), ("reliability_cal", ACC, "after Platt")):
        ax.plot([b["conf"] for b in P[k]], [b["acc"] for b in P[k]], marker="o", color=c, label=lab)
    ax.set_title(f"{t} reliability"); ax.set_xlabel("predicted risk"); ax.set_ylabel("observed at-risk fraction"); ax.legend()
save("04_reliability.png")

# 5. confusion matrices (best single vs proposed, T1)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (title, m) in zip(axes, [(f"{T1b} (T1, thr 0.5)", R["benchmark"]["T1"][T1b]), ("Proposed (T1, tuned thr)", R["proposed"]["T1"]["cal"])]):
    M = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(M, cmap="Greens"); ax.set_title(title)
    for i in range(2):
        for j in range(2): ax.text(j, i, M[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["pred pass", "pred at-risk"]); ax.set_yticks([0, 1], ["actual pass", "actual at-risk"])
save("05_confusion_matrices_T1.png")

# 6. global SHAP
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, t in zip(axes, TIERS):
    g = R["shap_global"][t][:10][::-1]
    ax.barh([x["feature"] for x in g], [x["mean_abs_shap"] for x in g], color=ACC); ax.set_title(f"{t}: mean |SHAP|")
save("06_shap_global.png")

# 7. conformal coverage
fig, ax = plt.subplots(figsize=(6, 4))
al = [0.05, 0.1, 0.2]
for t, c in zip(TIERS, ["#a3b8c8", "#5b7c99", ACC]):
    ax.plot([1 - a for a in al], [R["proposed"][t]["conformal"][str(a)]["coverage"] for a in al], marker="o", color=c, label=t)
ax.plot([0.8, 0.95], [0.8, 0.95], "k--", lw=1, label="ideal"); ax.set_xlabel("target coverage"); ax.set_ylabel("empirical coverage"); ax.legend()
ax.set_title("Conformal coverage (out-of-fold)")
save("07_conformal_coverage.png")
print("figures written to", FIG)
