/* EarlyLens dashboard — vanilla JS, no build step. All text is inserted with
   textContent (never innerHTML) so API/user data cannot inject markup. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const NS = "http://www.w3.org/2000/svg";

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.setAttribute("style", v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : (100 * x).toFixed(d) + "%");
const f3 = (x) => (x === null || x === undefined ? "–" : Number(x).toFixed(3));
const pm = (m) => (m ? `${m.mean.toFixed(3)} ± ${m.std.toFixed(3)}` : "–");
const pval = (p) => (p === null || p === undefined ? "–" : p < 0.001 ? "<0.001" : p.toFixed(3));

async function api(path, opts) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch (_) { /* non-JSON */ }
  if (!r.ok) {
    const d = body && body.detail;
    const msg = d && d.errors ? d.errors.join("; ") : typeof d === "string" ? d : `HTTP ${r.status}`;
    throw new Error(msg);
  }
  return body;
}

const state = { schema: null, results: {}, examples: [], stage: "T1", values: {}, actual: null };
const TIERS = ["T0", "T1", "T2"];
const TIER_SHORT = { T0: "T0 · Enrolment", T1: "T1 · After period 1", T2: "T2 · After period 2" };
const TIER_SUB = { T0: "background & habits only", T1: "+ G1 and absences", T2: "+ G2 (shortest lead time)" };

/* --------------------------------------------------------------- charts */
function barGroups(cats, series, { height = 240, max = 1, min = 0, fmt = (v) => v.toFixed(2) } = {}) {
  const W = 560, H = height, L = 40, R = 10, T = 14, B = 34;
  const iw = W - L - R, ih = H - T - B;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img" });
  const y = (v) => T + ih * (1 - (v - min) / (max - min));
  for (let i = 0; i <= 4; i++) {
    const v = min + ((max - min) * i) / 4;
    svg.append(s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "ax" }), s("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
  }
  const gw = iw / cats.length, bw = Math.min(46, (gw * 0.8) / series.length);
  cats.forEach((c, ci) => {
    const gx = L + gw * ci + gw / 2 - (bw * series.length) / 2;
    series.forEach((se, si) => {
      const v = se.values[ci];
      if (v === null || v === undefined) return;
      const x = gx + si * bw;
      svg.append(s("rect", { x: x + 1, y: y(v), width: bw - 2, height: Math.max(0, y(min) - y(v)), rx: 3, style: `fill:${se.color}` }));
      if (se.err && se.err[ci] != null)
        svg.append(s("line", { x1: x + bw / 2, x2: x + bw / 2, y1: y(v - se.err[ci]), y2: y(Math.min(max, v + se.err[ci])), stroke: "currentColor", "stroke-width": 1.2 }));
      svg.append(s("text", { x: x + bw / 2, y: y(v) - 5, "text-anchor": "middle", class: "tx" }, fmt(v)));
    });
    svg.append(s("text", { x: L + gw * ci + gw / 2, y: H - 12, "text-anchor": "middle", class: "tx" }, c));
  });
  return svg;
}

function reliability(raw, cal) {
  const W = 300, H = 300, L = 38, B = 34, T = 10, R = 10;
  const x = (v) => L + (W - L - R) * v, y = (v) => T + (H - T - B) * (1 - v);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img" });
  for (let i = 0; i <= 5; i++) {
    const v = i / 5;
    svg.append(s("line", { x1: x(v), x2: x(v), y1: y(0), y2: y(1), class: "ax" }), s("line", { x1: x(0), x2: x(1), y1: y(v), y2: y(v), class: "ax" }),
      s("text", { x: x(v), y: H - 18, "text-anchor": "middle" }, v.toFixed(1)), s("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(1)));
  }
  svg.append(s("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "currentColor", "stroke-dasharray": "4 3", opacity: 0.5 }));
  const draw = (pts, color, dash) => {
    const d = pts.map((p, i) => `${i ? "L" : "M"}${x(p.conf)},${y(p.acc)}`).join(" ");
    svg.append(s("path", { d, fill: "none", style: `stroke:${color}`, "stroke-width": 2, "stroke-dasharray": dash || "" }));
    pts.forEach((p) => svg.append(s("circle", { cx: x(p.conf), cy: y(p.acc), r: 2 + Math.min(5, Math.sqrt(p.n) / 4), style: `fill:${color}`, opacity: 0.85 })));
  };
  draw(raw, "#8a9aa8", "5 3"); draw(cal, "var(--accent)");
  svg.append(s("text", { x: W / 2, y: H - 3, "text-anchor": "middle" }, "predicted risk"), s("text", { x: 10, y: H / 2, transform: `rotate(-90 10 ${H / 2})`, "text-anchor": "middle" }, "observed fraction at risk"));
  return svg;
}

function shapBars(items, { signed = true, unit = "" } = {}) {
  const max = Math.max(...items.map((i) => Math.abs(i.v)), 1e-9);
  const box = h("div", { class: "bars" });
  items.forEach((i) => {
    const w = (Math.abs(i.v) / max) * 50;
    const bar = h("div", { class: "bar " + (signed ? (i.v >= 0 ? "pos" : "neg") : "neu"), style: signed ? `${i.v >= 0 ? "left:50%" : `right:50%`};width:${w}%` : `left:0;width:${(Math.abs(i.v) / max) * 100}%` });
    box.append(h("div", { class: "b", title: i.title || "" }, h("span", { text: i.label }), h("div", { class: "track" }, signed ? h("div", { class: "axis" }) : null, bar)));
  });
  return box;
}

/* ----------------------------------------------------------------- tabs */
function initTabs() {
  const go = (name) => {
    document.querySelectorAll("#tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== "tab-" + name));
    if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  };
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => go(b.dataset.tab)));
  const start = (location.hash || "#predict").slice(1);
  go(["predict", "evidence", "fairness", "about"].includes(start) ? start : "predict");
}

/* -------------------------------------------------------------- predict */
function buildPredict() {
  const root = $("#tab-predict");
  root.replaceChildren();
  const left = h("div", { class: "card" });
  const right = h("div", { id: "result" });
  root.append(
    h("h1", { text: "Assess a student" }),
    h("p", { class: "lead", text: "Pick how much is known so far. The earlier the stage, the more time there is to act — but the less certain the prediction. Every flag comes with a calibrated probability and an honest 'I am not sure' option." }),
    h("div", { class: "grid split" }, left, right));

  const stages = h("div", { class: "stages", role: "group", "aria-label": "Prediction stage" });
  TIERS.forEach((t) => stages.append(h("button", { class: "stage", "aria-pressed": String(state.stage === t), "data-t": t, onclick: () => { state.stage = t; state.actual = null; refreshStage(); } }, h("b", { text: TIER_SHORT[t] }), h("span", { text: TIER_SUB[t] }))));

  const exSel = h("select", { id: "ex", "aria-label": "Load a real student" }, h("option", { value: "", text: "Load a real student from the dataset…" }));
  state.examples.forEach((e, i) => exSel.append(h("option", { value: String(i), text: `Student #${e.id} · ${e.subject}` })));
  exSel.addEventListener("change", () => {
    if (exSel.value === "") return;
    const e = state.examples[+exSel.value];
    Object.assign(state.values, e.inputs);
    state.actual = e;
    renderForm();
  });
  const alpha = h("select", { id: "alpha", "aria-label": "Uncertainty level" }, ...state.schema.alphas.map((a) => h("option", { value: a, selected: a === 0.1 ? true : null, text: `α = ${Math.round(a * 100)}% (≥${Math.round((1 - a) * 100)}% coverage)` })));
  const btn = h("button", { class: "btn", id: "go", onclick: assess, text: "Assess risk" });

  left.append(stages, h("div", { class: "row", style: "margin-bottom:12px" }, exSel), h("div", { id: "form" }), h("div", { class: "row", style: "margin-top:10px" }, btn, h("label", { class: "f small", style: "flex:1;min-width:190px" }, "Uncertainty level", alpha)));
  state.schema.fields.forEach((f) => (state.values[f.name] = f.default));
  renderForm();
  right.append(h("div", { class: "card muted", text: "Results appear here: calibrated risk, whether the model is confident, what drives it (TreeSHAP) and the smallest realistic changes that would lower it." }));
}

function refreshStage() {
  document.querySelectorAll(".stage").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.t === state.stage)));
  renderForm();
}

function renderForm() {
  const box = $("#form");
  box.replaceChildren();
  const inputs = new Set(state.schema.tier_inputs[state.stage]);
  const groups = {};
  state.schema.fields.filter((f) => inputs.has(f.name)).forEach((f) => (groups[f.group] ||= []).push(f));
  const order = ["Progress", "Course", "Support", "Habits", "School", "Family", "Background"];
  Object.keys(groups).sort((a, b) => order.indexOf(a) - order.indexOf(b)).forEach((g) => {
    const fs = h("fieldset", {}, h("legend", { text: g }));
    const grid = h("div", { class: "fields" });
    groups[g].forEach((f) => {
      let ctl;
      if (f.kind === "select") {
        ctl = h("select", { id: "f_" + f.name }, ...f.options.map((o) => h("option", { value: o, text: o, selected: state.values[f.name] === o ? true : null })));
      } else {
        ctl = h("input", { id: "f_" + f.name, type: "number", min: f.min, max: f.max, step: 1, value: state.values[f.name], inputmode: "numeric" });
      }
      ctl.addEventListener("input", () => { state.values[f.name] = f.kind === "select" ? ctl.value : ctl.value === "" ? "" : Number(ctl.value); state.actual = null; });
      grid.append(h("label", { class: "f", for: "f_" + f.name }, f.label, ctl, f.hint ? h("small", { text: f.hint }) : null));
    });
    fs.append(grid);
    box.append(fs);
  });
}

async function assess() {
  const btn = $("#go"), out = $("#result");
  btn.disabled = true; btn.textContent = "Assessing…";
  try {
    const r = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stage: state.stage, features: state.values, alpha: Number($("#alpha").value) }) });
    renderResult(out, r);
  } catch (e) {
    out.replaceChildren(h("div", { class: "card" }, h("p", { class: "err", text: "Could not assess: " + e.message })));
  } finally { btn.disabled = false; btn.textContent = "Assess risk"; }
}

function renderResult(out, r) {
  out.replaceChildren();
  const u = r.uncertainty;
  const setTxt = "{ " + (u.prediction_set.map((x) => (x === "at_risk" ? "at risk" : "on track")).join(", ") || "∅") + " }";
  const why = {
    at_risk: `At the ${Math.round((1 - u.alpha) * 100)}% level only “at risk” is statistically plausible for this profile.`,
    on_track: `At the ${Math.round((1 - u.alpha) * 100)}% level only “on track” is statistically plausible for this profile.`,
    uncertain: `At the ${Math.round((1 - u.alpha) * 100)}% level the model cannot rule out either outcome — a person should look at this case.`,
  }[u.decision];

  const head = h("div", { class: "card" },
    h("div", { class: "row", style: "justify-content:space-between;align-items:flex-start" },
      h("div", {}, h("div", { class: "muted small", text: `Calibrated probability of failing (${r.stage_label})` }), h("div", { class: "big mono", text: pct(r.risk_probability, 1) })),
      h("div", { style: "text-align:right" }, h("span", { class: "chip " + u.decision, text: u.decision_text }), h("div", { class: "muted small", style: "margin-top:6px", text: "Conformal set: " + setTxt }))),
    h("div", { class: "gauge", role: "img", "aria-label": `risk ${pct(r.risk_probability)}, alert threshold ${pct(r.decision_threshold)}` },
      h("div", { class: "fill", style: `width:${Math.max(1, r.risk_probability * 100)}%` }),
      h("div", { class: "tick", style: `left:${r.decision_threshold * 100}%` }, h("em", { text: "alert threshold " + pct(r.decision_threshold, 0) }))),
    h("p", { class: "small", style: "margin:0 0 6px" }, h("b", { text: r.flagged_at_threshold ? "Above the alert threshold. " : "Below the alert threshold. " }), why));
  if (state.actual) {
    const a = state.actual;
    head.append(h("p", { class: "small muted", style: "margin:8px 0 0" }, `Ground truth for this real student: final grade ${a.actual_final_grade}/20 → `, h("b", { class: a.actual_at_risk ? "bad" : "good", text: a.actual_at_risk ? "failed (at risk)" : "passed" })));
  }
  out.append(head);

  if (r.explanation && r.explanation.length) {
    const items = r.explanation.map((e) => ({ label: `${e.feature} = ${e.value}`, v: e.shap, title: `${e.shap > 0 ? "+" : ""}${e.shap} log-odds` }));
    out.append(h("div", { class: "card", style: "margin-top:16px" }, h("h3", { text: "Why this score? (exact TreeSHAP)" }),
      h("p", { class: "small muted", text: "Contribution of each factor to the gradient-boosting component of the ensemble, in log-odds. Right = pushes toward “at risk”, left = away from it." }), shapBars(items)));
  }
  const cf = r.counterfactuals;
  if (cf) {
    const c = h("div", { class: "card", style: "margin-top:16px" }, h("h3", { text: "What would help? (constrained what-if)" }));
    if (cf.reached && !cf.plans.length) c.append(h("p", { class: "small", text: `Risk is already below the ${pct(cf.target, 0)} target — no change needed.` }));
    else if (!cf.plans.length) c.append(h("p", { class: "small", text: "No realistic single-step change among the actionable factors lowers the risk meaningfully at this stage." }));
    cf.plans.forEach((p, i) => c.append(h("div", { class: "plan" },
      h("div", {}, h("b", { text: `Option ${i + 1}: ` }), p.changes.map((x) => `${x.label}: ${x.from} → ${x.to}`).join(" · ")),
      h("div", { class: "small muted", text: `Predicted risk ${pct(cf.baseline, 0)} → ${pct(p.new_risk, 0)}` + (p.reaches_target ? ` (below ${pct(cf.target, 0)} target)` : " (does not reach target)") }))));
    c.append(h("div", { class: "note", text: "Model-based association, not a proven causal effect. Only factors a student or school can plausibly change are searched (study time, absences, support, going out, alcohol)." }));
    out.append(c);
  }
}

/* ------------------------------------------------------------- evidence */
const MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "KNN", "Naive Bayes", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost", "ANN (MLP)"];

function table(head, rows, { hl = -1 } = {}) {
  return h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((t) => h("th", { text: t })))),
    h("tbody", {}, rows.map((r, i) => h("tr", { class: i === hl ? "hl" : "" }, r.map((c) => h("td", { text: c })))))));
}
function confusion(m, title) {
  const cell = (v, bad) => h("div", { style: `padding:10px;text-align:center;border-radius:8px;background:${bad ? "var(--risk-bg)" : "var(--ok-bg)"}` }, h("b", { class: "mono", text: v }));
  return h("div", {}, h("div", { class: "small", style: "font-weight:700;margin-bottom:6px", text: title }),
    h("div", { style: "display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;align-items:center;font-size:11.5px;color:var(--muted)" },
      h("span"), h("span", { text: "pred. pass", style: "text-align:center" }), h("span", { text: "pred. at-risk", style: "text-align:center" }),
      h("span", { text: "actual pass" }), cell(m.tn, false), cell(m.fp, true),
      h("span", { text: "actual at-risk" }), cell(m.fn, true), cell(m.tp, false)));
}

function buildEvidence() {
  const root = $("#tab-evidence"); root.replaceChildren();
  const R = state.results;
  if (!R.benchmark || !R.proposed) { root.append(h("div", { class: "card", text: "No results.json found. Run python backend/train.py first." })); return; }
  const D = R.dataset, cv = R.cv;
  root.append(h("h1", { text: "Evidence" }),
    h("p", { class: "lead", text: `Every number on this page was measured by backend/train.py with ${cv.n_folds}-fold grouped cross-validation (${cv.n_splits} folds × ${cv.n_repeats} repeats; ${cv.splitter}). Nothing is hand-typed.` }));
  const kp = (b, a) => h("div", { class: "card kpi" }, h("b", { text: b }), h("span", { text: a }));
  const best = (t) => R.stats[t].best_baseline;
  root.append(h("div", { class: "grid g3", style: "grid-template-columns:repeat(auto-fit,minmax(170px,1fr))" },
    kp(D.n_records.toLocaleString(), `student–course records (${D.n_math} math + ${D.n_portuguese} Portuguese)`),
    kp(D.n_unique_students_groups.toLocaleString(), "identity groups (same student never in train and test)"),
    kp(pct(D.prevalence_at_risk, 1), "at risk (final grade < 10 / 20)"),
    kp(f3(R.proposed.T1.cal.pr_auc.mean), "PR-AUC at T1 — proposed model")));

  // lead-time
  const lt = h("div", { class: "card", style: "margin-top:16px" }, h("h2", { text: "Lead time vs. accuracy" }),
    h("p", { class: "small muted", text: "PR-AUC of the at-risk class by how early we predict. Bars: best single model (chosen by mean PR-AUC at that stage) vs. the proposed calibrated stack. Whiskers: ±1 SD across folds." }),
    barGroups(TIERS.map((t) => TIER_SHORT[t]), [
      { name: "Best single model", color: "#8a9aa8", values: TIERS.map((t) => R.benchmark[t][best(t)].pr_auc.mean), err: TIERS.map((t) => R.benchmark[t][best(t)].pr_auc.std) },
      { name: "Proposed stack", color: "var(--accent)", values: TIERS.map((t) => R.proposed[t].cal.pr_auc.mean), err: TIERS.map((t) => R.proposed[t].cal.pr_auc.std) }], { fmt: (v) => v.toFixed(2) }),
    h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:#8a9aa8" }), "Best single model: " + TIERS.map((t) => `${t} ${best(t)}`).join(" · ")), h("span", {}, h("i", { style: "background:var(--accent)" }), "Proposed stack")));
  const L = R.stats.lead_time;
  lt.append(h("p", { class: "small", text: `Moving T0→T1 changes proposed PR-AUC by ${(L["T0->T1"].mean_diff >= 0 ? "+" : "")}${L["T0->T1"].mean_diff.toFixed(3)} (corrected-t p ${pval(L["T0->T1"].p_nb)}); T1→T2 by ${(L["T1->T2"].mean_diff >= 0 ? "+" : "")}${L["T1->T2"].mean_diff.toFixed(3)} (p ${pval(L["T1->T2"].p_nb)}). Without any grade (T0) the problem is genuinely hard; one period of grades changes it completely.` }));
  root.append(lt);

  // baseline -> optimized -> proposed
  const st = R.stats.T1, bb = best("T1"), bm = R.benchmark.T1[bb];
  const rows = [], mrow = (name, m, extra) => [name, f3(m.pr_auc.mean), f3(m.roc_auc.mean), f3(m.f1.mean), f3(m.recall.mean), f3(m.brier.mean), f3(m.ece.mean), ...extra];
  rows.push(mrow(`Baseline · ${bb}`, bm, ["–", "–"]));
  const tuned = R.tuned_T1 || {};
  Object.keys(tuned).forEach((n) => rows.push(mrow(`Optimized · ${n}`, tuned[n], [(tuned[n].pr_auc.mean - bm.pr_auc.mean >= 0 ? "+" : "") + (tuned[n].pr_auc.mean - bm.pr_auc.mean).toFixed(3), n === st.best_optimized ? pval(st.optimized_vs_best_baseline.pr_auc.p_nb) : "–"])));
  const pr = R.proposed.T1.cal;
  if (R.ablation_holdout_T1) { const a = R.ablation_holdout_T1.cal; rows.push(mrow("Ablation · proposed with 20% hold-out calibration", a, [(a.pr_auc.mean - bm.pr_auc.mean >= 0 ? "+" : "") + (a.pr_auc.mean - bm.pr_auc.mean).toFixed(3), "–"])); }
  rows.push(mrow("Proposed · cross-fit stack + calibration", pr, [(pr.pr_auc.mean - bm.pr_auc.mean >= 0 ? "+" : "") + (pr.pr_auc.mean - bm.pr_auc.mean).toFixed(3), pval(st.proposed_vs_best_baseline.pr_auc.p_nb)]));
  const cmp = (k, a) => { const x = st[k][a]; return `${x.mean_diff >= 0 ? "+" : ""}${x.mean_diff.toFixed(3)} [${x.ci95[0].toFixed(3)}, ${x.ci95[1].toFixed(3)}], p=${pval(x.p_nb)}`; };
  const sig = st.proposed_vs_best_baseline.pr_auc.p_nb < 0.05;
  const verdict = h("div", { class: "note", style: "margin-top:12px" }, h("b", { text: "Honest reading: " }),
    sig ? "the proposed stack is significantly different from the best single model on PR-AUC." :
      `on discrimination (PR-AUC / ROC-AUC) the proposed stack is statistically indistinguishable from the best single models on this small dataset (p=${pval(st.proposed_vs_best_baseline.pr_auc.p_nb)} vs best baseline${st.best_optimized ? `, p=${pval(st.proposed_vs_best_optimized.pr_auc.p_nb)} vs tuned ${st.best_optimized}` : ""}). Its value is what it adds on top: probabilities with calibration comparable to the best single models, uncertainty sets with measured coverage, stage-aware early prediction, explanations, what-if advice and an audit.`);
  root.append(h("div", { class: "card", style: "margin-top:16px" }, h("h2", { text: "Baseline → optimized → proposed (stage T1)" }),
    h("p", { class: "small muted", text: "Optimized = Optuna-tuned with nested CV (tuning never sees the outer test fold). Threshold-dependent metrics (F1, recall) use 0.5 for baseline/optimized and the calibration-set F1-optimal threshold for the proposed model, so compare threshold-free columns (PR-AUC, ROC-AUC, Brier) first." }),
    table(["Model", "PR-AUC", "ROC-AUC", "F1", "Recall", "Brier", "ECE", "Δ PR-AUC", "p (NB)"], rows, { hl: rows.length - 1 }),
    h("div", { class: "small", style: "margin-top:10px" }, h("b", { text: "Paired tests (Nadeau–Bengio corrected t, 95% CI of the difference): " }),
      h("ul", { class: "tight" },
        h("li", { text: "Proposed vs best baseline — PR-AUC " + cmp("proposed_vs_best_baseline", "pr_auc") }),
        h("li", { text: "Proposed vs best baseline — Brier " + cmp("proposed_vs_best_baseline", "brier") + " (negative = better)" }),
        st.best_optimized ? h("li", { text: `Proposed vs best optimized (${st.best_optimized}) — PR-AUC ` + cmp("proposed_vs_best_optimized", "pr_auc") }) : null,
        st.best_optimized ? h("li", { text: `Optimized (${st.best_optimized}) vs best baseline — PR-AUC ` + cmp("optimized_vs_best_baseline", "pr_auc") }) : null)), verdict));

  // full benchmark with tier selector
  const sel = h("select", { "aria-label": "Stage" }, ...TIERS.map((t) => h("option", { value: t, text: TIER_SHORT[t], selected: t === "T1" ? true : null })));
  const bench = h("div", { class: "card", style: "margin-top:16px" }), cm = h("div", { class: "grid g2", style: "margin-top:12px" });
  const drawBench = () => {
    const t = sel.value, B = R.benchmark[t], tim = R.timing || {};
    const names = MODEL_ORDER.filter((n) => B[n]);
    const bestN = names.reduce((a, b) => (B[b].pr_auc.mean > B[a].pr_auc.mean ? b : a));
    const rows = names.map((n) => [n, pm(B[n].accuracy), pm(B[n].precision), pm(B[n].recall), pm(B[n].f1), pm(B[n].roc_auc), pm(B[n].pr_auc), tim[n] && t === "T1" ? tim[n].fit_s.toFixed(3) : "–", tim[n] && t === "T1" ? tim[n].predict_ms_per_student.toFixed(3) : "–"]);
    const P = R.proposed[t].cal;
    rows.push(["Proposed stack (calibrated)", pm(P.accuracy), pm(P.precision), pm(P.recall), pm(P.f1), pm(P.roc_auc), pm(P.pr_auc), "–", "–"]);
    bench.replaceChildren(h("div", { class: "row", style: "justify-content:space-between" }, h("h2", { text: "All 11 algorithms, default settings" }), sel),
      h("p", { class: "small muted", text: "Mean ± SD over folds at threshold 0.5 (proposed uses its own threshold). Fit/predict time: median of 3 sequential runs on a 5-fold training split (stage T1), ms per student for prediction. PR-AUC is the headline metric: only ~22% of students fail, so accuracy rewards ignoring them." }),
      table(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Fit s", "ms/student"], rows, { hl: names.indexOf(bestN) }));
    cm.replaceChildren(h("div", { class: "card" }, confusion(B[bestN], `Best single model · ${bestN} (${t})`), h("p", { class: "small muted", text: "Counts summed over all test folds." })),
      h("div", { class: "card" }, confusion(P, `Proposed stack (${t})`), h("p", { class: "small muted", text: `Uses the F1-optimal threshold ≈ ${R.proposed[t].threshold_mean.toFixed(2)}, so it trades some precision for recall.` })));
  };
  sel.addEventListener("change", drawBench); drawBench();
  root.append(bench, cm);

  // calibration + conformal
  const calSel = h("select", { "aria-label": "Stage" }, ...TIERS.map((t) => h("option", { value: t, text: TIER_SHORT[t], selected: t === "T1" ? true : null })));
  const calBox = h("div", { class: "card", style: "margin-top:16px" });
  const drawCal = () => {
    const t = calSel.value, P = R.proposed[t];
    const confRows = Object.keys(P.conformal).map((a) => { const c = P.conformal[a]; return [`${Math.round((1 - a) * 100)}%`, pct(c.coverage), pct(c.coverage_at_risk), pct(c.coverage_pass), pct(c.singleton_rate), pct(c.uncertain_rate), pct(c.selective_accuracy_pooled)]; });
    calBox.replaceChildren(h("div", { class: "row", style: "justify-content:space-between" }, h("h2", { text: "Calibration & uncertainty" }), calSel),
      h("div", { class: "grid g2" },
        h("div", {}, h("h3", { text: "Reliability diagram (out-of-fold)" }), reliability(P.reliability_raw, P.reliability_cal),
          h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:#8a9aa8" }), `stack output (Brier ${f3(P.raw.brier.mean)}, ECE ${f3(P.raw.ece.mean)})`), h("span", {}, h("i", { style: "background:var(--accent)" }), `after Platt (Brier ${f3(P.cal.brier.mean)}, ECE ${f3(P.cal.ece.mean)})`))),
        h("div", {}, h("h3", { text: "Conformal prediction (Mondrian, per class)" }),
          table(["Target", "Coverage", "At-risk cov.", "Pass cov.", "Confident", "Uncertain", "Acc. when confident"], confRows),
          h("p", { class: "small muted", text: "Coverage is the share of students whose true outcome is inside the prediction set — it should be ≥ the target. 'Uncertain' cases (set has both labels or none) are routed to a human." }))));
  };
  calSel.addEventListener("change", drawCal); drawCal();
  root.append(calBox);

  // global shap
  if (R.shap_global && R.shap_global.T1) {
    const g = (t) => shapBars(R.shap_global[t].slice(0, 12).map((x) => ({ label: x.feature, v: x.mean_abs_shap })), { signed: false });
    root.append(h("div", { class: "card", style: "margin-top:16px" }, h("h2", { text: "What drives risk? (mean |TreeSHAP|)" }),
      h("div", { class: "grid g3" }, ...TIERS.map((t) => h("div", {}, h("h3", { text: TIER_SHORT[t] }), g(t)))),
      h("p", { class: "small muted", text: "Average absolute contribution to log-odds, LightGBM component, all students. Notice how G1/G2 dominate once available — this is exactly why a leakage-free early tier matters." })));
  }
}

/* ------------------------------------------------------------- fairness */
function buildFairness() {
  const root = $("#tab-fairness"); root.replaceChildren();
  const F = state.results.fairness;
  if (!F) { root.append(h("div", { class: "card", text: "No fairness results found." })); return; }
  root.append(h("h1", { text: "Fairness audit" }),
    h("p", { class: "lead", text: "Does the early-warning flag students from different groups at different rates, or miss them differently? Gaps are the max–min difference across groups (groups with <20 students are skipped). 95% bootstrap intervals show how much of a gap could be noise." }));
  const labels = { baseline: "Baseline (sensitive features used)", no_sensitive: "Without sex / age / address", reweighed: "Kamiran–Calders reweighing" };
  const ci = (g, k) => `${g.gaps[k].toFixed(3)} [${g.gap_ci95[k][0].toFixed(2)}, ${g.gap_ci95[k][1].toFixed(2)}]`;
  Object.keys(F.attributes).forEach((attr) => {
    const rows = Object.entries(F.attributes[attr]).map(([v, g]) => [labels[v] || v, ci(g, "tpr_gap"), ci(g, "fpr_gap"), ci(g, "dp_gap"), f3(g.pr_auc), f3(g.overall_recall)]);
    const pa = F.proposed_audit_T1 && F.proposed_audit_T1[attr];
    if (pa) rows.push(["Proposed stack (own thresholds)", ci(pa, "tpr_gap"), ci(pa, "fpr_gap"), ci(pa, "dp_gap"), "–", "–"]);
    const base = F.attributes[attr].baseline.groups;
    const grows = Object.entries(base).map(([g, m]) => [g, m.n, pct(m.prevalence), pct(m.selection_rate), pct(m.tpr), pct(m.fpr), pct(m.precision)]);
    root.append(h("div", { class: "card", style: "margin-bottom:16px" }, h("h2", { text: `Attribute: ${attr}` }),
      table(["Variant", "TPR gap (equal opp.)", "FPR gap", "Selection-rate gap", "PR-AUC", "Recall"], rows),
      h("h3", { style: "margin-top:14px", text: "Per-group detail (baseline LightGBM)" }),
      table(["Group", "n", "Actual at-risk", "Flagged", "TPR", "FPR", "Precision"], grows)));
  });
  root.append(h("div", { class: "note", text: "Reading this honestly: differences in flag rate partly reflect real differences in outcomes between groups (see 'Actual at-risk'), so demographic parity is not the right target on its own. Equal-opportunity gaps (TPR) matter most: a high gap means one group's struggling students are missed more often. Small groups give wide intervals — treat point estimates with caution." }));
}

/* ---------------------------------------------------------------- about */
function buildAbout() {
  const R = state.results, D = R.dataset || {};
  const root = $("#tab-about"); root.replaceChildren();
  const li = (...t) => h("li", {}, ...t);
  root.append(h("h1", { text: "Method & limits" }),
    h("div", { class: "grid g2" },
      h("div", { class: "card" }, h("h2", { text: "What EarlyLens does" }),
        h("ul", { class: "tight" },
          li(h("b", { text: "Stage-aware tiers. " }), "T0 (background only), T1 (+G1, absences), T2 (+G2). One model per tier, so each prediction only uses what is truly known at that time — no hidden use of later grades."),
          li(h("b", { text: "Stacked ensemble. " }), "Logistic regression, random forest, SVM, XGBoost and LightGBM → logistic meta-learner trained on group-aware out-of-fold predictions."),
          li(h("b", { text: "Calibration. " }), "Platt scaling fitted on cross-fitted (out-of-fold) stack predictions of every training student, so the base models can use all the data and 'x%' can be read as a probability."),
          li(h("b", { text: "Uncertainty. " }), "Class-conditional (Mondrian) conformal prediction on those out-of-fold scores: a prediction set that aims for ≥ 1−α coverage within each class; ambiguous cases are referred to a counsellor. Measured out-of-fold coverage is on the Evidence tab."),
          li(h("b", { text: "Explanations. " }), "Exact TreeSHAP values of the LightGBM component, aggregated from one-hot columns to the original factors."),
          li(h("b", { text: "What-if advice. " }), "Exhaustive search (≤3 changes) over actionable factors only, minimising a normalised change cost until risk falls below the alert threshold."),
          li(h("b", { text: "Fairness audit. " }), "Group TPR/FPR/selection-rate gaps with bootstrap intervals; sensitive-feature removal and reweighing tested under the same CV."))),
      h("div", { class: "card" }, h("h2", { text: "Honest limitations" }),
        h("ul", { class: "tight" },
          li(`Small data: ${D.n_records || "≈1,000"} records from two Portuguese schools in one period. Results will not transfer to other systems without re-validation.`),
          li("The proposed stack is not guaranteed to beat a well-tuned single model on this little data; the Evidence tab reports the measured differences and their statistical tests, including when they are not significant."),
          li("Cross-fitted conformal scores only approximate the exchangeability behind the formal guarantee; we therefore report coverage measured on untouched test folds (per-fold SD shown) rather than relying on theory. A new cohort may drift."),
          li("Counterfactuals are model-based associations, not causal estimates; study time and absences are confounded with motivation."),
          li("Absences are assumed to be recorded 'so far' at T1; in the original data they may include later weeks, which could make T1 slightly optimistic."),
          li("Final grade G3 < 10 is used as 'at risk'. 'Fail' here also includes students with G3 = 0 (likely dropouts)."),
          li("Sex and age are present in the source data; the fairness tab tests whether removing them helps. A person must always review a flag — this is decision support, not decision making."))),
      h("div", { class: "card" }, h("h2", { text: "Dataset" }),
        h("p", { class: "small", text: D.source || "UCI Student Performance dataset." }),
        h("p", { class: "small muted", text: "P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. In Proc. of 5th FUBUTEC, 2008. License: CC BY 4.0." })),
      h("div", { class: "card" }, h("h2", { text: "API" }),
        h("p", { class: "small" }, "Interactive docs at ", h("a", { href: "/docs", text: "/docs" }), ". Key endpoints: ", h("code", { text: "POST /api/predict" }), ", ", h("code", { text: "GET /api/results" }), ", ", h("code", { text: "GET /api/schema" }), ", ", h("code", { text: "GET /api/history" }), "."))));
}

/* ----------------------------------------------------------------- boot */
(async function boot() {
  initTabs();
  try {
    const hl = await api("/api/health");
    const el = $("#health"); el.textContent = hl.status === "ok" ? "API online" : "models missing"; el.className = "health " + (hl.status === "ok" ? "ok" : "bad");
    [state.schema, state.results, state.examples] = await Promise.all([api("/api/schema"), api("/api/results"), api("/api/examples")]);
    buildPredict(); buildEvidence(); buildFairness(); buildAbout();
  } catch (e) {
    const el = $("#health"); el.textContent = "API offline"; el.className = "health bad";
    $("#tab-predict").replaceChildren(h("div", { class: "card" }, h("p", { class: "err", text: "Could not reach the API: " + e.message })));
  }
})();
