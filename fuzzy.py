"""
fuzzy.py
========
Fuzzy MAINTENANCE ADVISOR (course Part I – Fuzzy Logic), placed after the neural network.

    neural network  --->  fault confidence  c  (0..1)  ┐
    19 features     --->  signature strength s  (0..1) ┴──> Mamdani fuzzy system ──> urgency u (0..100) ──> action

Inputs
  c : how sure the network is that the motor is faulty      c = 1 − P(healthy)
  s : how strong the fault signature is in the current      (key feature of the predicted fault, rescaled:
      0 = typical healthy motor, 0.35 = early fault, 0.65 = medium, 0.9 = severe)

Mamdani inference (exactly as in the course)
  1. fuzzification     : triangular / trapezoidal membership functions
  2. rule evaluation   : AND = min
  3. implication       : clip the output set at the rule strength (min)
  4. aggregation       : max of all clipped sets
  5. defuzzification   : centre of gravity  u* = Σ u·μ(u) / Σ μ(u)

Output → action:  u < 25 Normal · 25–50 Watch · 50–75 Plan maintenance · ≥ 75 Stop the motor
"""
from __future__ import annotations

import json
import os
import numpy as np

from features import FEATURE_NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(ROOT, "models", "fuzzy_calibration.json")


# ------------------------------------------------------------------ membership functions
def trimf(x, a, b, c):
    """Triangle: 0 at a, 1 at b, 0 at c."""
    x = np.asarray(x, float)
    return np.clip(np.minimum((x - a) / (b - a + 1e-12), (c - x) / (c - b + 1e-12)), 0, 1)


def trapmf(x, a, b, c, d):
    """Trapezoid: rises a→b, flat b→c, falls c→d (a=b or c=d gives a shoulder)."""
    x = np.asarray(x, float)
    up = np.ones_like(x) if b == a else (x - a) / (b - a)
    down = np.ones_like(x) if d == c else (d - x) / (d - c)
    return np.clip(np.minimum(np.minimum(up, 1.0), down), 0, 1)


CONF = {"Low": ("trap", 0, 0, 0.2, 0.45), "Medium": ("tri", 0.25, 0.5, 0.75), "High": ("trap", 0.55, 0.8, 1, 1)}
SIGN = {"Weak": ("trap", 0, 0, 0.15, 0.35), "Moderate": ("tri", 0.2, 0.45, 0.7), "Strong": ("trap", 0.55, 0.8, 1, 1)}
URG = {"None": ("trap", 0, 0, 10, 25), "Watch": ("tri", 15, 35, 55), "Plan": ("tri", 45, 65, 85),
       "Stop": ("trap", 75, 90, 100, 100)}

# rule base: IF confidence is <row> AND signature is <col> THEN urgency is <value>
RULES = {
    ("Low", "Weak"): "None",     ("Low", "Moderate"): "Watch",     ("Low", "Strong"): "Watch",
    ("Medium", "Weak"): "Watch", ("Medium", "Moderate"): "Plan",   ("Medium", "Strong"): "Plan",
    ("High", "Weak"): "Watch",   ("High", "Moderate"): "Plan",     ("High", "Strong"): "Stop",
}
U = np.linspace(0, 100, 501)          # output universe of discourse


def mf(x, spec):
    return trimf(x, *spec[1:]) if spec[0] == "tri" else trapmf(x, *spec[1:])


def infer(c, s, detail=False):
    """Mamdani inference for one motor. Returns urgency (0..100), and the details if asked."""
    mc = {k: float(mf(c, v)) for k, v in CONF.items()}          # 1. fuzzification
    ms = {k: float(mf(s, v)) for k, v in SIGN.items()}
    agg = np.zeros_like(U)
    fired = []
    for (a, b), out in RULES.items():
        w = min(mc[a], ms[b])                                   # 2. AND = min
        if w > 0:
            agg = np.maximum(agg, np.minimum(w, mf(U, URG[out])))  # 3. clip (min) + 4. aggregate (max)
            fired.append((a, b, out, w))
    u = float((U * agg).sum() / agg.sum()) if agg.sum() > 0 else 0.0   # 5. centroid
    if detail:
        return u, {"mu_conf": mc, "mu_sign": ms, "fired": fired, "aggregate": agg}
    return u


def action(u):
    if u < 25:
        return "Normal operation", "✅"
    if u < 50:
        return "Watch – check again soon", "👀"
    if u < 75:
        return "Plan maintenance", "🛠️"
    return "Stop the motor", "⛔"


# ------------------------------------------------------------------ signature strength from the features
KEY = {1: ["brb_lsb_dB", "brb_usb_dB"], 2: ["I2_I1_negseq"], 3: ["brg_lsb_dB", "brg_usb_dB"], 4: ["V2_V1_negseq"]}
ANCHORS = [0.0, 0.15, 0.35, 0.65, 0.9]    # healthy median, healthy p95, severity 1, 2, 3 medians


def calibrate(df):
    """Anchor points of each fault's key feature, learned from the TRAINING data."""
    cal = {}
    for c, feats in KEY.items():
        x = df[feats].max(axis=1)
        h = x[df.label == 0]
        pts = [float(h.median()), float(h.quantile(0.95))] + \
              [float(x[(df.label == c) & (df.severity == sv)].median()) for sv in (1, 2, 3)]
        cal[str(c)] = sorted(pts)
    return cal


def signature_strength(feat_vec, fault, cal):
    """Rescale the key feature of `fault` (1..4) to 0..1 by piecewise-linear interpolation on the anchors."""
    x = max(feat_vec[FEATURE_NAMES.index(f)] for f in KEY[fault])
    pts = cal[str(fault)]
    return float(np.clip(np.interp(x, pts, ANCHORS, left=0.0, right=min(1.0, ANCHORS[-1] + 0.1)), 0, 1))


def load_calibration():
    with open(CALIB_PATH) as f:
        return json.load(f)


def advise(feat_vec, proba, cal):
    """Full advisor for one motor: network probabilities (5 classes) + raw features → dict."""
    c = float(1 - proba[0])
    fault = int(np.argmax(proba[1:]) + 1)
    s = signature_strength(feat_vec, fault, cal)
    u, det = infer(c, s, detail=True)
    act, icon = action(u)
    return {"confidence": c, "signature": s, "fault": fault, "urgency": u, "action": act, "icon": icon, **det}


# ------------------------------------------------------------------ evaluation + figures (python fuzzy.py)
if __name__ == "__main__":
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import train as T
    import plots

    df = pd.read_csv(T.DATA)
    prep = T.prepare(df, "diagnosis", 0)
    cal = calibrate(prep["sets"]["train"])
    os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)
    json.dump(cal, open(CALIB_PATH, "w"), indent=1)

    b = T.load_bundle(os.path.join(T.MOD, "diagnosis_bundle.pkl"))
    net = b["models"]["MLP-BP"]
    val = prep["sets"]["val"]
    P = net.predict_proba(prep["X_val"])
    rows = []
    for i in range(len(val)):
        r = advise(val.iloc[i][FEATURE_NAMES].values.astype(float), P[i], cal)
        rows.append({"label": int(val.label.iloc[i]), "severity": int(val.severity.iloc[i]),
                     "c": r["confidence"], "s": r["signature"], "u": r["urgency"], "action": r["action"]})
    R = pd.DataFrame(rows)
    summ = R.groupby("severity").u.describe()[["mean", "25%", "50%", "75%"]].round(1)
    acts = pd.crosstab(R.severity, R.action, normalize="index").round(3)
    print(summ); print(acts)
    out = {"by_severity": summ.reset_index().to_dict(orient="records"),
           "actions": {str(k): v for k, v in acts.to_dict(orient="index").items()},
           "n": len(R)}
    json.dump(out, open(os.path.join(T.RES, "fuzzy_results.json"), "w"), indent=1, default=float)

    C = plots.COLORS
    T.savefig(plots.fuzzy_membership(), "fuzzy_membership.png")
    T.savefig(plots.fuzzy_surface(), "fuzzy_surface.png")
    ex = advise(val.iloc[int(np.argmax((R.severity == 1).values))][FEATURE_NAMES].values.astype(float),
                P[int(np.argmax((R.severity == 1).values))], cal)
    T.savefig(plots.fuzzy_inference(ex, ex["urgency"]), "fuzzy_inference_example.png")
    # urgency vs true severity
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    labs = ["Healthy", "Severity 1\n(early)", "Severity 2", "Severity 3\n(severe)"]
    data = [R.u[R.severity == k].values for k in range(4)]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
    for p_, col in zip(bp["boxes"], [C[0], C[3], "#f4a261", C[1]]):
        p_.set_facecolor(col); p_.set_alpha(0.8)
    for k, d in enumerate(data, 1):
        ax.scatter(np.random.default_rng(k).normal(k, 0.07, len(d)), d, s=6, color="k", alpha=0.35, zorder=3)
    for y, t in [(25, "Watch"), (50, "Plan"), (75, "Stop")]:
        ax.axhline(y, color="grey", ls=":", lw=1); ax.text(4.42, y + 1, t, fontsize=8, color="grey")
    ax.set_xticks(range(1, 5)); ax.set_xticklabels(labs); ax.set_ylabel("urgency u (0–100)")
    ax.set_title("Fuzzy maintenance urgency vs true fault severity (validation set)")
    fig.tight_layout(); T.savefig(fig, "fuzzy_urgency_by_severity.png")
    print("saved", CALIB_PATH)
