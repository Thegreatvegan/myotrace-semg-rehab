"""Clinical session analysis on top of the RF decoder.

Control score  : mean RF probability of the *intended* gesture over an attempt's windows (0-100).
Normative z    : patient score vs. out-of-fold scores of the 30-subject reference cohort.
Synergy sim.   : cosine similarity of the patient's 8-channel RMS activation pattern to the
                 cohort template for that gesture (muscle-synergy / co-activation fidelity).
Fatigue        : RMS amplitude decline and median-frequency (MDF) downshift across repeated
                 attempts of the same gesture (spectral compression; Merletti & Parker 2004).
"""
from __future__ import annotations

import base64
import io
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import confusion_matrix

from .core import CLASSES, GESTURES, ROOT, window_features

MODELS = os.path.join(ROOT, "models")
RMS_DROP = 0.15   # >=15 % amplitude loss between first and last attempt
MDF_DROP = 0.08   # >=8 % median-frequency downshift


def load_norms():
    with open(os.path.join(MODELS, "norms.json")) as f:
        n = json.load(f)
    by_class = ("control_score", "synergy_template", "synergy_sd", "mdc")
    return {k: ({int(c): v for c, v in d.items()} if k in by_class else d) for k, d in n.items()}


def _boot_ci(v, n=500, seed=0):
    """95 % bootstrap CI of the mean over windows."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float(v.mean()), float(v.mean())]
    b = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def physiology(df, w, norms) -> list:
    """Patient physiological markers with reference mean/SD and z-scores."""
    from .clinical import MARKERS, session_metrics
    if "electrode_groups" not in norms or "physiology" not in norms:
        return []
    m = session_metrics(df, w, norms["electrode_groups"])
    out = []
    for key, label, unit, worse, meaning in MARKERS:
        ref = norms["physiology"].get(key)
        if ref is None or m.get(key) is None:
            continue
        z = (m[key] - ref["mean"]) / max(ref["sd"], 1e-9)
        bad = z > 1.5 if worse == "higher" else z < -1.5
        out.append(dict(key=key, label=label, unit=unit, value=float(m[key]), ref_mean=ref["mean"], ref_sd=ref["sd"],
                        n_ref=ref["n"], z=float(z), worse=worse, meaning=meaning, abnormal=bool(bad)))
    return out


def _cm_png(cm) -> str:
    labels = [GESTURES[c] for c in CLASSES]
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=120)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), labels, rotation=40, ha="right", fontsize=7, color="#1b2430")
    ax.set_yticks(range(6), labels, fontsize=7, color="#1b2430")
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cmn[i, j] > 0.55 else "#1b2430")
    ax.set_xlabel("Decoded gesture", fontsize=8, color="#1b2430")
    ax.set_ylabel("Instructed gesture", fontsize=8, color="#1b2430")
    fig.tight_layout()
    buf = io.BytesIO()
    for sp in ax.spines.values():
        sp.set_color("#8a94a1")
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(df, model, norms, w=None, proba=None, with_physiology=True) -> dict:
    """Full session analysis. `w` / `proba` can be passed in when the caller already computed them
    (the staged /ws/analyze pipeline does this so each stage runs exactly once)."""
    if w is None:
        w = window_features(df)
    if len(w["y"]) == 0:
        return decode_only(df, model)
    if proba is None:
        proba = model.predict_proba(w["X"])
    cls = model.classes_
    pred = cls[proba.argmax(1)]
    y = w["y"]
    intended_p = proba[np.arange(len(y)), np.searchsorted(cls, y)] * 100
    rms = w["X"][:, :8]

    attempts = []
    for a in np.unique(w["attempt"]):
        m = w["attempt"] == a
        c = int(y[m][0])
        mean_p = proba[m].mean(0)
        pattern = rms[m].mean(0)
        unit = pattern / max(np.linalg.norm(pattern), 1e-12)
        attempts.append(dict(
            gesture=c,
            t_start=float(w["t"][m].min() / 1000), t_end=float((w["t"][m].max() + 200) / 1000),
            n_windows=int(m.sum()),
            control_score=float(intended_p[m].mean()),
            ci95=_boot_ci(intended_p[m]),
            window_scores=[round(float(v), 1) for v in intended_p[m]],
            decoded=int(cls[mean_p.argmax()]),
            window_accuracy=float((pred[m] == c).mean()),
            rms=float(pattern.mean() * 1e6),  # microvolt-scale units (raw x1e6)
            mdf=float(w["mdf"][m].mean()),
            channel_rms=(pattern * 1e6).tolist(),
            synergy=float(np.dot(unit, norms["synergy_template"][c])),
        ))
    attempts.sort(key=lambda r: r["t_start"])
    for i, at in enumerate(attempts):
        at["index"] = i + 1

    gestures = []
    for c in CLASSES:
        A = [a for a in attempts if a["gesture"] == c]
        if not A:
            continue
        sc = intended_p[y == c]
        ref = norms["control_score"][c]
        score = float(sc.mean())
        z = (score - ref["mean"]) / max(ref["sd"], 1e-6)
        pct = float(stats.percentileofscore(ref["values"], score))
        rms_chg = (A[-1]["rms"] - A[0]["rms"]) / max(A[0]["rms"], 1e-9) if len(A) > 1 else 0.0
        mdf_chg = (A[-1]["mdf"] - A[0]["mdf"]) / max(A[0]["mdf"], 1e-9) if len(A) > 1 else 0.0
        reasons = []
        if c == 1:  # rest has no voluntary contraction, so fatigue indices are undefined
            rms_chg = mdf_chg = 0.0
        if rms_chg <= -RMS_DROP:
            reasons.append(f"RMS amplitude fell {-rms_chg * 100:.0f}% across attempts")
        if mdf_chg <= -MDF_DROP:
            reasons.append(f"median frequency shifted down {-mdf_chg * 100:.0f}%")
        gestures.append(dict(
            gesture=c, name=GESTURES[c], n_attempts=len(A),
            control_score=score,
            ci95=_boot_ci(sc),
            n_windows=int(len(sc)),
            attempt_scores=[a["control_score"] for a in A],
            norm_mean=ref["mean"], norm_sd=ref["sd"], z=float(z), percentile=pct,
            synergy=float(np.mean([a["synergy"] for a in A])),
            rms_change=float(rms_chg), mdf_change=float(mdf_chg),
            fatigue=bool(reasons), fatigue_reasons=reasons,
            decoded_as=GESTURES[int(cls[proba[y == c].mean(0).argmax()])],
        ))

    cm = confusion_matrix(y, pred, labels=CLASSES)
    overall = float(np.mean([g["control_score"] for g in gestures]))
    flags = []
    for g in gestures:
        if g["z"] < -2:
            flags.append(f"{g['name']}: control score {g['control_score']:.0f} is {abs(g['z']):.1f} SD below the reference cohort (often decoded as {g['decoded_as']}).")
        elif g["z"] < -1:
            flags.append(f"{g['name']}: below the reference range (z = {g['z']:.1f}).")
        if g["gesture"] != 1 and g["synergy"] < 0.85:  # rest = baseline noise, no synergy
            flags.append(f"{g['name']}: atypical muscle-activation pattern (synergy similarity {g['synergy']:.2f}).")
        if g["fatigue"]:
            flags.append(f"{g['name']}: possible fatigue; " + "; ".join(g["fatigue_reasons"]) + ".")
    # most frequent confusions -> clinically interpretable substitution patterns
    off = cm.copy().astype(float)
    np.fill_diagonal(off, 0)
    rows = cm.sum(1, keepdims=True).clip(min=1)
    subs = []
    for i, j in zip(*np.unravel_index(np.argsort(-(off / rows), axis=None)[:3], off.shape)):
        if off[i, j] / rows[i, 0] >= 0.1:
            subs.append(dict(instructed=GESTURES[CLASSES[i]], decoded=GESTURES[CLASSES[j]], rate=float(off[i, j] / rows[i, 0])))

    report = dict(
        mode="scored",
        duration_s=float((df["time"].iloc[-1] - df["time"].iloc[0]) / 1000),
        n_windows=int(len(y)),
        window_accuracy=float((pred == y).mean()),
        overall_score=overall,
        gestures=gestures,
        attempts=attempts,
        confusion_matrix=cm.tolist(),
        substitutions=subs,
        flags=flags,
        physiology=[],
    )
    if with_physiology:
        add_physiology(report, df, w, norms)
    return report


def add_physiology(report, df, w, norms):
    """Compute the physiological markers and append flags for those outside the reference range."""
    phys = physiology(df, w, norms)
    report["physiology"] = phys
    for p in phys:
        if p["abnormal"]:
            report["flags"].append(f"{p['label']}: {p['value']:.2f} vs. reference {p['ref_mean']:.2f} ± {p['ref_sd']:.2f} "
                                   f"(z = {p['z']:+.1f}). {p['meaning']}.")
    return report


def decode_only(df, model) -> dict:
    """Unlabelled upload: no instructed gestures, so only report what was decoded."""
    w = window_features(df, keep_unlabeled=True)
    proba = model.predict_proba(w["X"])
    pred = model.classes_[proba.argmax(1)]
    counts = {GESTURES[int(c)]: int((pred == c).sum()) for c in CLASSES}
    return dict(mode="decode_only", n_windows=int(len(pred)), decoded_counts=counts,
                mean_confidence=float(proba.max(1).mean() * 100),
                flags=["No 'class' labels in this file: control scores need the instructed gesture, so only decoding is shown."])


def compare_sessions(r1: dict, r2: dict, df1, df2, model, norms=None) -> dict:
    """Session 1 vs session 2: per-gesture change with 95 % CIs, Mann-Whitney U, Cliff's delta, and the
    minimal detectable change (MDC95) from the reference cohort's test-retest data. A change is called
    real only if |delta| > MDC95 and p < 0.05."""
    out = []
    w1, w2 = window_features(df1), window_features(df2)
    p1, p2 = model.predict_proba(w1["X"]), model.predict_proba(w2["X"])
    cls = model.classes_
    for c in CLASSES:
        a = p1[w1["y"] == c][:, np.searchsorted(cls, c)] * 100
        b = p2[w2["y"] == c][:, np.searchsorted(cls, c)] * 100
        if len(a) < 3 or len(b) < 3:
            continue
        u, p = stats.mannwhitneyu(b, a, alternative="two-sided")
        cliff = 2 * u / (len(a) * len(b)) - 1
        mag = "negligible" if abs(cliff) < 0.147 else "small" if abs(cliff) < 0.33 else "medium" if abs(cliff) < 0.474 else "large"
        delta = float(b.mean() - a.mean())
        mdc = (norms or {}).get("mdc", {}).get(c, {}).get("mdc95")
        real = bool(mdc is not None and abs(delta) > mdc and p < 0.05)
        out.append(dict(gesture=c, name=GESTURES[c], s1=float(a.mean()), s2=float(b.mean()),
                        s1_ci=_boot_ci(a), s2_ci=_boot_ci(b, seed=1), n1=int(len(a)), n2=int(len(b)),
                        delta=delta, p=float(p), cliffs_delta=float(cliff), magnitude=mag,
                        mdc95=mdc, real_change=real))
    return dict(gestures=out, overall_s1=r1.get("overall_score"), overall_s2=r2.get("overall_score"),
                n_real=sum(g["real_change"] for g in out), n_moves=len(out),
                mdc_n=next(iter((norms or {}).get("mdc", {}).values()), {}).get("n"))
