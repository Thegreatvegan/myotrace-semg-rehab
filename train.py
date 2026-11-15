"""Train + evaluate the Random Forest exactly as in Tallapragada & Sagare (WJARR 2024).

Two evaluations:
  1. Paper protocol   - random stratified 80/20 split of windows (subjects mixed).
  2. Subject-held-out - train on 30 subjects, test on 6 never-seen subjects
                        (the honest "works on a new patient" number).
Outputs -> models/: rf_split.joblib, rf_loso.joblib, metrics.json, *.png
"""
from __future__ import annotations

import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emg.core import CLASSES, FEATURE_NAMES, GESTURES, ROOT, all_subjects, build_dataset

OUT = os.path.join(ROOT, "models")
SEED = 42
N_HELDOUT = 6
LABELS = [GESTURES[c] for c in CLASSES]


def make_model():
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=100, criterion="gini", random_state=SEED, n_jobs=-1),
    )


def bootstrap_ci(y, p, fn, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = [fn(y[b], p[b]) for b in (rng.choice(idx, len(idx)) for _ in range(n))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def expected_calibration_error(y, proba, classes, bins=10):
    conf = proba.max(1)
    pred = np.asarray(classes)[proba.argmax(1)]
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, curve = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            curve.append([float(conf[m].mean()), float(correct[m].mean()), int(m.sum())])
    return float(ece), curve


def evaluate(name, model, X, y, groups=None, attempts=None):
    proba = model.predict_proba(X)
    classes = model.classes_
    pred = classes[proba.argmax(1)]
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    cm = confusion_matrix(y, pred, labels=CLASSES)
    ece, curve = expected_calibration_error(y, proba, classes)
    res = dict(
        name=name,
        n_windows=int(len(y)),
        accuracy=float(acc),
        accuracy_ci95=bootstrap_ci(y, pred, accuracy_score),
        macro_f1=float(f1),
        macro_f1_ci95=bootstrap_ci(y, pred, lambda a, b: f1_score(a, b, average="macro")),
        confusion_matrix=cm.tolist(),
        per_class=classification_report(y, pred, labels=CLASSES, target_names=LABELS, output_dict=True, zero_division=0),
        ece=ece,
        reliability=curve,
    )
    if groups is not None:
        res["per_subject_accuracy"] = {int(g): float(accuracy_score(y[groups == g], pred[groups == g])) for g in np.unique(groups)}
    if attempts is not None:
        # attempt-level decision: average class probabilities over all windows of one gesture attempt
        a_true, a_pred = [], []
        for key in np.unique(attempts):
            m = attempts == key
            a_true.append(y[m][0])
            a_pred.append(classes[proba[m].mean(0).argmax()])
        res["attempt_accuracy"] = float(accuracy_score(a_true, a_pred))
        res["n_attempts"] = len(a_true)

    print(f"\n=== {name} ===")
    print(f"windows: {len(y)}")
    print(f"accuracy : {acc:.4f}  (95% CI {res['accuracy_ci95'][0]:.4f}-{res['accuracy_ci95'][1]:.4f})")
    print(f"macro F1 : {f1:.4f}  (95% CI {res['macro_f1_ci95'][0]:.4f}-{res['macro_f1_ci95'][1]:.4f})")
    print(f"ECE      : {ece:.4f}")
    if "attempt_accuracy" in res:
        print(f"attempt-level accuracy: {res['attempt_accuracy']:.4f} over {res['n_attempts']} attempts")
    if "per_subject_accuracy" in res:
        print("per held-out subject:", {k: round(v, 3) for k, v in res["per_subject_accuracy"].items()})
    print("confusion matrix (rows=true, cols=pred):", LABELS)
    print(cm)
    plot_cm(cm, f"{name}", os.path.join(OUT, f"cm_{name}.png"))
    return res


def plot_cm(cm, title, path):
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=130)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.55 else "#1b2430")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    subjects = all_subjects()
    print(f"Loading {len(subjects)} subjects and extracting features (200 ms windows, 50% overlap)...")
    df = build_dataset(subjects)
    df.to_pickle(os.path.join(ROOT, "data", "features.pkl"))  # reused by the server for per-patient calibration
    X = df[FEATURE_NAMES].to_numpy()
    y = df["y"].to_numpy()
    g = df["subject"].to_numpy()
    att = (df["subject"].astype(str) + "-" + df["series"].astype(str) + "-" + df["attempt"].astype(str)).to_numpy()
    print(f"{len(df)} windows x {X.shape[1]} features in {time.time() - t0:.1f}s; class counts:",
          df["y"].value_counts().sort_index().to_dict())

    # 1. paper protocol: random 80/20 split
    Xtr, Xte, ytr, yte, atr, ate = train_test_split(X, y, att, test_size=0.2, random_state=SEED, stratify=y)
    m_split = make_model().fit(Xtr, ytr)
    r_split = evaluate("random_80_20", m_split, Xte, yte)

    # 2. subject-held-out: 30 train / 6 unseen test subjects
    rng = np.random.default_rng(SEED)
    heldout = sorted(int(s) for s in rng.choice(subjects, N_HELDOUT, replace=False))
    te = np.isin(g, heldout)
    m_loso = make_model().fit(X[~te], y[~te])
    r_loso = evaluate("subject_heldout", m_loso, X[te], y[te], groups=g[te], attempts=att[te])

    # normative reference cohort: out-of-fold control scores for every training subject
    # (GroupKFold so each subject is scored by a model that never saw them)
    print("\nBuilding normative reference (5-fold GroupKFold over training subjects)...")
    tr_idx = np.flatnonzero(~te)
    oof = np.zeros((len(tr_idx), len(CLASSES)))
    for k, (a, b) in enumerate(GroupKFold(5).split(X[tr_idx], y[tr_idx], g[tr_idx])):
        m = make_model().fit(X[tr_idx[a]], y[tr_idx[a]])
        oof[b] = m.predict_proba(X[tr_idx[b]])
    ytr_, gtr_ = y[tr_idx], g[tr_idx]
    intended = oof[np.arange(len(ytr_)), np.searchsorted(CLASSES, ytr_)] * 100
    str_ = df["series"].to_numpy()[tr_idx]
    norms = {"control_score": {}, "synergy_template": {}, "synergy_sd": {}, "mdc": {}}
    rms = X[:, :8]
    unit = rms / np.linalg.norm(rms, axis=1, keepdims=True).clip(min=1e-12)
    utr = unit[tr_idx]
    for c in CLASSES:
        subs = np.unique(gtr_)
        per_sub = [float(intended[(ytr_ == c) & (gtr_ == s)].mean()) for s in subs]
        norms["control_score"][c] = dict(mean=float(np.mean(per_sub)), sd=float(np.std(per_sub, ddof=1)), values=per_sub)
        tmpl = utr[ytr_ == c].mean(0)
        norms["synergy_template"][c] = (tmpl / np.linalg.norm(tmpl)).tolist()
        # between-subject spread of the activation pattern (for the radar +/-1 SD ring)
        pats = np.array([utr[(ytr_ == c) & (gtr_ == s)].mean(0) for s in subs])
        pats /= np.linalg.norm(pats, axis=1, keepdims=True)
        norms["synergy_sd"][c] = pats.std(0, ddof=1).tolist()
        # test-retest (series 1 vs 2) -> minimal detectable change, MDC95 = 1.96*sqrt(2)*SEM, SEM = SD_diff/sqrt(2)
        diffs = []
        for s in subs:
            a = intended[(ytr_ == c) & (gtr_ == s) & (str_ == 1)]
            b = intended[(ytr_ == c) & (gtr_ == s) & (str_ == 2)]
            if len(a) and len(b):
                diffs.append(b.mean() - a.mean())
        sd_diff = float(np.std(diffs, ddof=1))
        sem = sd_diff / np.sqrt(2)
        norms["mdc"][c] = dict(mdc95=float(1.96 * np.sqrt(2) * sem), sem=float(sem), sd_diff=sd_diff, n=len(diffs),
                               mean_diff=float(np.mean(diffs)))
        print(f"  {GESTURES[c]:<17} normative control score {np.mean(per_sub):5.1f} +/- {np.std(per_sub, ddof=1):4.1f}"
              f"   MDC95 {norms['mdc'][c]['mdc95']:4.1f} pts (n={len(diffs)})")

    # physiological markers for the reference cohort (same code path as for patients)
    print("\nPhysiological markers for the reference cohort...")
    from emg.clinical import MARKERS, electrode_groups, session_metrics
    from emg.core import read_recording, subject_files, window_features
    groups = electrode_groups({c: norms["synergy_template"][c] for c in CLASSES})
    norms["electrode_groups"] = groups
    vals = {k: [] for k, *_ in MARKERS}
    for s in subjects:
        if s in heldout:
            continue
        per = {k: [] for k in vals}
        for fpath in subject_files(s):
            d = read_recording(fpath)
            m = session_metrics(d, window_features(d), groups)
            for k in per:
                if m.get(k) is not None:
                    per[k].append(m[k])
        for k in per:
            if per[k]:
                vals[k].append(float(np.mean(per[k])))
    norms["physiology"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v)) for k, v in vals.items() if len(v) > 2}
    for k, d in norms["physiology"].items():
        print(f"  {k:<14} {d['mean']:8.3f} +/- {d['sd']:.3f}  (n={d['n']})")
    with open(os.path.join(OUT, "norms.json"), "w") as f:
        json.dump(norms, f)

    rf = m_loso.named_steps["randomforestclassifier"]
    importances = dict(zip(FEATURE_NAMES, map(float, rf.feature_importances_)))

    joblib.dump(m_split, os.path.join(OUT, "rf_split.joblib"), compress=3)
    joblib.dump(m_loso, os.path.join(OUT, "rf_loso.joblib"), compress=3)
    meta = dict(
        model="RandomForestClassifier(n_estimators=100, criterion='gini', random_state=42) + StandardScaler",
        features="RMS, WL, ZCR x 8 channels (24); 200 ms windows, 100 ms hop",
        gestures=GESTURES,
        train_subjects=[s for s in subjects if s not in heldout],
        heldout_subjects=heldout,
        random_split=r_split,
        subject_heldout=r_loso,
        feature_importance=importances,
        generalization_gap=r_split["accuracy"] - r_loso["accuracy"],
    )
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("\nPer-patient calibration experiment (2nd attempts of held-out subjects; 1st attempts = calibration)...")
    import calibration
    cal = calibration.run(df, heldout)
    with open(os.path.join(OUT, "calibration.json"), "w") as f:
        json.dump(cal, f, indent=1)
    print(f"\nHeld-out (unseen) subjects: {heldout}")
    print(f"Generalization gap (random split - unseen subjects): {meta['generalization_gap'] * 100:.1f} pts")
    print(f"Saved models + metrics to {OUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
