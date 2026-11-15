"""Per-patient calibration experiment for cross-subject accuracy.

Protocol (no tuning on evaluation windows):
  For every recording series, the FIRST attempt of each gesture (including the first rest
  attempt) is the patient's calibration block, like a 2-minute calibration at the start of a
  clinic visit. Evaluation uses only the SECOND attempts of the 6 held-out subjects.

Variants, all evaluated on the same held-out evaluation windows:
  baseline     paper pipeline, trained on 30 subjects
  rest_z       each series' features z-scored per feature against that series' first rest attempt
  rest_logz    as rest_z, but on log features (EMG amplitude is ~log-normal)
  +finetune    retrain the RF with the patient's calibration windows added (weight 5)
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from emg.core import CLASSES, FEATURE_NAMES, ROOT, build_dataset
from train import SEED, make_model

OUT = os.path.join(ROOT, "models")
CACHE = os.path.join(ROOT, "data", "features.pkl")


def calib_mask(df):
    """True for windows in the first attempt of each gesture within each (subject, series)."""
    first = df.groupby(["subject", "series", "y"])["attempt"].transform("min")
    return (df["attempt"] == first).to_numpy()


def rest_normalize(X, rest_X, log=False):
    """Z-score features against a rest baseline (per channel and feature)."""
    if log:
        X, rest_X = np.log(X + 1e-7), np.log(rest_X + 1e-7)
    mu = rest_X.mean(0)
    sd = rest_X.std(0)
    sd = np.maximum(sd, 0.1 * np.abs(mu).mean() + 1e-9) if not log else np.maximum(sd, 0.05)
    return (X - mu) / sd


def normalize_frame(df, X, cal, log):
    Z = np.empty_like(X)
    for (s, k), idx in df.groupby(["subject", "series"]).indices.items():
        rest = idx[(df["y"].to_numpy()[idx] == 1) & cal[idx]]
        Z[idx] = rest_normalize(X[idx], X[rest], log)
    return Z


def run(df=None, heldout=None):
    import pandas as pd
    if df is None:
        if os.path.exists(CACHE):
            df = pd.read_pickle(CACHE)
        else:
            df = build_dataset()
            df.to_pickle(CACHE)
    if heldout is None:
        heldout = json.load(open(os.path.join(OUT, "metrics.json")))["heldout_subjects"]
    X0 = df[FEATURE_NAMES].to_numpy()
    y = df["y"].to_numpy()
    g = df["subject"].to_numpy()
    cal = calib_mask(df)
    te = np.isin(g, heldout)
    ev = te & ~cal  # evaluation windows: held-out subjects, second attempts only

    results = {}
    for name, X in (("baseline", X0),
                    ("rest_z", normalize_frame(df, X0, cal, False)),
                    ("rest_logz", normalize_frame(df, X0, cal, True))):
        m = make_model().fit(X[~te], y[~te])
        p = m.predict(X[ev])
        results[name] = dict(accuracy=accuracy_score(y[ev], p), macro_f1=f1_score(y[ev], p, average="macro"))
        # fine-tune: per patient, add their calibration windows (weight 5) and retrain
        preds = np.empty(ev.sum(), dtype=int)
        ev_idx = np.flatnonzero(ev)
        for s in heldout:
            add = te & cal & (g == s)
            tr = (~te) | add
            w = np.where(add[tr], 5.0, 1.0)
            mf = make_model()
            mf.fit(X[tr], y[tr], randomforestclassifier__sample_weight=w)
            sel = g[ev_idx] == s
            preds[sel] = mf.predict(X[ev_idx[sel]])
        results[name + "+finetune"] = dict(accuracy=accuracy_score(y[ev], preds), macro_f1=f1_score(y[ev], preds, average="macro"))
        print(f"{name:<22} acc {results[name]['accuracy']:.4f}   +finetune acc {results[name + '+finetune']['accuracy']:.4f}")
    results["_protocol"] = dict(n_eval_windows=int(ev.sum()), heldout=heldout,
                                note="Evaluated on 2nd attempts of held-out subjects; 1st attempts are calibration only.")
    return results


if __name__ == "__main__":
    res = run()
    with open(os.path.join(OUT, "calibration.json"), "w") as f:
        json.dump(res, f, indent=1)
