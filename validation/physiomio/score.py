"""Step 3: leave-one-patient-out decoder trained on UNAFFECTED arms, MyoTrace control scores,
markers, reference z-scores and MDC95 (fixed in PREREGISTRATION.md).

Reuses MyoTrace code: train.make_model (decoder), the control-score definition from emg.analysis,
emg.clinical.session_metrics / electrode_groups (markers).
"""
from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from emg.clinical import electrode_groups, session_metrics  # noqa: E402
from train import make_model  # noqa: E402

MOVE_CODES_MAIN = [2, 3, 4]          # fist, wrist flexion, wrist extension


def feature_cols(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c.isdigit()]


def lopo(f: pd.DataFrame, gmap: dict, log=print) -> pd.DataFrame:
    """Per-window probabilities for every patient, from a model trained on the other patients'
    unaffected arms. Returns one row per window with p_intended and correct."""
    f = f[f.gesture.isin(gmap)].copy()
    f["code"] = f.gesture.map(gmap)
    cols = feature_cols(f)
    out = []
    pats = sorted(f.patient.unique(), key=lambda s: int(s.replace("patient", "")))
    for i, p in enumerate(pats):
        tr = f[(f.arm == "healthy") & (f.patient != p)]
        model = make_model().fit(tr[cols].to_numpy(), tr.code.to_numpy())
        te = f[f.patient == p]
        out.append(_score_windows(model, te, cols))
        if i % 12 == 0:
            log(f"    LOPO fold {i + 1}/{len(pats)}")
    return pd.concat(out, ignore_index=True)


def _score_windows(model, te, cols):
    proba = model.predict_proba(te[cols].to_numpy())
    classes = list(model.classes_)
    k = te.code.map(classes.index).to_numpy()
    d = te[["patient", "arm", "rec", "day", "gesture", "code", "rating_sum", "rating_sum3"]].copy()
    d["p_intended"] = proba[np.arange(len(te)), k]
    d["correct"] = (np.asarray(classes)[proba.argmax(1)] == te.code.to_numpy())
    return d


def apply_fixed(model, f: pd.DataFrame, gmap: dict) -> pd.DataFrame:
    """Score every window with one fixed model (S3: the UCI-trained MyoTrace model)."""
    f = f[f.gesture.isin(gmap)].copy()
    f["code"] = f.gesture.map(gmap)
    return _score_windows(model, f, feature_cols(f))


def uci_model():
    return joblib.load(os.path.join(ROOT, "models", "rf_loso.joblib"))


def sessions(w: pd.DataFrame, move_codes) -> pd.DataFrame:
    """Recording-level control scores -> session level (patient, arm, day).
    MCI = mean control score (x100) over the movement gestures."""
    mv = w[w.code.isin(move_codes)]
    g = mv.groupby(["patient", "arm", "rec", "day", "gesture"]).p_intended.mean().mul(100)
    rec = g.groupby(["patient", "arm", "rec", "day"]).mean().rename("mci").reset_index()
    acc = w.groupby(["patient", "arm", "rec", "day"]).correct.mean().rename("acc").reset_index()
    rs = w.groupby(["patient", "arm", "rec", "day"])[["rating_sum", "rating_sum3"]].first().reset_index()
    rec = rec.merge(acc).merge(rs)
    s = rec.groupby(["patient", "arm", "day"]).agg(mci=("mci", "mean"), acc=("acc", "mean"),
                                                   rating=("rating_sum", "mean"), rating3=("rating_sum3", "mean"),
                                                   n_rec=("rec", "size")).reset_index()
    return rec, s


def patient_table(rec: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: first and last affected session, unaffected arm, z-score vs others."""
    imp = s[s.arm == "impaired"].sort_values(["patient", "day"])
    first, last = imp.groupby("patient").first(), imp.groupby("patient").last()
    nses = imp.groupby("patient").size()
    hea = rec[rec.arm == "healthy"].groupby("patient").agg(mci_unaff=("mci", "mean"), acc_unaff=("acc", "mean"))
    t = pd.DataFrame({
        "mci": first.mci, "acc": first.acc, "rating": first.rating, "rating3": first.rating3,
        "day_first": first.day, "n_sessions": nses,
        "mci_last": last.mci, "rating_last": last.rating, "day_last": last.day,
    }).join(hea)
    t["asym"] = t.mci / t.mci_unaff
    t["d_mci"] = t.mci_last - t.mci
    t["d_rating"] = t.rating_last - t.rating
    # z vs the other patients' unaffected-arm MCI (leave-one-out reference)
    u = t.mci_unaff
    t["z"] = [(t.mci[p] - u.drop(p).mean()) / u.drop(p).std(ddof=1) for p in t.index]
    return t


def mdc95(rec: pd.DataFrame) -> dict:
    """Same-day test-retest on the unaffected arm: MDC95 = 1.96*sqrt(2)*SEM, SEM = SD(diff)/sqrt(2)."""
    h = rec[rec.arm == "healthy"].pivot_table(index="patient", columns="rec", values="mci")
    h = h.dropna()
    diff = h[2] - h[1]
    sem = diff.std(ddof=1) / np.sqrt(2)
    return {"n": int(len(h)), "sd_diff": float(diff.std(ddof=1)), "sem": float(sem),
            "mdc95": float(1.96 * np.sqrt(2) * sem)}


# ------------------------------------------------------------------ markers
def _templates(f8, patients):
    cols = feature_cols(f8)[:8]                         # RMS ch1..ch8
    h = f8[(f8.arm == "healthy") & f8.patient.isin(patients)]
    tpl = {}
    for code, g in ((3, "WristVolarFlexion"), (4, "WristDorsiFlexion")):
        v = h[h.gesture == g].groupby("patient")[cols].mean().to_numpy()
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        tpl[code] = v.mean(0)
    return tpl


_DUMMY = pd.DataFrame({**{f"ch{i}": [0.0, 0.0] for i in range(1, 9)}, "time": [0.0, 1.0], "class": [0, 0]})


def markers(f8: pd.DataFrame, gmap: dict) -> pd.DataFrame:
    """emg.clinical.session_metrics on each patient's first affected-arm session (8-ch emulation).
    The session's recordings are the repeated attempts. Electrode groups from the OTHER patients'
    unaffected-arm templates."""
    f = f8[f8.gesture.isin(gmap)].copy()
    f["code"] = f.gesture.map(gmap)
    cols = feature_cols(f)
    pats = sorted(f.patient.unique())
    rows = []
    for p in pats:
        groups = electrode_groups(_templates(f8, [q for q in pats if q != p]))
        imp = f[(f.patient == p) & (f.arm == "impaired")]
        day = imp.day.min()
        ses = imp[imp.day == day]
        w = {"X": ses[cols].to_numpy(), "y": ses.code.to_numpy(), "attempt": ses.rec.to_numpy()}
        m = session_metrics(_DUMMY, w, groups)
        rows.append({"patient": p,
                     "cci": np.mean([m["cci_flexion"], m["cci_extension"]]) if "cci_flexion" in m else np.nan,
                     "n_synergies": m.get("n_synergies", np.nan),
                     "isolation": m.get("isolation", np.nan),
                     "consistency": m.get("consistency", np.nan),
                     "n_rec_first": int(ses.rec.nunique()),
                     "flexor": groups["flexor"], "extensor": groups["extensor"]})
    return pd.DataFrame(rows).set_index("patient")
