"""Physiological motor-control markers computed from one recording session.

All markers are computed identically for the patient and for the 30-subject reference cohort
(train.py), so patient values are reported as z-scores against that cohort.

  Co-contraction index (CCI)  Simultaneous activation of the flexor- and extensor-dominant electrode
                              groups during wrist flexion / extension (Falconer & Winter 1985 overlap form:
                              2*min(F,E)/(F+E), amplitudes normalised to the patient's own agonist peak).
                              Electrode groups are inferred from the cohort templates (the MYO armband
                              has no anatomical placement), so this is an electrode-group co-activation index.
  Muscle synergies (NMF)      Number of non-negative synergies needed to explain >= VAF_THR of the
                              8-channel RMS envelope across all movement windows (Clark et al. 2010; Cheung 2012).
  Recruitment / relaxation    UCI labels mark the hold phase and there are no cue timestamps, so cue-to-onset
                              latency is not measurable. Recruitment = 20->80 % rise time of the envelope;
                              relaxation = time from hold end until the envelope stays below 20 % of range.
  Repeat consistency          Cosine similarity of the 8-channel activation pattern between repeats.
  Isolation                   1 - normalised Shannon entropy of the baseline-subtracted channel
                              distribution (1 = one region active, 0 = whole forearm equally active).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import NMF

from .core import N_CH

MOVES = [2, 3, 4, 5, 6]
FLEX, EXT = 3, 4
VAF_THR = 0.95
K_MAX = 6


def electrode_groups(templates: dict) -> dict:
    """Flexor- vs extensor-dominant channels: the 3 channels most specific to each wrist motion."""
    f, e = np.asarray(templates[FLEX]), np.asarray(templates[EXT])
    d = f - e
    order = np.argsort(d)
    return {"flexor": sorted(int(i) for i in order[-3:]), "extensor": sorted(int(i) for i in order[:3])}


def envelope(df, win_ms=50):
    x = np.abs(df[[f"ch{i}" for i in range(1, N_CH + 1)]].to_numpy(float)).mean(1)
    k = max(1, int(win_ms))  # ~1 kHz -> samples ~ ms
    env = np.convolve(x, np.ones(k) / k, mode="same")
    return env, df["time"].to_numpy(float), df["class"].to_numpy(int)


def _first_sustained(mask, n):
    """Index of the first run of >= n consecutive True values, or -1."""
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if v else 0
        if run >= n:
            return i - n + 1
    return -1


REL_THR = 0.2  # activation threshold: baseline + 20 % of the attempt's peak-to-baseline range


def timing(df):
    """Per-attempt recruitment (rise) time and relaxation time, ms.

    The UCI labels mark the *hold* phase: activation starts ~0.8 s before label onset and there are
    no cue timestamps, so a cue-to-onset latency cannot be measured. We report instead:
      onset ("rise")  time for the envelope to climb from 20 % to 80 % of the attempt's range
      relax           time from the end of the hold (label end) until the envelope falls back
                      below 20 % of the range, sustained for 100 ms
    """
    env, t, c = envelope(df)
    change = np.r_[0, np.flatnonzero(np.diff(c)) + 1, len(c)]
    out = {g: {"onset": [], "relax": []} for g in MOVES}
    for s, e in zip(change[:-1], change[1:]):
        g = int(c[s])
        if g not in MOVES:
            continue
        pre = env[np.searchsorted(t, t[s] - 3000):np.searchsorted(t, t[s] - 1500)]
        if len(pre) < 200:
            continue
        base = np.percentile(pre, 10)
        peak = np.percentile(env[s:e], 95)
        if peak <= base * 1.5:
            continue  # no clear activation in this attempt
        lo, hi = base + REL_THR * (peak - base), base + 0.8 * (peak - base)
        a = np.searchsorted(t, t[s] - 2000)
        b = np.searchsorted(t, t[s] + 1000)
        i = _first_sustained(env[a:b] > lo, 30)
        if i >= 0:
            j = np.flatnonzero(env[a + i:b] > hi)
            if len(j):
                out[g]["onset"].append(t[a + i + j[0]] - t[a + i])
        b2 = np.searchsorted(t, t[e - 1] + 2500)
        off = _first_sustained(env[e - 1:b2] < lo, 100)
        if off >= 0:
            out[g]["relax"].append(t[e - 1 + off] - t[e - 1])
    return {g: {k: (float(np.mean(v)) if v else None) for k, v in d.items()} for g, d in out.items()}


def n_synergies(rms):
    X = rms / rms.max(0).clip(min=1e-12)
    vaf = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(1, K_MAX + 1):
            m = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=0)
            W = m.fit_transform(X)
            vaf.append(float(1 - ((X - W @ m.components_) ** 2).sum() / (X ** 2).sum()))
            if vaf[-1] >= VAF_THR:
                break
    n = next((i + 1 for i, v in enumerate(vaf) if v >= VAF_THR), K_MAX)
    return n, vaf


def session_metrics(df, w, groups) -> dict:
    """Markers for one labelled session. `w` = window_features(df) (pure, labelled windows)."""
    y, att = w["y"], w["attempt"]
    rms = w["X"][:, :N_CH]
    rest = rms[y == 1].mean(0) if (y == 1).any() else rms.min(0)
    act = np.clip(rms - rest, 0, None)
    out = {}

    # co-contraction during wrist flexion / extension
    F = act[:, groups["flexor"]].mean(1)
    E = act[:, groups["extensor"]].mean(1)
    if (y == FLEX).any() and (y == EXT).any():
        Fn = F / max(F[y == FLEX].mean(), 1e-12)
        En = E / max(E[y == EXT].mean(), 1e-12)
        cci = 2 * np.minimum(Fn, En) / np.maximum(Fn + En, 1e-12)
        out["cci_flexion"] = float(cci[y == FLEX].mean())
        out["cci_extension"] = float(cci[y == EXT].mean())

    # muscle synergies across all movement windows
    mv = np.isin(y, MOVES)
    if mv.sum() > 20:
        out["n_synergies"], out["vaf_curve"] = n_synergies(rms[mv])

    # onset / relaxation
    tm = timing(df)
    on = [d["onset"] for d in tm.values() if d["onset"] is not None]
    rl = [d["relax"] for d in tm.values() if d["relax"] is not None]
    if on:
        out["onset_ms"] = float(np.mean(on))
    if rl:
        out["relax_ms"] = float(np.mean(rl))
    out["timing_by_gesture"] = {int(g): d for g, d in tm.items()}

    # repeat consistency (pattern similarity between attempts of the same gesture)
    cons = []
    for g in MOVES:
        pats = []
        for a in np.unique(att[y == g]):
            p = rms[(y == g) & (att == a)].mean(0)
            pats.append(p / max(np.linalg.norm(p), 1e-12))
        if len(pats) > 1:
            sims = [float(pats[i] @ pats[j]) for i in range(len(pats)) for j in range(i + 1, len(pats))]
            cons.append(np.mean(sims))
    if cons:
        out["consistency"] = float(np.mean(cons))

    # isolation (spatial selectivity of activation)
    p = act[mv] / act[mv].sum(1, keepdims=True).clip(min=1e-12)
    H = -(p * np.log(p.clip(min=1e-12))).sum(1) / np.log(N_CH)
    out["isolation"] = float((1 - H).mean())
    return out


# what each marker means clinically, and which direction is worse
MARKERS = [
    ("cci_flexion", "Co-contraction, wrist flexion", "index (0–1)", "higher", "Flexor and extensor groups firing together"),
    ("cci_extension", "Co-contraction, wrist extension", "index (0–1)", "higher", "Flexor and extensor groups firing together"),
    ("n_synergies", "Independent muscle synergies", "count (NMF)", "lower", "Fewer synergies = merged, less independent control"),
    ("onset_ms", "Recruitment (rise) time", "ms, 20→80 % of peak", "higher", "Slow recruitment suggests a motor-planning or drive problem"),
    ("relax_ms", "Relaxation time after hold", "ms", "higher", "Slow relaxation suggests spasticity"),
    ("consistency", "Repeat consistency", "cosine (0–1)", "lower", "Low = unstable pattern from attempt to attempt"),
    ("isolation", "Activation isolation", "index (0–1)", "lower", "Low = the whole forearm lights up together"),
]
