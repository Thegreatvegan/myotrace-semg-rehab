"""Core EMG pipeline: loading, windowing, time-domain features, attempt segmentation.

Follows Tallapragada & Sagare, WJARR 2024 24(02):323-332:
  per-channel RMS, waveform length (WL), zero-crossing rate (ZCR) -> 8 ch x 3 = 24 features.
Windows: 200 ms, 50 % overlap (100 ms hop). Signals are ~1 kHz (time column in ms).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw", "EMG_data_for_gestures-master")

N_CH = 8
WIN_MS = 200
HOP_MS = 100
GESTURES = {
    1: "Rest",
    2: "Fist",
    3: "Wrist flexion",
    4: "Wrist extension",
    5: "Radial deviation",
    6: "Ulnar deviation",
}
CLASSES = list(GESTURES)
FEATURE_NAMES = [f"{f}_ch{c}" for f in ("RMS", "WL", "ZCR") for c in range(1, N_CH + 1)]


# ---------------------------------------------------------------- loading
def subject_files(subject: int) -> list[str]:
    files = glob.glob(os.path.join(RAW_DIR, f"{subject:02d}", "*.txt"))
    # series number is the leading digit of the filename ("1_raw_data...", "2_raw_data...")
    return sorted(files, key=lambda p: int(re.match(r"(\d+)_", os.path.basename(p)).group(1)))


def all_subjects() -> list[int]:
    return sorted(int(d) for d in os.listdir(RAW_DIR) if d.isdigit())


def read_recording(path_or_buf) -> pd.DataFrame:
    """Read a UCI-format recording (tab or comma separated) into columns time, ch1..ch8, class."""
    df = pd.read_csv(path_or_buf, sep=None, engine="python")
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {f"channel{i}": f"ch{i}" for i in range(1, N_CH + 1)}
    df = df.rename(columns=rename)
    if "class" not in df.columns:
        df["class"] = 0
    if "time" not in df.columns:
        df["time"] = np.arange(len(df))
    need = ["time"] + [f"ch{i}" for i in range(1, N_CH + 1)] + ["class"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[need].dropna().reset_index(drop=True)


# ---------------------------------------------------------------- windowing
def window_features(df: pd.DataFrame, keep_unlabeled: bool = False, n_ch: int = N_CH) -> dict:
    """Vectorised sliding-window features via cumulative sums.

    Returns dict with X (n,24), y (n,), attempt (n,) run id of contiguous gesture block,
    t (n,) window start in ms, mdf (n,8) median frequency per channel (fatigue marker).
    """
    t = df["time"].to_numpy(dtype=float)
    x = df[[f"ch{i}" for i in range(1, n_ch + 1)]].to_numpy(dtype=float)
    c = df["class"].to_numpy(dtype=int)

    # contiguous runs of the same class -> attempt ids
    change = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    run_id = np.zeros(len(c), dtype=int)
    run_id[change] = 1
    run_id = np.cumsum(run_id) - 1

    starts_t = np.arange(t[0], t[-1] - WIN_MS, HOP_MS)
    s = np.searchsorted(t, starts_t, side="left")
    e = np.searchsorted(t, starts_t + WIN_MS, side="left")
    ok = (e - s) >= 20
    s, e, starts_t = s[ok], e[ok], starts_t[ok]

    def csum(a):
        return np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])

    n = (e - s)[:, None].astype(float)
    sq = csum(x ** 2)
    rms = np.sqrt((sq[e] - sq[s]) / n)
    ad = csum(np.vstack([np.zeros((1, n_ch)), np.abs(np.diff(x, axis=0))]))
    wl = ad[e] - ad[s + 1]  # sum |x_i - x_{i-1}| inside the window
    zc_ind = np.vstack([np.zeros((1, n_ch)), (np.sign(x[1:]) * np.sign(x[:-1]) < 0).astype(float)])
    zc = csum(zc_ind)
    zcr = (zc[e] - zc[s + 1]) / n

    X = np.hstack([rms, wl, zcr])
    # window label: pure windows only (every sample has the same class)
    cs = c[s]
    pure = run_id[s] == run_id[e - 1]
    if keep_unlabeled:  # streaming: every window, labelled by the class at its centre
        mid = (s + e) // 2
        y, attempt = c[mid], np.where(pure, run_id[mid], -1)
        keep = np.ones(len(s), dtype=bool)
    else:
        y, attempt = cs, run_id[s]
        keep = pure & np.isin(cs, CLASSES)
    mdf = median_frequency(x, s[keep], e[keep], t)
    return dict(X=X[keep], y=y[keep], attempt=attempt[keep], t=starts_t[keep], mdf=mdf)


def median_frequency(x, s, e, t) -> np.ndarray:
    """Median power frequency (Hz) per window per channel - classic EMG fatigue index
    (spectral compression toward lower frequencies with fatigue; Merletti & Parker 2004)."""
    if len(s) == 0:
        return np.zeros((0, x.shape[1]))
    fs = 1000.0 / max(np.median(np.diff(t)), 1e-6)
    L = 200
    out = np.zeros((len(s), x.shape[1]))
    freqs = np.fft.rfftfreq(L, 1 / fs)
    for i, (a, b) in enumerate(zip(s, e)):
        seg = x[a:b]
        if len(seg) < L:
            seg = np.vstack([seg, np.zeros((L - len(seg), x.shape[1]))])
        seg = seg[:L] - seg[:L].mean(axis=0)
        p = np.abs(np.fft.rfft(seg * np.hanning(L)[:, None], axis=0)) ** 2
        cp = np.cumsum(p, axis=0)
        half = cp[-1] / 2
        idx = (cp >= half).argmax(axis=0)
        out[i] = freqs[idx]
    return out


def load_subject(subject: int) -> list[dict]:
    """Return feature dicts for each recording series of a subject."""
    out = []
    for k, f in enumerate(subject_files(subject), start=1):
        w = window_features(read_recording(f))
        w["subject"], w["series"] = subject, k
        out.append(w)
    return out


def build_dataset(subjects=None) -> pd.DataFrame:
    rows = []
    for sub in subjects or all_subjects():
        for w in load_subject(sub):
            d = pd.DataFrame(w["X"], columns=FEATURE_NAMES)
            d["y"], d["attempt"], d["subject"], d["series"] = w["y"], w["attempt"], sub, w["series"]
            rows.append(d)
    return pd.concat(rows, ignore_index=True)
