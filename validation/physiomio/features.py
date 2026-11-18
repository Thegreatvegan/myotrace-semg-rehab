"""Step 2: PhysioMio recordings -> MyoTrace window features (fixed in PREREGISTRATION.md).

Every recording is split into its 16 gesture segments. Right arms are mirrored to the left-arm layout
(column c -> 17 - c), the channels for each configuration are selected, and MyoTrace's own
`emg.core.window_features` is run on each segment (200 ms windows, 100 ms hop, RMS/WL/ZCR).

  main8  row 2, columns 1,3,...,15 (channels 17,19,...,31), resampled 2048 -> 200 Hz (MYO emulation)
  all64  all 64 channels at 2048 Hz (sensitivity S1)

Output: one parquet per configuration in <PHYSIOMIO_DIR>/cache (kept outside the repo; DUA).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from emg.core import window_features  # noqa: E402

DATA = os.environ.get("PHYSIOMIO_DIR", os.path.expanduser("~/data/physiomio"))
CACHE = os.path.join(DATA, "cache")
FS = 2048

GESTURES = ["Rest", "MassFlexion", "HookGrasp", "ThumbAdduction", "PinchGrasp", "PinchGraspMiddle",
            "PinchGraspRing", "PinchGraspPinkie", "DiameterGrasp", "SphereGrasp", "MassAdduction",
            "MassExtension", "WristVolarFlexion", "WristDorsiFlexion", "ForearmPronation", "ForearmSupination"]
# main analysis: MyoTrace classes 1-4
MAIN = {"Rest": 1, "MassFlexion": 2, "WristVolarFlexion": 3, "WristDorsiFlexion": 4}
# sensitivity S2: all unresisted gestures
UNRESISTED = {"Rest": 1, "MassFlexion": 2, "WristVolarFlexion": 3, "WristDorsiFlexion": 4,
              "MassAdduction": 5, "MassExtension": 6, "ForearmPronation": 7, "ForearmSupination": 8}
MIN_WINDOWS = 5


def ch(row: int, col: int) -> int:
    """1-based PhysioMio channel number for electrode row (1-4) and column (1-16)."""
    return (row - 1) * 16 + col


def mirror_index(side: str) -> np.ndarray:
    """0-based column permutation mapping a recording to the left-arm layout."""
    idx = np.arange(64)
    if side == "r":
        r, c = idx // 16, idx % 16 + 1
        idx = r * 16 + (17 - c) - 1
    return idx


CONFIGS = {
    "main8": dict(channels=[ch(2, c) for c in range(1, 16, 2)], fs=200),
    "all64": dict(channels=list(range(1, 65)), fs=FS),
}


def metadata() -> pd.DataFrame:
    m = pd.read_csv(os.path.join(DATA, "data", "metadata.csv"))
    m["arm"] = m.arm_type.str.replace("_arm", "")
    opp = {"l": "r", "r": "l"}
    m["side"] = np.where(m.arm == "impaired", m.impaired_arm, m.impaired_arm.map(opp))
    return m


def recording_features(path: str, side: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    t = pq.read_table(path).to_pandas()
    raw = t[[f"channel_{i:02d}" for i in range(1, 65)]].to_numpy(float)
    raw = raw[:, mirror_index(side)]                       # now in left-arm layout
    sel = np.array(cfg["channels"]) - 1
    rows, ratings = [], {}
    for g, seg in t.groupby("movement_type", sort=False):
        x = raw[seg.index.to_numpy()][:, sel]
        if cfg["fs"] != FS:
            x = resample_poly(x, 25, 256, axis=0)            # 2048 * 25/256 = 200 Hz
        n = len(x)
        df = pd.DataFrame(x, columns=[f"ch{i}" for i in range(1, x.shape[1] + 1)])
        df["time"] = np.arange(n) * 1000.0 / cfg["fs"]
        df["class"] = 1                                     # one gesture per segment; label set below
        w = window_features(df, n_ch=x.shape[1])
        if len(w["y"]) < MIN_WINDOWS:
            continue
        d = pd.DataFrame(w["X"])
        d["gesture"] = g
        rows.append(d)
        f = seg["fma"].dropna()
        if len(f):
            ratings[g] = int(f.iloc[0])
    return pd.concat(rows, ignore_index=True), ratings


def build(config: str, force: bool = False) -> pd.DataFrame:
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, f"features_{config}.parquet")
    if os.path.exists(out) and not force:
        return pd.read_parquet(out)
    m, cfg, parts = metadata(), CONFIGS[config], []
    for i, r in enumerate(m.itertuples()):
        d, ratings = recording_features(os.path.join(DATA, "data", r.file_path), r.side, cfg)
        d["patient"], d["arm"], d["rec"], d["day"] = r.patient, r.arm, r.recording_index, r.days_after_stroke
        d["rating_sum"] = sum(v for k, v in ratings.items() if k != "Rest")
        d["rating_sum3"] = sum(ratings.get(k, 0) for k in ("MassFlexion", "WristVolarFlexion", "WristDorsiFlexion"))
        d["n_rated"] = sum(1 for k in ratings if k != "Rest")
        parts.append(d)
        if i % 50 == 0:
            print(f"  [{config}] {i}/{len(m)} recordings", flush=True)
    f = pd.concat(parts, ignore_index=True)
    f.columns = [str(c) for c in f.columns]
    f.to_parquet(out)
    return f


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CONFIGS):
        f = build(c, force=True)
        print(c, f.shape, f.groupby("gesture").size().min(), "min windows per gesture")
