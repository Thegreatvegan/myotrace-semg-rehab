"""FastAPI backend: session reports, progress, and real-time WebSocket playback."""
from __future__ import annotations

import asyncio
import io
import json
import os
import uuid
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from emg.analysis import MODELS, analyze, compare_sessions, load_norms
from emg.core import CLASSES, GESTURES, HOP_MS, N_CH, ROOT, read_recording, subject_files, window_features

app = FastAPI(title="MyoTrace - EMG rehabilitation analytics")
MODEL = joblib.load(os.path.join(MODELS, "rf_loso.joblib"))  # trained on 30 subjects only
NORMS = load_norms()
with open(os.path.join(MODELS, "metrics.json")) as f:
    METRICS = json.load(f)
HELDOUT = METRICS["heldout_subjects"]
UPLOADS: dict[str, list[pd.DataFrame]] = {}


def sessions(pid: str) -> list[pd.DataFrame]:
    if pid in UPLOADS:
        return UPLOADS[pid]
    if pid.startswith("S") and pid[1:].isdigit() and int(pid[1:]) in HELDOUT:
        return _subject(int(pid[1:]))
    raise HTTPException(404, "Unknown patient (demo patients are restricted to subjects held out of training)")


@lru_cache(maxsize=16)
def _subject(s: int):
    return [read_recording(f) for f in subject_files(s)]


@lru_cache(maxsize=64)
def _report(pid: str, series: int):
    dfs = sessions(pid)
    if not 1 <= series <= len(dfs):
        raise HTTPException(404, "No such session")
    return analyze(dfs[series - 1], MODEL, NORMS)


@app.get("/api/meta")
def meta():
    keep = ("model", "features", "heldout_subjects", "train_subjects", "feature_importance", "generalization_gap")
    m = {k: METRICS[k] for k in keep}
    for k in ("random_split", "subject_heldout"):
        m[k] = {kk: v for kk, v in METRICS[k].items() if kk != "per_class"}
        m[k]["per_class_f1"] = {n: METRICS[k]["per_class"][n]["f1-score"] for n in GESTURES.values()}
    m["gestures"] = GESTURES
    m["patients"] = [{"id": f"S{s:02d}", "label": f"Patient S{s:02d} (UCI subject {s}, unseen by model)", "sessions": 2} for s in HELDOUT]
    m["norms"] = {c: {k: v for k, v in n.items() if k != "values"} for c, n in NORMS["control_score"].items()}
    m["templates"] = NORMS["synergy_template"]
    cal_path = os.path.join(MODELS, "calibration.json")
    m["calibration"] = json.load(open(cal_path)) if os.path.exists(cal_path) else None
    return m


@app.get("/api/report/{pid}/{series}")
def report(pid: str, series: int):
    if pid in UPLOADS:  # uploads are not cached by id collision risk
        return analyze(UPLOADS[pid][series - 1], MODEL, NORMS)
    return _report(pid, series)


@app.get("/api/progress/{pid}")
def progress(pid: str):
    dfs = sessions(pid)
    if len(dfs) < 2:
        raise HTTPException(400, "Progress needs two sessions - upload two files")
    r1, r2 = report(pid, 1), report(pid, 2)
    if r1.get("mode") != "scored" or r2.get("mode") != "scored":
        raise HTTPException(400, "Both sessions need gesture labels for progress tracking")
    return compare_sessions(r1, r2, dfs[0], dfs[1], MODEL)


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    dfs = []
    for f in files[:2]:
        try:
            dfs.append(read_recording(io.BytesIO(await f.read())))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"{f.filename}: {e}")
    pid = "U" + uuid.uuid4().hex[:8]
    UPLOADS[pid] = dfs
    return {"id": pid, "sessions": len(dfs), "names": [f.filename for f in files[:2]]}


@app.websocket("/ws/stream/{pid}/{series}")
async def stream(ws: WebSocket, pid: str, series: int, speed: float = 1.0):
    await ws.accept()
    try:
        df = sessions(pid)[series - 1]
    except Exception:  # noqa: BLE001
        await ws.close(code=4404)
        return
    w = window_features(df, keep_unlabeled=True)
    proba = MODEL.predict_proba(w["X"])
    cls = MODEL.classes_
    t = df["time"].to_numpy(float)
    x = df[[f"ch{i}" for i in range(1, N_CH + 1)]].to_numpy(float) * 1e5
    speed = float(min(max(speed, 0.25), 8))
    await ws.send_json({"type": "start", "n": int(len(proba)), "duration_s": float((t[-1] - t[0]) / 1000)})
    try:
        for i in range(len(proba)):
            t0 = w["t"][i] + 100  # newest 100 ms hop of this window
            a, b = np.searchsorted(t, [t0, t0 + HOP_MS])
            raw = x[a:b:4].T.round(3).tolist()  # 250 Hz display decimation
            p = proba[i]
            true = int(w["y"][i])
            await ws.send_json({
                "type": "win", "i": i, "t": float(w["t"][i] / 1000),
                "raw": raw,
                "pred": int(cls[p.argmax()]), "conf": float(p.max()),
                "proba": {int(c): float(v) for c, v in zip(cls, p)},
                "true": true if true in GESTURES else 0,
                "rms": (w["X"][i, :8] * 1e6).round(2).tolist(),
            })
            await asyncio.sleep(HOP_MS / 1000 / speed)
        await ws.send_json({"type": "end"})
    except WebSocketDisconnect:
        pass


WEB = os.path.join(ROOT, "web")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/figures/{name}")
def figure(name: str):
    path = os.path.join(MODELS, os.path.basename(name))
    if not name.endswith(".png") or not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))
