"""FastAPI backend: session reports, progress, and real-time WebSocket playback."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import time
import uuid
from collections import OrderedDict
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from emg.analysis import MODELS, add_physiology, analyze, compare_sessions, load_norms
from emg.core import (CLASSES, FEATURE_NAMES, GESTURES, HOP_MS, N_CH, ROOT, build_dataset, read_recording,
                      subject_files, window_features)
from train import make_model

log = logging.getLogger("uvicorn.error")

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


REPORTS: dict[tuple[str, int], dict] = {}  # filled by the staged pipeline and the HTTP endpoint


def _report(pid: str, series: int):
    if (pid, series) not in REPORTS:
        dfs = sessions(pid)
        if not 1 <= series <= len(dfs):
            raise HTTPException(404, "No such session")
        REPORTS[(pid, series)] = analyze(dfs[series - 1], MODEL, NORMS)
    return REPORTS[(pid, series)]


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
    m["synergy_sd"] = NORMS.get("synergy_sd", {})
    cal_path = os.path.join(MODELS, "calibration.json")
    m["calibration"] = json.load(open(cal_path)) if os.path.exists(cal_path) else None
    return m


@app.get("/api/report/{pid}/{series}")
def report(pid: str, series: int):
    return _report(pid, series)


def _fmt_pct(v):
    return f"{v * 100:.0f}%"


@app.websocket("/ws/analyze/{pid}/{series}")
async def analyze_live(ws: WebSocket, pid: str, series: int):
    """Run the analysis pipeline stage by stage and narrate each stage with its real results.
    Each stage is held for at least MIN_STEP seconds so the log stays readable."""
    MIN_STEP = 0.38
    await ws.accept()
    try:
        df = sessions(pid)[series - 1]
    except Exception:  # noqa: BLE001
        await ws.send_json({"type": "error", "text": "Unknown patient or session"})
        await ws.close()
        return
    loop = asyncio.get_running_loop()
    steps_total = 11
    done = 0

    async def stage(key, running, fn):
        """Announce a stage, run fn() off the event loop, then report its result text."""
        nonlocal done
        await ws.send_json({"type": "step", "id": key, "status": "running", "text": running, "progress": done / steps_total})
        t0 = loop.time()
        text = await asyncio.to_thread(fn)
        await asyncio.sleep(max(0.0, MIN_STEP - (loop.time() - t0)))
        done += 1
        await ws.send_json({"type": "step", "id": key, "status": "done", "text": text, "progress": done / steps_total})

    S = {}
    try:
        def read():
            t = df["time"].to_numpy(float)
            fs = 1000.0 / float(np.median(np.diff(t)))
            S["labelled"] = bool((df["class"] > 0).any())
            return f"Reading recording: {(t[-1] - t[0]) / 1000:.0f} s, {N_CH} channels, ~{fs / 1000:.0f} kHz"
        await stage("read", "Reading recording…", read)

        def attempts():
            c = df["class"].to_numpy(int)
            runs = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
            labs = c[runs]
            labs = labs[np.isin(labs, CLASSES)]
            if not len(labs):
                return "No instructed-gesture labels found: decoding only"
            return f"Found {len(labs)} movement attempts across {len(set(labs.tolist()))} gestures"
        await stage("attempts", "Locating movement attempts…", attempts)

        def windows():
            S["w"] = window_features(df, keep_unlabeled=not S["labelled"])
            return f"Sliced into {len(S['w']['X'])} windows of 200 ms (50% overlap)"
        await stage("windows", "Slicing into 200 ms windows…", windows)

        def features():
            n, k = S["w"]["X"].shape
            return f"Extracted RMS, waveform length, zero crossings: {k} features × {n} windows"
        await stage("features", "Extracting RMS, waveform length, zero crossings…", features)

        def decode():
            S["proba"] = MODEL.predict_proba(S["w"]["X"])
            conf = S["proba"].max(1).mean()
            return f"Random Forest decoder (100 trees) ran on {len(S['proba'])} windows, mean confidence {_fmt_pct(conf)}"
        await stage("decode", "Running Random Forest decoder (100 trees)…", decode)

        if not S["labelled"]:
            r = analyze(df, MODEL, NORMS)
            for key, txt in (("worst", "No instructed labels: skipping per-gesture checks"), ("reference", "Reference comparison needs labels: skipped"),
                             ("fatigue", "Fatigue check needs labels: skipped"), ("synergy", "Synergy check needs labels: skipped"),
                             ("physio", "Physiological markers need labels: skipped")):
                await stage(key, txt, lambda t=txt: t)
        else:
            cls = MODEL.classes_
            y = S["w"]["y"]
            pred = cls[S["proba"].argmax(1)]
            acc = {c: float((pred[y == c] == c).mean()) for c in CLASSES if (y == c).any()}
            worst = min((c for c in acc if c != 1), key=acc.get)

            def worst_fn():
                m = y == worst
                vals, counts = np.unique(pred[m][pred[m] != worst], return_counts=True)
                base = f"{GESTURES[worst]}: decoded correctly in {_fmt_pct(acc[worst])} of windows"
                if len(vals):
                    j = counts.argmax()
                    return f"{base}; most often decoded as {GESTURES[int(vals[j])].lower()} ({_fmt_pct(counts[j] / m.sum())})"
                return base
            await stage("worst", f"{GESTURES[worst]}: decoded correctly in {_fmt_pct(acc[worst])} of windows. Checking what it looks like instead…", worst_fn)

            def reference():
                S["r"] = analyze(df, MODEL, NORMS, w=S["w"], proba=S["proba"], with_physiology=False)
                below = [g["name"].lower() for g in S["r"]["gestures"] if g["z"] < -1]
                tail = f"{len(below)} below range ({', '.join(below)})" if below else "all movements within range"
                return f"Compared against 30-person healthy reference: {tail}"
            await stage("reference", "Comparing against 30-person healthy reference…", reference)
            r = S["r"]

            def fatigue():
                fl = [g for g in r["gestures"] if g["fatigue"]]
                if not fl:
                    return "Checked for fatigue: no RMS or median-frequency decline on repeat attempts"
                parts = []
                for g in fl:
                    if g["rms_change"] <= -0.15:
                        parts.append(f"{g['name'].lower()} RMS dropped {-g['rms_change'] * 100:.0f}% on the repeat attempt")
                    else:
                        parts.append(f"{g['name'].lower()} median frequency fell {-g['mdf_change'] * 100:.0f}%")
                return "Checked for fatigue: " + "; ".join(parts)
            await stage("fatigue", "Checking for fatigue across repeat attempts…", fatigue)

            def synergy():
                gs = [g for g in r["gestures"] if g["gesture"] != 1]
                low = min(gs, key=lambda g: g["synergy"])
                return (f"Matched muscle-activation patterns to the cohort template: mean similarity "
                        f"{np.mean([g['synergy'] for g in gs]):.2f}, lowest {low['name'].lower()} ({low['synergy']:.2f})")
            await stage("synergy", "Matching muscle-activation patterns to the cohort template…", synergy)

            def physio():
                add_physiology(r, df, S["w"], NORMS)
                P = {p["key"]: p for p in r["physiology"]}
                if not P:
                    return "Physiological markers unavailable (no reference)"
                def v(k, spec, suffix=""):
                    return format(P[k]["value"], spec) + suffix if k in P else "n/a"
                n_out = sum(p["abnormal"] for p in P.values())
                return (f"Physiology: co-contraction {v('cci_flexion', '.2f')} flex / {v('cci_extension', '.2f')} ext, "
                        f"{v('n_synergies', '.0f')} muscle synergies (NMF), rise {v('onset_ms', '.0f', ' ms')}, "
                        f"relaxation {v('relax_ms', '.0f', ' ms')}; {n_out} of {len(P)} markers outside the reference range")
            await stage("physio", "Computing co-contraction, muscle synergies (NMF), recruitment and relaxation…", physio)

        REPORTS[(pid, series)] = r
        await stage("ready", "Assembling report…", lambda: "Report ready")
        await ws.send_json({"type": "report", "report": r})
        await ws.close()
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------- per-patient calibration
# Validated offline in calibration.py (held-out accuracy 74.5% -> 89.0%): retrain the RF on the
# 30 training subjects plus the patient's FIRST attempt of each gesture (weight 5), then score only
# the patient's later attempts. Reports keep using the uncalibrated model so reference z-scores stay
# comparable; calibration results are shown alongside. Models are cached per patient/session.
CAL_WEIGHT = 5.0
CAL_CACHE: "OrderedDict[tuple[str, int], dict]" = OrderedDict()
_TRAIN = None


def _train_set():
    global _TRAIN
    if _TRAIN is None:
        path = os.path.join(ROOT, "data", "features.pkl")
        if os.path.exists(path):
            d = pd.read_pickle(path)
        else:
            d = build_dataset(METRICS["train_subjects"])
            d.to_pickle(path)
        d = d[d["subject"].isin(METRICS["train_subjects"])]
        _TRAIN = (d[FEATURE_NAMES].to_numpy(), d["y"].to_numpy())
    return _TRAIN


def _calibrate(pid: str, series: int) -> dict:
    key = (pid, series)
    if key in CAL_CACHE:
        CAL_CACHE.move_to_end(key)
        return {**CAL_CACHE[key]["result"], "cached": True}
    dfs = sessions(pid)
    if not 1 <= series <= len(dfs):
        raise HTTPException(404, "No such session")
    w = window_features(dfs[series - 1])
    y, att = w["y"], w["attempt"]
    if not len(y):
        raise HTTPException(400, "Calibration needs gesture labels")
    first = {int(c): int(att[y == c].min()) for c in np.unique(y)}
    cal = np.array([att[i] == first[int(y[i])] for i in range(len(y))])
    ev = ~cal
    if ev.sum() == 0:
        raise HTTPException(400, "Calibration needs at least two attempts of a gesture (first = calibration, later = scored)")
    Xtr, ytr = _train_set()
    t0 = time.time()
    m = make_model().fit(np.vstack([Xtr, w["X"][cal]]), np.r_[ytr, y[cal]],
                         randomforestclassifier__sample_weight=np.r_[np.ones(len(ytr)), np.full(cal.sum(), CAL_WEIGHT)])
    fit_s = time.time() - t0
    Xe, ye = w["X"][ev], y[ev]
    pb, pa = MODEL.predict_proba(Xe), m.predict_proba(Xe)
    cls = MODEL.classes_
    db, da = cls[pb.argmax(1)], cls[pa.argmax(1)]
    gestures = []
    for c in CLASSES:
        mk = ye == c
        if not mk.any():
            continue
        j = int(np.searchsorted(cls, c))
        gestures.append(dict(gesture=c, name=GESTURES[c], n_windows=int(mk.sum()),
                             n_attempts=int(len(np.unique(att[ev][mk]))),
                             acc_before=float((db[mk] == c).mean()), acc_after=float((da[mk] == c).mean()),
                             score_before=float(pb[mk, j].mean() * 100), score_after=float(pa[mk, j].mean() * 100)))
    result = dict(pid=pid, series=series, weight=CAL_WEIGHT, fit_seconds=round(fit_s, 1),
                  n_cal_windows=int(cal.sum()), n_cal_attempts=len(first),
                  n_eval_windows=int(ev.sum()), n_eval_attempts=int(len(np.unique(att[ev]))),
                  acc_before=float((db == ye).mean()), acc_after=float((da == ye).mean()),
                  gestures=gestures, cached=False)
    CAL_CACHE[key] = {"result": result, "model": m}
    while len(CAL_CACHE) > 8:
        CAL_CACHE.popitem(last=False)
    return result


@app.get("/api/calibrate/{pid}/{series}")
def calibrate(pid: str, series: int):
    return _calibrate(pid, series)


@app.get("/api/progress/{pid}")
def progress(pid: str):
    dfs = sessions(pid)
    if len(dfs) < 2:
        raise HTTPException(400, "Progress needs two sessions - upload two files")
    r1, r2 = report(pid, 1), report(pid, 2)
    if r1.get("mode") != "scored" or r2.get("mode") != "scored":
        raise HTTPException(400, "Both sessions need gesture labels for progress tracking")
    return compare_sessions(r1, r2, dfs[0], dfs[1], MODEL, NORMS)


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
        await ws.send_json({"type": "error", "text": "Unknown patient or session"})
        await ws.close(code=4404)
        return

    def prepare():
        # heavy work (windowing, FFT features, RF inference) runs off the event loop
        w = window_features(df, keep_unlabeled=True)
        proba = MODEL.predict_proba(w["X"])
        t = df["time"].to_numpy(float)
        x = df[[f"ch{i}" for i in range(1, N_CH + 1)]].to_numpy(float) * 1e5
        return w, proba, MODEL.classes_, t, x

    try:
        w, proba, cls, t, x = await asyncio.to_thread(prepare)
    except WebSocketDisconnect:
        return
    except Exception as e:  # noqa: BLE001
        log.exception("stream setup failed for %s/%s", pid, series)
        try:
            await ws.send_json({"type": "error", "text": f"Playback setup failed: {type(e).__name__}: {e}"})
            await ws.close(code=1011)
        except Exception:  # noqa: BLE001
            pass
        return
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
