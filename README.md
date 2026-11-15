# MyoTrace: sEMG rehabilitation analytics

A dashboard for stroke and amputee rehab clinicians. Upload a patient's 8-channel surface-EMG session and MyoTrace:

- **decodes** which hand/wrist gesture was attempted in every 200 ms window,
- **scores motor control** per gesture (0–100) and puts each score against a reference cohort (z-score, percentile),
- checks **muscle-synergy fidelity**: the spatial activation pattern across the 8 forearm electrodes compared with the normative template,
- flags **neuromuscular fatigue**: RMS amplitude loss and median-frequency downshift across repeated attempts,
- tracks **progress** between sessions with effect sizes (Cliff's δ),
- **plays the session back live** over a WebSocket: scrolling EMG traces, decoder probabilities and an animated hand.

Built at SacHacks 2026 ("Prescribing Innovation") on top of
**Tallapragada & Sagare, *Multichannel EMG-based gesture recognition… A random forest classifier*, WJARR 2024, 24(02):323–332, [doi:10.30574/wjarr.2024.24.2.3332](https://doi.org/10.30574/wjarr.2024.24.2.3332).**

> Research use only. This is a clinical decision-support prototype, not a diagnostic device.

## Run

```bash
pip install -r requirements.txt
python run.py
```

Open http://localhost:8000. On first run, `run.py` downloads the UCI dataset (~18 MB) and trains (~1 min). After that it starts straight away. Pass `python run.py --retrain` to force retraining, or run `python train.py` on its own to print the metrics.

## Deploy on Render

The repo includes a `render.yaml` blueprint. In Render, choose **New → Blueprint**, connect this GitHub repo and apply it. The build step downloads the dataset and trains the model (`python run.py --prepare`). The start step serves the app with WebSockets on Render's `$PORT`. Vercel is not supported, because its serverless functions can't hold WebSocket connections.

## Model (paper setup, unchanged)

`StandardScaler → RandomForestClassifier(n_estimators=100, criterion="gini", random_state=42)` on 24 features: RMS, waveform length and zero-crossing rate for each of the 8 channels. Windows are 200 ms with 50 % overlap. The data is the UCI *EMG data for gestures* set (MYO armband, 36 subjects), classes 1–6. Class 0 (unmarked) and class 7 (extended palm, not done by all subjects) are dropped.

| Evaluation | Accuracy [95 % CI] | Macro-F1 | ECE |
|---|---|---|---|
| Paper protocol: random 80/20 window split | 95.0 % [94.2–95.8] | 0.950 | 0.106 |
| **6 unseen subjects** (train on 30) | **76.7 % [74.9–78.4]** | 0.767 | 0.036 |
| Unseen subjects, attempt-level (probabilities averaged per attempt) | 78.5 % (144 attempts) | | |

The 18-point gap is the honest cost of generalising to a new person. Montecinos et al. (Sensors 2025) report the same pattern in stroke patients. The dashboard uses the subject-held-out model, and the demo patients are those 6 unseen subjects. Exact numbers are reprinted by `train.py`.

## Clinical metrics

| Metric | Definition |
|---|---|
| Control score | Mean RF probability of the *instructed* gesture over that gesture's windows × 100 (bootstrap 95 % CI) |
| Reference z / percentile | Compared with **out-of-fold** scores of the 30 training subjects (5-fold GroupKFold, so no subject is scored by a model that saw them) |
| Synergy similarity | Cosine similarity of the mean 8-channel RMS vector to the cohort template for that gesture |
| Fatigue flag | RMS ↓ ≥ 15 % or median frequency ↓ ≥ 8 % from the first to the last attempt |
| Progress | Session 1 vs. session 2: Δ score, Mann–Whitney U, Cliff's δ |
| Calibration | Expected calibration error + reliability diagram, so the score can be read as decodability |

## Layout

```
run.py             one-command entry point (download → train → serve)
train.py           training, both evaluations, normative cohort, figures → models/
emg/core.py        loading, windowing, RMS/WL/ZCR features, median frequency
emg/analysis.py    control score, norms, synergy, fatigue, session comparison
app/server.py      FastAPI: /api/meta, /api/report, /api/progress, /api/upload, /ws/stream
web/               single-page frontend (plain HTML/JS/SVG/canvas, no build step)
```

**Upload format:** CSV or TSV with columns `time` (ms), `ch1..ch8` (or `channel1..channel8`) and `class` (1–6 = instructed gesture, 0 = pause). Select two files to get the Progress view. Files without `class` are decoded only.

## Limitations

The reference cohort is healthy adults, so ranges are not validated for stroke or amputee populations. The two UCI series come from one visit, so "progress" demonstrates the method rather than recovery. Fatigue thresholds are heuristic. Window-level p-values are optimistic because overlapping windows are not independent.

## References

1. Tallapragada D., Sagare V. WJARR 2024, 24(02):323–332. doi:10.30574/wjarr.2024.24.2.3332
2. Montecinos et al. *Improving Fast EMG Classification for Hand Gesture Recognition.* Sensors 2025, 25(22):6980 (Universidad de Chile).
3. Lobov S. et al. *EMG data for gestures.* UCI Machine Learning Repository, 2019. doi:10.24432/C5ZP5C
4. Merletti R., Parker P. *Electromyography: Physiology, Engineering, and Noninvasive Applications.* Wiley-IEEE, 2004.
5. Romano J. et al. *Appropriate statistics for ordinal level data.* 2006 (Cliff's δ thresholds).
