# MyoTrace: sEMG rehabilitation analytics

A dashboard for stroke and amputee rehab clinicians. Upload a patient's 8-channel surface-EMG session and MyoTrace opens with four plain-English cards: weakest movement, fatigue, compensation (e.g. "trying ulnar deviation → does wrist flexion 89 % of the time") and overall motor control against a healthy reference. Underneath it:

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

| Evaluation | Accuracy |
|---|---|
| Published paper (WJARR 2024), random split | 98.68 % |
| Our replication: random 80/20 window split | 95.0 % [94.2–95.8] |
| **6 held-out subjects** (train on 30) | **76.7 % [74.9–78.4]** |
| Held-out subjects, second attempts only, no calibration | 74.5 % |
| **Held-out subjects + 1-attempt calibration** | **89.0 %** |

Random splits put the same person's data in both train and test, which inflates accuracy. Only the held-out-subject rows estimate performance on a new patient. The dashboard uses the model trained on 30 subjects, and the demo patients are the 6 held-out subjects.

### Per-patient calibration (`calibration.py`)

In each session, the patient's first attempt of every gesture is the calibration block, and accuracy is measured only on their second attempts. No evaluation window is ever used for tuning.

| Method | Held-out accuracy | Kept? |
|---|---|---|
| No calibration | 74.5 % | baseline |
| Rest-baseline z-scoring per channel and feature | 74.6 % | no: +0.1 pt is noise |
| Rest-baseline z-scoring on log features | 55.3 % | no: worse |
| **Fine-tune RF with the first attempt of each gesture (weight 5)** | **89.0 %** | **yes** |
| Rest z-scoring + fine-tune | 89.4 % | no: not better than fine-tune alone |

The calibrated decoder is validated offline and reported on the Validation tab. Session reports still score with the uncalibrated model, so they stay comparable with the reference cohort, whose ranges were computed without calibration. `train.py` reruns this experiment and prints the numbers.

## Stroke validation (PhysioMio)

`validation/physiomio/` tests MyoTrace on 48 stroke patients from the PhysioMio HD-sEMG dataset (Ilg et al., *Sci Data* 2026), under a [preregistered plan](validation/physiomio/PREREGISTRATION.md). An 8-electrode armband is emulated from the 64-electrode array, and the decoder is trained leave-one-patient-out on unaffected arms.

| Endpoint | Result |
|---|---|
| **Primary:** affected-arm Motor Control Index vs clinician rating sum (0–30), first session | **ρ = 0.59 [0.33, 0.78], n = 48. Passes ρ ≥ 0.5** |
| Asymmetry (affected / unaffected) vs rating | ρ = 0.52, Holm p = 0.001 |
| Co-contraction, synergies, isolation, consistency vs rating | all \|ρ\| ≤ 0.14, not significant |
| Within-patient change (ΔMCI vs Δrating) | ρ = −0.09, not significant: change tracking is not validated |
| UCI-trained model applied directly | at chance: a decoder must be trained on the same electrode montage |

PhysioMio has no Fugl-Meyer total, so the anchor is the sum of the examiner's FMA-style 0/1/2 ratings of 15 gestures. Full results, figures and limitations are in [results.md](validation/physiomio/results.md). Reproduce them with `python validation/physiomio/run.py`; this needs the dataset, which is under a data usage agreement and is not included in the repo.

## Clinical metrics

| Metric | Definition |
|---|---|
| Control score | Mean RF probability of the *instructed* gesture over that gesture's windows × 100 (bootstrap 95 % CI) |
| Reference z / percentile | Compared with **out-of-fold** scores of the 30 training subjects (5-fold GroupKFold, so no subject is scored by a model that saw them) |
| Synergy similarity | Cosine similarity of the mean 8-channel RMS vector to the cohort template for that gesture |
| Fatigue flag | RMS ↓ ≥ 15 % or median frequency ↓ ≥ 8 % from the first to the last attempt |
| Progress | Session 1 vs. session 2: Δ score, Mann–Whitney U, Cliff's δ |
| Calibration | Expected calibration error + reliability diagram, so the score can be read as decodability |
| Minimal detectable change | MDC95 = 1.96·√2·SEM, SEM = SD of session-1 vs session-2 differences / √2, from the 30 reference subjects (19–38 points depending on gesture). A session change counts as real only if \|Δ\| > MDC95 and p < 0.05 |
| Co-contraction index | 2·min(F,E)/(F+E) on flexor- and extensor-dominant electrode groups during wrist flexion/extension. The groups are inferred from cohort templates, because the armband has no anatomical placement |
| Muscle synergies | Number of NMF components needed for ≥ 95 % variance accounted for, across all movement windows |
| Recruitment / relaxation | 20→80 % envelope rise time, and time from hold end until the envelope stays below 20 %. UCI labels mark the hold phase and there are no cue timestamps, so cue-to-onset latency is not measurable |
| Repeat consistency | Cosine similarity of the 8-channel pattern between repeats of the same gesture |
| Isolation | 1 − normalised entropy of the baseline-subtracted channel distribution |

Every physiological marker is computed the same way for the patient and the 30 reference subjects and reported as a z-score. All figures share one journal-style plotting layer (`web/figs.js`). Each has a numbered caption with n and the definition of its error bars.

## Layout

```
run.py             one-command entry point (download → train → serve)
train.py           training, both evaluations, normative cohort, figures → models/
emg/core.py        loading, windowing, RMS/WL/ZCR features, median frequency
emg/analysis.py    control score, norms, synergy, fatigue, session comparison
app/server.py      FastAPI: /api/meta, /api/report, /api/progress, /api/upload, /ws/stream
web/               single-page frontend (plain HTML/JS/SVG/canvas, no build step)
```

**Demo file:** `demo_patient.csv` is session 1 of UCI subject 3, one of the 6 subjects held out of training. Upload it with the **Upload EMG** button to get a full report.

**Upload format:** CSV or TSV with columns `time` (ms), `ch1..ch8` (or `channel1..channel8`) and `class` (1–6 = instructed gesture, 0 = pause). Select two files to get the Progress view. Files without `class` are decoded only.

## Limitations

The reference cohort is healthy adults, so ranges are not validated for stroke or amputee populations. The two UCI series come from one visit, so "progress" demonstrates the method rather than recovery. Fatigue thresholds are heuristic. Window-level p-values are optimistic because overlapping windows are not independent.

## References

1. Tallapragada D., Sagare V. WJARR 2024, 24(02):323–332. doi:10.30574/wjarr.2024.24.2.3332
2. Montecinos et al. *Improving Fast EMG Classification for Hand Gesture Recognition.* Sensors 2025, 25(22):6980 (Universidad de Chile).
3. Lobov S. et al. *EMG data for gestures.* UCI Machine Learning Repository, 2019. doi:10.24432/C5ZP5C
4. Merletti R., Parker P. *Electromyography: Physiology, Engineering, and Noninvasive Applications.* Wiley-IEEE, 2004.
5. Romano J. et al. *Appropriate statistics for ordinal level data.* 2006 (Cliff's δ thresholds).
