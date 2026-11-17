# PhysioMio validation of MyoTrace

First test of MyoTrace on stroke patients. It checks whether MyoTrace control scores and markers track the clinician's motor ratings in the public PhysioMio dataset. This file is Step 0: the licence, the data schema, and the gesture mapping. No analysis has been run.

## Data and licence

**Dataset.** Ilg J., Oldemeier A.C.R., Fieweger M., Deuschel L., Rieckmann P., Young P., Krause S., Lueth T.C. *PhysioMio: Bilateral and Longitudinal HD-sEMG Dataset of 16 Hand Gestures from 48 Stroke Patients.* Scientific Data 13, 19 (2026). doi:[10.1038/s41597-026-06557-0](https://doi.org/10.1038/s41597-026-06557-0). Data: Hugging Face `formove-ai/physiomio`, doi:[10.57967/hf/6783](https://doi.org/10.57967/hf/6783). Code: github.com/formove-ai/physiomio. Ethics: TUM 2023-273-S-KH; trial registration DRKS00032380.

**Licence.** The data is under a custom data usage agreement ("physiomio-dua", German law, Munich courts). The descriptor article is CC BY. The DUA terms that apply here:

- Research use only: internal research aimed at scientific knowledge. Ethics or IRB approval for the research is required before use.
- Derived works and trained models are allowed if they cannot re-identify participants.
- Do not redistribute the data in whole or in part. **Do not put raw data or identifiable information in public outputs.**
- Cite the dataset and the descriptor in every publication or presentation.
- Store the data securely with access control (GDPR). Report breaches to the data provider. Delete it at the end of the project or on request.

**So in this repo:**

- Only code and aggregate results (correlations, summary tables, figures of per-patient summary scores) are committed. Raw signals, per-window features and per-patient tables are not.
- The data lives outside the repo and outside OneDrive. The default is `C:/Users/shrin/data/physiomio`; override it with `PHYSIOMIO_DIR`.
- `validation/physiomio/data/` and `cache/` are git-ignored.
- PhysioMio data is never served by the deployed app.

## Schema (checked on all 329 files)

| Item | Value |
|---|---|
| Files | `data/patientN/{healthy_arm,impaired_arm}/NN.parquet` plus `data/metadata.csv`. 329 files, 4.2 GB |
| Columns | `time` (s), `channel_01`…`channel_64` (mV, float64), `fma` (Int64), `movement_type` (str) |
| Sampling | 2048 Hz, monopolar. The amplifier is an OT Bioelettronica Quattrocento. Signals are band-passed 10–500 Hz with no notch filter |
| Electrodes | 64 dry gold electrodes in **16 columns around the forearm × 4 rows along it**. Channel = (row−1)·16 + column, so channel 01 is row 1, column 1 and channel 64 is row 4, column 16. The band sits about 2 cm distal to the elbow crease. **Column 15 lies over the ulna on left arms and column 2 on right arms**, so the column order is mirrored between sides |
| Session layout | 16 consecutive segments, one per gesture, in a fixed order. Each segment is the central **4 s of one ~7 s held pose**: 8193 samples, so 39 MyoTrace windows. 30 of 5264 segments are shorter (2.0–3.6 s). There are **no repetitions within a file and no rest-to-movement transitions** |
| Arms | The arm is given by the folder (`healthy_arm` vs `impaired_arm`). `metadata.csv` also has `impaired_arm` (l/r) and `dominant_arm` |
| Sessions / dates | `metadata.csv`: `patient, arm_type, recording_index, file_path, sha256sum, age_in_years, gender, height_in_cm, weight_in_kg, impaired_arm, dominant_arm, days_after_stroke`. Calendar dates are not given; `days_after_stroke` is the time axis. Often **two recordings share one day**: two assessments in one session. |
| `fma` | **Not the FMA-UE total (0–66).** It is a per-gesture ordinal rating, constant across each segment, set by the examiner (principal investigator) in each assessment, using FMA definitions: 0 = cannot perform; 1 = partial, or cannot hold against resistance; 2 = full, or holds against resistance. Rest is always empty. No other segment is missing a rating (0 of 4935). Both arms are rated. The healthy arm is almost always at 2: 1294 of 1365 ratings are 2, 70 are 1 and 1 is 0 |

## Counts

| | n |
|---|---|
| Patients | 48 |
| Healthy-arm recordings | 91. Each patient has 1–2; for 41 of 48 they are on the day of the first impaired-arm recording |
| Impaired-arm recordings | 238: median 4 per patient (range 1–12) |
| Distinct impaired-arm assessment days per patient | median 2 (range 1–6) |
| **Patients with ratings on ≥ 2 distinct days** | **38** |
| Patients whose rating sum changed from first to last recording | 37 |
| Impaired-arm sum of the 15 gesture ratings, first session (max 30) | median 22.5 (range 0–30). 19 of 48 score ≥ 27 and 3 score 30, so there is a ceiling effect |

The paper reports 92 healthy and 237 impaired recordings, but `metadata.csv` and the files contain 91 and 238. We use the files.

## Gesture mapping (PhysioMio 16 → MyoTrace 6)

Gestures 03–10 are **resisted**: the examiner pulls against the hand or an object, as shown in Fig. 5 of the paper. Their EMG mixes the patient's voluntary drive with the examiner's force.

| # | PhysioMio | Resisted | MyoTrace match |
|---|---|---|---|
| 01 | Rest | no | **rest** (exact) |
| 02 | Mass flexion | no | **fist** (exact) |
| 03 | Hook grasp | yes | none |
| 04 | Thumb adduction | yes | none |
| 05–08 | Pinch grasp: index, middle, ring, pinkie | yes | none |
| 09 | Diameter grasp | yes | none (cylinder grasp, close to fist but held against a pull) |
| 10 | Sphere grasp | yes | none |
| 11 | Mass adduction | no | none |
| 12 | Mass extension | no | no core class. Closest to UCI class 7 "extended palm", which MyoTrace drops |
| 13 | Wrist volar flexion | no | **wrist flexion** (exact) |
| 14 | Wrist dorsiflexion | no | **wrist extension** (exact) |
| 15 | Forearm pronation | no | none |
| 16 | Forearm supination | no | none |
| — | — | — | MyoTrace **radial deviation** and **ulnar deviation** have no PhysioMio equivalent |

**Proposed set:** Rest, Mass flexion, Wrist volar flexion and Wrist dorsiflexion. These are the four gestures that match MyoTrace classes exactly, and none of them is resisted. The Motor Control Index would be the mean control score over the three movements. A sensitivity analysis would use all 8 unresisted gestures (01, 02, 11–16). Resisted gestures are excluded, because the examiner's pull would confound the scores.

## What this means for the plan

1. **There is no FMA-UE total, so the primary endpoint needs a different anchor.** The closest available measure is the per-session sum of the 15 gesture ratings (0–30), from the same examiner in the same session. It uses FMA scoring rules but is not the FMA-UE and cannot be called that. Using only the 3 selected gestures (0–6) gives a much coarser score. Ratings and EMG come from the same session and the same examiner, but the examiner did not see MyoTrace.
2. **Markers MyoTrace can't compute here:**
   - Recruitment and relaxation time, because each segment is a held pose with no onset.
   - Repeat consistency within a session. The only repeats are the two same-day assessments, so it would become between-assessment consistency.
   - Fatigue, which within a single 4 s hold is not meaningful.
   
   These markers remain computable: co-contraction (wrist flexion and extension), synergy count, isolation and the decoder control score.
3. **Mirrored channels.** For the unaffected-arm decoder to work on the affected arm (the other side), right-arm columns must be mirrored: column c becomes 17 − c, which maps column 2 to column 15 over the ulna.
4. **8-channel emulation.** Proposed: row 2, odd columns, after mirroring. That is channels 17, 19, …, 31, one every 45° around the forearm. The signal would be band-limited and resampled from 2048 Hz to 200 Hz to match the MYO. The sensitivity analysis keeps all 64 channels at 2048 Hz.
5. **Longitudinal analysis:** 38 patients have ratings on ≥ 2 days. MDC95 needs repeated unaffected-arm data, and that only exists as the two same-day healthy-arm recordings. So it is a same-day test–retest MDC, not a between-day one.
