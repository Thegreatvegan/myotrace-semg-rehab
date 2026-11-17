# Preregistration: MyoTrace vs. clinician motor ratings in PhysioMio

This plan was committed before any EMG from PhysioMio was featurised, decoded or scored. Results come in later commits. **Nothing below may be changed after an EMG–rating association has been computed.** Any departure will be reported in `results.md` as a deviation, with its reason.

**What the authors had seen at registration** (Step 0, `README.md`):
- the dataset schema;
- cohort counts;
- the distribution of the `fma` ratings.

The authors had not computed any EMG feature, decoder output or score from PhysioMio.

## Anchor: rating sum, not FMA-UE

PhysioMio has no Fugl-Meyer total. For each assessment (one recording), the examiner rated each of the 15 non-rest gestures on the FMA 0/1/2 scale.

- **Rating sum** = the sum of those 15 ratings for one impaired-arm recording, on a 0–30 scale.
- **Session** = all impaired-arm recordings a patient made on the same `days_after_stroke`.
- **Session rating** = the mean rating sum over that session's recordings.

This is an FMA-style motor rating and is called "rating sum" in every output. It is never called FMA-UE.

## Fixed analysis choices

| Choice | Value |
|---|---|
| Gestures (main) | Rest, MassFlexion, WristVolarFlexion and WristDorsiFlexion, as MyoTrace classes 1–4 (rest, fist, wrist flexion, wrist extension). These are the only exact matches, and none is resisted |
| Channel mirroring | For right arms, electrode column c becomes 17 − c, so every arm uses the left-arm layout with the ulna at column 15. Side comes from `metadata.impaired_arm`; the healthy arm is the other side |
| 8-channel MYO emulation (main) | Row 2, columns 1, 3, 5, …, 15 after mirroring, i.e. PhysioMio channels 17, 19, 21, 23, 25, 27, 29, 31, one every 45°. Resampled from 2048 Hz to 200 Hz with `scipy.signal.resample_poly(x, 25, 256)`, whose polyphase filter is the anti-alias filter |
| Features | Unchanged from MyoTrace: `emg.core.window_features` (RMS, WL and ZCR per channel; 200 ms windows, 100 ms hop; only windows inside one gesture segment). Each gesture segment is one attempt |
| Decoder | `train.make_model()`: StandardScaler → RandomForest (100 trees, Gini, seed 42) |
| Training data | **Unaffected arms only**, leave one patient out. The model that scores patient i is trained on the healthy-arm recordings of the other 47 patients. Patient i's affected arm never appears in any training set |
| Control score | MyoTrace's definition: mean predicted probability of the instructed class over that gesture's windows × 100 |
| **Motor Control Index (MCI)** | Mean control score over fist, wrist flexion and wrist extension, averaged over a session's recordings |
| Markers | `emg.clinical.session_metrics` on a session's recordings, concatenated as repeated attempts. Electrode groups come from `emg.clinical.electrode_groups`, using flexion and extension templates averaged over the **other** patients' unaffected arms (each patient's template normalised to unit length first). The markers are listed under secondary (b). Recruitment time, relaxation time and fatigue are **not** analysed, because the segments are held poses with no onset |

## Primary endpoint

Spearman ρ between the **affected-arm MCI** at the patient's first session (earliest impaired-arm day) and the **rating sum** at that session. There is one value per patient, n = 48.

The 95 % CI comes from a 10,000-sample patient-level bootstrap (percentile method, seed 42).

**Success criterion: ρ ≥ 0.5 and the lower 95 % CI bound > 0.** Pass and fail are reported as stated, whatever the result.

## Secondary endpoints

All tests are two-sided. The eight p-values below form one Holm-corrected family at α = 0.05. Each test reports n, ρ (or the estimate), the bootstrap 95 % CI where relevant, the raw p and the Holm p.

1. **(a) Asymmetry.** Affected MCI at the first session ÷ unaffected MCI, against the first-session rating sum. Unaffected MCI is the mean over the patient's healthy-arm recordings, scored by the same leave-one-out model.
2. **(b1) Co-contraction.** CCI = mean of `cci_flexion` and `cci_extension`, against the rating sum, at the first session.
3. **(b2) Synergies.** `n_synergies` against the rating sum, at the first session.
4. **(b3) Isolation.** `isolation` against the rating sum, at the first session.
5. **(b4) Consistency.** `consistency` against the rating sum, at the first session. Consistency is cosine similarity between same-day recordings, so only patients with ≥ 2 first-day impaired recordings are included.
6. **(c1) Change.** ΔMCI against Δ rating sum, first session to last session, for patients with ≥ 2 sessions (n = 38). Spearman.
7. **(c2) Mixed model.** MCI ~ rating sum + (1 | patient) over all affected-arm sessions. Fitted with statsmodels MixedLM (REML); the test is on the rating-sum slope.
8. **(d) Decoder accuracy.** Window-level accuracy on the affected arm (first session) against the unaffected arm, paired by patient, Wilcoxon signed-rank test.

## Descriptive outputs (not hypothesis tests)

- **Reference z-scores.** Each patient's affected MCI as a z-score against the unaffected-arm MCIs of the other 47 patients. The fraction with z < −1.5 is reported.
  - Small leak: the other patients' unaffected MCIs come from their own leave-one-out models, which included patient i's healthy arm in training. Patient i's affected arm is never in training.
- **MDC95 of the MCI.** From the two same-day healthy-arm recordings: MDC95 = 1.96·√2·SEM, with SEM = SD(difference)/√2. Reported with the number of patients whose ΔMCI exceeds it. This is a same-day test–retest value, not a between-day one.
- **Sensitivity analyses.** No pass or fail; same primary test, no Holm:
  - S1, all 64 channels: mirrored, at 2048 Hz, 192 features.
  - S2, all 8 unresisted gestures: Rest, MassFlexion, MassAdduction, MassExtension, both wrist gestures and both forearm gestures, with an 8-class decoder. MCI is the mean over the 7 movements.
  - S3, the existing UCI-trained MyoTrace model (`models/rf_loso.joblib`) applied directly to the 8-channel emulation. MCI is its probability for classes 2–4. Channel 1 is taken as column 1, because the MYO orientation relative to this array is unknown. It is expected to transfer poorly and is reported anyway.
  - S4, the main analysis with the rating sum restricted to the 3 matched gestures (0–6).

## Rules

- Everything stated above is fixed: no other gesture subset, channel set, row, feature, decoder setting or endpoint is searched.
- Recordings with segments shorter than 4 s are kept. A gesture segment with fewer than 5 windows is dropped from its recording's score.
- Raw data and per-patient tables are not published (PhysioMio DUA). Figures show one point per patient, with the patient ID removed.
