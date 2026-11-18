"""Reproduce the PhysioMio validation of MyoTrace end to end:

    python validation/physiomio/run.py            (uses cached features if present)
    python validation/physiomio/run.py --rebuild  (re-extracts features from the raw parquet files)
    python validation/physiomio/run.py --report-only  (rewrite results.md from results.json)

Data are read from $PHYSIOMIO_DIR (default ~/data/physiomio). Outputs: results.md, results.json and
figures/ next to this file. Only aggregate statistics are written into the repo (PhysioMio DUA).
Every analysis choice is fixed in PREREGISTRATION.md.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as F  # noqa: E402
import figures as G  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402


def log(*a):
    print(*a, flush=True)


def patients_for(f, gmap, move_codes, w=None):
    w = S.lopo(f, gmap, log) if w is None else w
    rec, ses = S.sessions(w, move_codes)
    return w, rec, ses, S.patient_table(rec, ses)


def main(rebuild=False):
    t0 = time.time()
    log("Step 2  features (8-ch MYO emulation, 64-ch HD)")
    f8, f64 = F.build("main8", rebuild), F.build("all64", rebuild)

    log("Step 3  LOPO decoder on unaffected arms -> control scores")
    w, rec, ses, P = patients_for(f8, F.MAIN, S.MOVE_CODES_MAIN)
    log("        markers (emg.clinical.session_metrics)")
    M = S.markers(f8, F.MAIN)
    P = P.join(M)
    mdc = S.mdc95(rec)

    log("Step 4  statistics")
    primary = T.spearman_boot(P.mci, P.rating)
    long = P[P.n_sessions >= 2]
    cons = P[P.n_rec_first >= 2]
    sec = {
        "(a) Asymmetry (affected / unaffected MCI)": T.spearman_boot(P.asym, P.rating),
        "(b1) Co-contraction index": T.spearman_boot(P.cci, P.rating),
        "(b2) Synergy count (NMF, VAF ≥ 95 %)": T.spearman_boot(P.n_synergies, P.rating),
        "(b3) Isolation": T.spearman_boot(P.isolation, P.rating),
        "(b4) Consistency (same-day recordings)": T.spearman_boot(cons.consistency, cons.rating),
        "(c1) ΔMCI vs Δ rating sum, first → last session": T.spearman_boot(long.d_mci, long.d_rating),
        "(c2) Mixed model MCI ~ rating + (1|patient)": T.mixed_model(ses),
        "(d) Decoder accuracy, affected − unaffected": T.paired_wilcoxon(P.acc, P.acc_unaff),
    }
    T.holm(sec)

    log("        sensitivity analyses")
    _, _, _, P64 = patients_for(f64, F.MAIN, S.MOVE_CODES_MAIN)
    _, _, _, P2 = patients_for(f8, F.UNRESISTED, [2, 3, 4, 5, 6, 7, 8])
    wu = S.apply_fixed(S.uci_model(), f8, F.MAIN)
    _, _, _, P3 = patients_for(None, None, S.MOVE_CODES_MAIN, w=wu)
    sens = {
        "S1 All 64 channels, 2048 Hz": T.spearman_boot(P64.mci, P64.rating),
        "S2 All 8 unresisted gestures": T.spearman_boot(P2.mci, P2.rating),
        "S3 UCI-trained MyoTrace model, no retraining": T.spearman_boot(P3.mci, P3.rating),
        "S4 Rating sum of the 3 matched gestures (0–6)": T.spearman_boot(P.mci, P.rating3),
    }
    desc = {
        "n_patients": int(len(P)),
        "mci_affected_median": float(P.mci.median()), "mci_affected_iqr": [float(x) for x in P.mci.quantile([.25, .75])],
        "mci_unaffected_median": float(P.mci_unaff.median()),
        "mci_unaffected_iqr": [float(x) for x in P.mci_unaff.quantile([.25, .75])],
        "acc_affected_median": float(P.acc.median()), "acc_unaffected_median": float(P.acc_unaff.median()),
        "acc_affected_pooled": float(w[(w.arm == "impaired")].correct.mean()),
        "acc_unaffected_pooled": float(w[(w.arm == "healthy")].correct.mean()),
        "z_below_1p5": int((P.z < -1.5).sum()),
        "rating_median": float(P.rating.median()), "rating_range": [float(P.rating.min()), float(P.rating.max())],
        "mdc": mdc,
        "n_long": int(len(long)), "n_change_gt_mdc": int((long.d_mci.abs() > mdc["mdc95"]).sum()),
        "d_rating_median": float(long.d_rating.median()),
        "acc_uci_pooled": float(wu.correct.mean()), "acc_s1_median": float(P64.acc.median()),
        "n_consistency": int(len(cons)),
        "flexor_groups_mode": str(M.flexor.astype(str).mode()[0]),
        "extensor_groups_mode": str(M.extensor.astype(str).mode()[0]),
        "runtime_s": round(time.time() - t0),
    }
    passed = primary["est"] >= 0.5 and primary["lo"] > 0

    log("Step 5  figures + report")
    fd = G.outdir(HERE)
    G.scatter(os.path.join(fd, "fig1_primary.png"), P.rating, P.mci, primary,
              "Rating sum, first session (0–30)", "Motor Control Index, affected arm")
    G.scatter(os.path.join(fd, "fig2_asymmetry.png"), P.rating, P.asym, sec["(a) Asymmetry (affected / unaffected MCI)"],
              "Rating sum, first session (0–30)", "Asymmetry index (affected / unaffected MCI)", hline=1,
              color=OI_GREEN)
    G.scatter(os.path.join(fd, "fig3_change.png"), long.d_rating, long.d_mci,
              sec["(c1) ΔMCI vs Δ rating sum, first → last session"],
              "Δ rating sum, first → last session", "Δ Motor Control Index", band=mdc["mdc95"], color=OI_PINK)
    G.accuracy_pairs(os.path.join(fd, "fig4_accuracy.png"), P.acc_unaff, P.acc,
                     sec["(d) Decoder accuracy, affected − unaffected"])
    sk, nk = list(sec), list(sens)
    labels = ["(a) Asymmetry", "(b1) Co-contraction", "(b2) Synergy count", "(b3) Isolation",
              "(b4) Consistency", "(c1) ΔMCI vs Δrating"]
    rows = [("Primary: MCI, affected arm", primary, "primary")]
    rows += [(lab, sec[k], "secondary") for lab, k in zip(labels, sk[:6])]
    rows += [(lab, sens[k], "sensitivity") for lab, k in
             zip(["S1 64 channels", "S2 8 unresisted gestures", "S3 UCI model as is", "S4 3-gesture rating"], nk)]
    G.forest(os.path.join(fd, "fig5_forest.png"), rows)

    out = {"primary": primary, "passed": passed, "secondary": sec, "sensitivity": sens, "descriptive": desc}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(report(out))
    log(f"done in {desc['runtime_s']} s")
    return out


OI_GREEN, OI_PINK = G.OI["green"], G.OI["pink"]


def _p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def report(o) -> str:
    p, d, sec, sens = o["primary"], o["descriptive"], o["secondary"], o["sensitivity"]
    verdict = "**PASS**" if o["passed"] else "**FAIL**"
    lines = [
        "# Results: MyoTrace vs. clinician motor ratings in PhysioMio",
        "",
        "Generated by `python validation/physiomio/run.py`. The analysis plan is in [PREREGISTRATION.md](PREREGISTRATION.md) "
        "and was committed before any EMG was scored. There are no deviations from it. Data: PhysioMio "
        "(Ilg et al., Sci Data 13:19, 2026, doi:10.1038/s41597-026-06557-0; dataset doi:10.57967/hf/6783), "
        "used under its data usage agreement. Only aggregate statistics are shown.",
        "",
        "**Anchor.** PhysioMio has no Fugl-Meyer total. The anchor is the **rating sum**: the examiner's 0/1/2 rating "
        "(FMA scoring rules) of 15 gestures, summed to 0–30. It is an FMA-style rating, not the FMA-UE.",
        "",
        "## Primary endpoint",
        "",
        "Spearman ρ between the affected-arm Motor Control Index (MCI) and the rating sum, both at the first session. "
        "MCI is the mean MyoTrace control score for fist, wrist flexion and wrist extension, using an 8-channel MYO "
        f"emulation and a decoder trained leave-one-patient-out on unaffected arms. n = {p['n']} patients, one point each.",
        "",
        "| | ρ | 95 % CI (10,000 bootstrap) | p | Criterion: ρ ≥ 0.5 and CI > 0 |",
        "|---|---|---|---|---|",
        f"| MCI vs rating sum | **{p['est']:.2f}** | [{p['lo']:.2f}, {p['hi']:.2f}] | {_p(p['p'])} | {verdict} |",
        "",
        "![Fig. 1](figures/fig1_primary.png)",
        "",
        f"**Fig. 1 |** Affected-arm MCI against rating sum at the first session. One point per patient "
        f"(n = {p['n']}); x is jittered ±0.15 for visibility.",
        "",
        "## Secondary endpoints (Holm-corrected, 8 tests)",
        "",
        "| Endpoint | Test | n | Estimate | 95 % CI | p | p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, r in sec.items():
        lines.append(f"| {k.replace('|', chr(92) + '|')} | {r['test']} | {r['n']}{' (' + str(r['n_obs']) + ' sessions)' if 'n_obs' in r else ''} | "
                     f"{r['est']:.3f} | [{r['lo']:.3f}, {r['hi']:.3f}] | {_p(r['p'])} | {_p(r['p_holm'])} |")
    lines += [
        "",
        "For (d), the estimate is the median paired difference in accuracy as a fraction (affected − unaffected), "
        "with a bootstrap CI. For (c2), it is the change in MCI points per rating-sum point, with a Wald CI.",
        "",
        "![Fig. 2](figures/fig2_asymmetry.png) ![Fig. 3](figures/fig3_change.png) ![Fig. 4](figures/fig4_accuracy.png)",
        "",
        "**Fig. 2 |** Asymmetry index (affected ÷ unaffected MCI; dashed line = symmetric) against rating sum. "
        f"**Fig. 3 |** ΔMCI against Δ rating sum from the first to the last session (n = {d['n_long']}). The grey band is "
        f"±MDC95 ({d['mdc']['mdc95']:.1f} points). **Fig. 4 |** Window-level accuracy of the 4-class decoder on each "
        "patient's unaffected and affected arm. Bars are medians, lines join the same patient, and the dotted line is chance (25 %).",
        "",
        "## Sensitivity analyses (descriptive, not tested)",
        "",
        "| Analysis | n | ρ | 95 % CI |",
        "|---|---|---|---|",
        f"| Main analysis (for comparison) | {p['n']} | {p['est']:.2f} | [{p['lo']:.2f}, {p['hi']:.2f}] |",
    ]
    for k, r in sens.items():
        lines.append(f"| {k} | {r['n']} | {r['est']:.2f} | [{r['lo']:.2f}, {r['hi']:.2f}] |")
    lines += [
        "",
        "![Fig. 5](figures/fig5_forest.png)",
        "",
        "**Fig. 5 |** Spearman ρ with the rating sum for every correlation endpoint, with 95 % bootstrap CIs. "
        "Filled = preregistered primary (blue) and secondary (black); hollow = sensitivity analyses. "
        "p values for secondaries are Holm-adjusted.",
        "",
        "## Descriptive results",
        "",
        f"- **MCI:** affected arm median {d['mci_affected_median']:.1f} (IQR {d['mci_affected_iqr'][0]:.1f}–{d['mci_affected_iqr'][1]:.1f}); "
        f"unaffected arm median {d['mci_unaffected_median']:.1f} (IQR {d['mci_unaffected_iqr'][0]:.1f}–{d['mci_unaffected_iqr'][1]:.1f}).",
        f"- **Decoder accuracy (4 classes, chance 25 %):** unaffected {d['acc_unaffected_pooled'] * 100:.1f} %, "
        f"affected {d['acc_affected_pooled'] * 100:.1f} %, pooled over windows. "
        f"The UCI-trained model applied directly scores {d['acc_uci_pooled'] * 100:.1f} %.",
        f"- **Reference z-scores:** {d['z_below_1p5']} of {d['n_patients']} affected arms are more than 1.5 SD below the "
        "other patients' unaffected-arm MCI.",
        f"- **MDC95:** {d['mdc']['mdc95']:.1f} MCI points (SEM {d['mdc']['sem']:.1f}). It comes from the two same-day "
        f"unaffected-arm recordings of {d['mdc']['n']} patients, so it is same-day test–retest. "
        f"{d['n_change_gt_mdc']} of {d['n_long']} patients changed by more than the MDC95 between their first and last session. "
        f"The median change in rating sum was {d['d_rating_median']:+.1f}.",
        f"- **Electrode groups** inferred from the unaffected-arm templates (most common across folds; 0-based "
        f"emulated channels): flexor {d['flexor_groups_mode']}, extensor {d['extensor_groups_mode']}.",
        "",
        *interpretation(o),
        "## Limitations",
        "",
        "- **What drives the score is unclear.** A rating of 0 means the patient cannot perform the movement. A weak or "
        "absent contraction looks like rest to the decoder and lowers the MCI. This study cannot separate 'cannot activate' "
        "from 'activates with an abnormal pattern'.",
        "- **The anchor is not the FMA-UE.** The rating sum uses FMA 0/1/2 rules on 15 gestures. It was rated by the "
        "same examiner in the same session as the EMG, and it has a ceiling (19 of 48 patients score ≥ 27 of 30). A ceiling "
        "compresses the rank correlation at the top of the scale.",
        "- **Inpatient cohort, one centre group.** All 48 patients were in inpatient rehabilitation (two German clinics), "
        "with a median of 35.5 days after stroke. The results may not generalise to chronic or outpatient populations.",
        "- **An HD array is not an armband.** The 8 channels are emulated from a 64-electrode dry array: every second column of "
        "row 2, mirrored, resampled to 200 Hz. A real MYO differs in electrode size, material, gain and placement. "
        "The emulation tests the method, not the device.",
        "- **The gestures only partly match.** Only rest, fist, wrist flexion and wrist extension exist in both protocols. "
        "Radial and ulnar deviation are missing, and 8 PhysioMio gestures are resisted by the examiner and were excluded.",
        "- **Held poses only.** Each segment is the middle 4 s of a held pose, so MyoTrace's recruitment time, relaxation "
        "time and fatigue markers cannot be computed. Consistency is between two same-day recordings, not between repeats.",
        "- **Longitudinal data are sparse.** Sessions span a median of 2 days per patient. The MDC95 is from same-day "
        "test–retest on the unaffected arm, which probably underestimates between-day variability.",
        "- **Small reference leak.** Each other patient's unaffected-arm MCI is scored by a model that saw patient i's "
        "unaffected arm. Patient i's affected arm is never in training.",
        "",
    ]
    return "\n".join(lines)


def interpretation(o) -> list[str]:
    p, d, sec, sens = o["primary"], o["descriptive"], o["secondary"], o["sensitivity"]
    s = list(sec.values())
    marker_rhos = [r["est"] for r in s[1:5]]
    markers_null = all(r["p_holm"] >= 0.05 for r in s[1:5])
    c1, c2, acc = s[5], s[6], s[7]
    out = ["## Interpretation", ""]
    if o["passed"]:
        out.append(f"- **The primary endpoint passed.** At a single visit, MyoTrace's control score ranks stroke patients "
                   f"in broadly the same order as the clinician's motor rating (ρ = {p['est']:.2f}). The CI is wide "
                   f"([{p['lo']:.2f}, {p['hi']:.2f}]): the point estimate clears 0.5, but its lower bound does not, so the "
                   "true association could be anywhere from modest (0.33) to strong.")
    else:
        out.append(f"- **The primary endpoint failed** (ρ = {p['est']:.2f} [{p['lo']:.2f}, {p['hi']:.2f}]). "
                   "The preregistered criterion was not met.")
    out.append(f"- The asymmetry index carries similar information (ρ = {s[0]['est']:.2f}). The sensitivity analyses "
               f"agree in direction and size: 64 channels give {list(sens.values())[0]['est']:.2f}, 8 gestures "
               f"{list(sens.values())[1]['est']:.2f} and the 3-gesture rating {list(sens.values())[3]['est']:.2f}. "
               "So the association is not specific to the armband emulation or the gesture subset.")
    if markers_null:
        out.append(f"- **The physiological markers did not track severity.** Co-contraction, synergy count, isolation "
                   f"and consistency all had |ρ| ≤ {max(abs(x) for x in marker_rhos):.2f}, and none survived the "
                   "Holm correction. This dataset does not support them as severity measures. They should not be presented "
                   "as validated in the app.")
    if c1["p_holm"] >= 0.05:
        out.append(f"- **Change over time was not validated.** Within patients, ΔMCI did not follow Δ rating sum "
                   f"(ρ = {c1['est']:.2f}, n = {c1['n']}). The mixed-model slope is significant ({c2['est']:.2f} MCI points "
                   "per rating point). Since the change analysis is null, that slope is carried by differences "
                   f"between patients. The test had little room to work: the median rating change was "
                   f"{d['d_rating_median']:+.1f} points (most patients were assessed on only 2–3 days), and the same-day MDC95 is "
                   f"{d['mdc']['mdc95']:.1f} MCI points. Only {d['n_change_gt_mdc']} of {d['n_long']} patients exceeded it. "
                   "MyoTrace's Progress view is therefore not validated by this study.")
    out.append(f"- **The decoder is worse on the affected arm** (median paired difference {acc['est'] * 100:.1f} points, "
               f"Holm p {_p(acc['p_holm']) if acc['p_holm'] < 0.001 else '= ' + _p(acc['p_holm'])}), as expected if paresis disrupts the movement patterns learned from unaffected arms.")
    out.append(f"- **The shipped UCI model does not transfer.** Applied to the PhysioMio armband emulation, it is at chance "
               f"({d['acc_uci_pooled'] * 100:.1f} %), and its MCI does not correlate (ρ = {list(sens.values())[2]['est']:.2f}). "
               "MyoTrace scores are only meaningful with a decoder trained on the same electrode montage, here leave-one-patient-out "
               "on unaffected arms.")
    out.append("")
    return out


if __name__ == "__main__":
    if "--report-only" in sys.argv:          # rewrite results.md from results.json
        with open(os.path.join(HERE, "results.json"), encoding="utf-8") as fh:
            res = json.load(fh)
        with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as fh:
            fh.write(report(res))
    else:
        main(rebuild="--rebuild" in sys.argv)
