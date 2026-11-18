"""Step 4: statistics fixed in PREREGISTRATION.md."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

B = 10_000
SEED = 42


def spearman_boot(x, y, b=B, seed=SEED) -> dict:
    """Spearman rho with a patient-level percentile bootstrap 95 % CI (one point per patient)."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(d)
    rho, p = spearmanr(d.x, d.y)
    rng = np.random.default_rng(seed)
    xs, ys = d.x.to_numpy(), d.y.to_numpy()
    boots = np.empty(b)
    for i in range(b):
        k = rng.integers(0, n, n)
        bx, by = xs[k], ys[k]
        boots[i] = np.nan if (np.ptp(bx) == 0 or np.ptp(by) == 0) else spearmanr(bx, by)[0]
    ok = boots[~np.isnan(boots)]
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return {"test": "Spearman", "n": n, "est": float(rho), "lo": float(lo), "hi": float(hi), "p": float(p),
            "boot_degenerate": int(b - len(ok))}


def mixed_model(s: pd.DataFrame) -> dict:
    """MCI ~ rating + (1|patient) over all affected-arm sessions (REML)."""
    d = s[s.arm == "impaired"].dropna(subset=["mci", "rating"])
    m = smf.mixedlm("mci ~ rating", d, groups=d["patient"]).fit(reml=True)
    lo, hi = m.conf_int().loc["rating"]
    return {"test": "LMM slope (MCI points per rating point)", "n": int(d.patient.nunique()),
            "n_obs": int(len(d)), "est": float(m.params["rating"]), "lo": float(lo), "hi": float(hi),
            "p": float(m.pvalues["rating"])}


def paired_wilcoxon(a, b) -> dict:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    r = wilcoxon(d.a, d.b)
    diff = d.a - d.b
    rng = np.random.default_rng(SEED)
    bs = [np.median(diff.to_numpy()[rng.integers(0, len(d), len(d))]) for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"test": "Wilcoxon signed-rank (median paired difference)", "n": int(len(d)),
            "est": float(np.median(diff)), "lo": float(lo), "hi": float(hi), "p": float(r.pvalue)}


def holm(results: dict) -> dict:
    keys = list(results)
    adj = multipletests([results[k]["p"] for k in keys], method="holm")[1]
    for k, a in zip(keys, adj):
        results[k]["p_holm"] = float(a)
    return results
