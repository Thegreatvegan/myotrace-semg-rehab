"""Step 5 figures: journal style shared with the MyoTrace preprint (white, thin axes, Okabe-Ito).
One point per patient; patient IDs are never drawn (PhysioMio DUA)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OI = {"grey": "#999999", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "pink": "#CC79A7", "blue": "#0072B2", "verm": "#D55E00", "ink": "#1d2433"}
_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("IBM Plex Sans", "Arial", "Helvetica", "DejaVu Sans") if f in _fonts), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.edgecolor": OI["ink"], "axes.labelcolor": OI["ink"], "xtick.color": OI["ink"], "ytick.color": OI["ink"],
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def _fmt(r):
    return f"ρ = {r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}], n = {r['n']}"


def _jitter(v, amt, seed=0):
    return np.asarray(v, float) + np.random.default_rng(seed).uniform(-amt, amt, len(v))


def scatter(path, x, y, r, xlabel, ylabel, hline=None, band=None, color=OI["blue"]):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    if band is not None:
        ax.axhspan(-band, band, color=OI["grey"], alpha=0.15, lw=0, label=f"±MDC95 ({band:.1f})")
        ax.legend(loc="lower right", fontsize=7.5)
    if hline is not None:
        ax.axhline(hline, color=OI["grey"], lw=0.7, ls="--")
    ax.scatter(_jitter(x, 0.15), y, s=16, color=color, alpha=0.85, edgecolor="white", lw=0.4, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(_fmt(r), loc="left", fontsize=8, color=OI["ink"])
    fig.savefig(path)
    plt.close(fig)


def accuracy_pairs(path, unaff, aff, r):
    fig, ax = plt.subplots(figsize=(2.8, 3.0))
    for a, b in zip(unaff, aff):
        ax.plot([0, 1], [a * 100, b * 100], color=OI["grey"], lw=0.5, alpha=0.6)
    ax.scatter(_jitter(np.zeros(len(unaff)), 0.04), np.asarray(unaff) * 100, s=12, color=OI["sky"], zorder=3)
    ax.scatter(_jitter(np.ones(len(aff)), 0.04, 1), np.asarray(aff) * 100, s=12, color=OI["verm"], zorder=3)
    ax.plot([-0.15, 0.15], [np.median(unaff) * 100] * 2, color=OI["ink"], lw=1.6)
    ax.plot([0.85, 1.15], [np.median(aff) * 100] * 2, color=OI["ink"], lw=1.6)
    ax.axhline(25, color=OI["grey"], lw=0.7, ls=":")
    ax.text(1.18, 25, "chance", fontsize=7, va="center", color=OI["grey"])
    ax.set_xticks([0, 1], ["Unaffected", "Affected"])
    ax.set_xlim(-0.4, 1.45)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Decoder accuracy, % of windows")
    ax.set_title(f"median Δ = {r['est'] * 100:.1f} pts, n = {r['n']}", loc="left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def forest(path, rows):
    """rows: list of (label, result, kind) with kind in {'primary','secondary','sensitivity'}."""
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(rows) + 0.8))
    style = {"primary": (OI["blue"], "o", 6), "secondary": (OI["ink"], "o", 4.5),
             "sensitivity": (OI["grey"], "D", 4)}
    for i, (label, r, kind) in enumerate(rows):
        yy = len(rows) - 1 - i
        c, mk, ms = style[kind]
        ax.plot([r["lo"], r["hi"]], [yy, yy], color=c, lw=1.1)
        ax.plot(r["est"], yy, marker=mk, color=c, ms=ms, mfc=c if kind != "sensitivity" else "white")
        p = r.get("p_holm", r["p"])
        tag = f"p{'_Holm' if 'p_holm' in r else ''} = {p:.3f}" if p >= 0.001 else f"p{'_Holm' if 'p_holm' in r else ''} < 0.001"
        ax.text(1.04, yy, f"{r['est']:+.2f}  n={r['n']}  {tag}", va="center", fontsize=7, color=OI["ink"],
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=OI["grey"], lw=0.7)
    ax.axvline(0.5, color=OI["blue"], lw=0.7, ls="--")
    ax.text(0.5, len(rows) - 0.35, "success ρ ≥ 0.5", fontsize=7, color=OI["blue"], ha="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman ρ with rating sum (95 % bootstrap CI)")
    fig.savefig(path)
    plt.close(fig)


def outdir(base):
    d = os.path.join(base, "figures")
    os.makedirs(d, exist_ok=True)
    return d
