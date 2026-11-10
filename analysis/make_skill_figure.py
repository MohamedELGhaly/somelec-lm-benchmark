"""Figure fig:skill of the paper: skill score against the reference by horizon, (a) T1 and (b) T3.

Usage: python make_skill_figure.py <results dir> <output stem, e.g. figs/fig_skill>
Same palette and line styles as the notebook figure (palette checked for colour-vision deficiency); panel (a)
is clipped at SS = -0.7 so that the useful range stays readable. Clipped points are drawn on the lower edge and
listed on the console, for the caption.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, STEM = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.read_csv(RES / "metrics" / "all_metrics.csv")
df["horizon"] = df["horizon"].astype(str)
H = ["1", "3", "6", "12", "18", "36"]
HL = ["10 min", "30 min", "1 h", "2 h", "3 h", "6 h"]
INK, MUTED, GRID = "#2b2a27", "#6b6a66", "#e6e5e0"


def ss(task, model):
    d = df[(df.task == task) & (df.view == "test") & (df["mask"] == "all") & (df.model == model)].set_index("horizon")
    return np.array([float(d.loc[h, "SS"]) if h in d.index else np.nan for h in H])


fam = [("lightgbm", "LightGBM", "#2a78d6", "o"), ("lstm", "LSTM", "#eb6834", "s"),
       ("chronos_t5", "Chronos-T5", "#1baf7a", "^"), ("chronos_bolt", "Chronos-Bolt", "#eda100", "v"),
       ("chronos2", "Chronos-2", "#e87ba4", "D"), ("gpt2", "GPT-2 backbone", "#008300", "P")]
styles = {"": "-", "_ft": "-", "_zs": "--", "_cov_zs": ":"}
suffix_label = {"": "", "_zs": ", ZS", "_ft": ", FT", "_cov_zs": ", ZS + cov."}
YMIN = {"T1": -0.7, "T3": None}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42})  # TrueType fonts embedded (no Type 3), as publishers ask
x = np.arange(len(H))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, (task, title) in zip(axes, [("T1", "(a) T1, PV power vs smart persistence"),
                                     ("T3", "(b) T3, wind speed vs persistence")]):
    ax.axhline(0, color=MUTED, lw=0.8)
    clipped = []
    for key, lab, col, mk in fam:
        sfx = [""] if key in ("lightgbm", "lstm", "gpt2") else (["_zs", "_cov_zs", "_ft"] if key == "chronos2" else ["_zs", "_ft"])
        for s in sfx:
            y = ss(task, key + s)
            if not np.isfinite(y).any():
                continue
            ymin = YMIN[task]
            yp = y if ymin is None else np.maximum(y, ymin)
            ax.plot(x, yp, styles[s], color=col, marker=mk, ms=4.5, lw=1.4, label=lab + suffix_label[s],
                    mfc="white" if s.endswith("zs") else col, clip_on=False)
            if ymin is not None:
                clipped += [(i, v, lab + suffix_label[s]) for i, v in enumerate(y) if v < ymin]
    if YMIN[task] is not None:
        ax.set_ylim(YMIN[task], None)
        for i, v, name in clipped:
            print(f"clipped in {task}: {name} at {HL[i]}: {v:.2f}")
    ax.set_xticks(x, HL)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel("Horizon", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(colors=INK, labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Skill score", color=INK)
h, l = axes[0].get_legend_handles_labels()
for hh, ll in zip(*axes[1].get_legend_handles_labels()):
    if ll not in l:
        h.append(hh)
        l.append(ll)
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.savefig(str(STEM) + ".pdf", bbox_inches="tight")
fig.savefig(str(STEM) + ".png", dpi=200, bbox_inches="tight")
print("wrote", STEM)
