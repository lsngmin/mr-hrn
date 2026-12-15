"""Fig. 3: records of one plant and the sample definition (w = 22).

Top: 15-minute greenhouse temperature. Middle: weekly stem diameter.
Bottom: weekly harvested truss weight. The shaded span is the input of the
sample at week w (w-2 .. w); the target is the harvest of weeks w+1 .. w+4.

    python figures/fig3_sample.py      -> figures/out/fig3_sample.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "out" / "fig3_sample.png"

plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

PLANT, W, L, K = "17_17_230", 22, 3, 4
W0, W1 = W - L + 1, W + K                    # weeks shown: 20 .. 26

d = np.load(ROOT / "data" / "mrhan_dataset.npz", allow_pickle=True)
rows = {int(w): i for i, (p, w) in enumerate(zip(d["plant_train"], d["week_train"])) if p == PLANT}
s = pd.read_csv(ROOT / "data" / "samples_summary.csv")
s = s[(s.year == 2018) & (s.plant == PLANT)].set_index("week")

fig, axes = plt.subplots(3, 1, figsize=(3.4, 3.2), sharex=True,
                         gridspec_kw=dict(height_ratios=[2, 1, 1.2], hspace=0.12))
weeks = range(W0, W1 + 1)

# temperature: channel 0, 7 days x 96 slots per week
t = np.concatenate([d["X_train"][rows[w], :, :, 0].ravel() for w in weeks])
axes[0].plot(W0 + np.arange(len(t)) / (7 * 96), t, color="black", lw=0.4)
axes[0].set_ylabel("온도 (°C)")
axes[0].text((W0 + W + 1) / 2, 0.97, "입력 (w-2 ~ w)", ha="center", va="top",
             transform=axes[0].get_xaxis_transform(), fontsize=7.5)
axes[0].text((W + 1 + W1 + 1) / 2, 0.97, "목표 (w+1 ~ w+4)", ha="center", va="top",
             transform=axes[0].get_xaxis_transform(), fontsize=7.5)
axes[0].set_title(f"개체 하나의 자료와 표본 정의 (w = {W})", fontsize=8.5)

# stem diameter: one measurement per week
axes[1].plot([w + 0.5 for w in weeks], [s.stem_diameter_mm[w] for w in weeks], "o",
             mfc="white", mec="black", ms=4.5)
axes[1].set_ylabel("줄기 직경\n(mm)")
axes[1].set_ylim(9.8, 15.8)

# weekly harvest: yield_K1 of week w-1 is the harvest of week w
h = [s.yield_K1_kg[w - 1] for w in weeks]
axes[2].bar([w + 0.5 for w in weeks], h, width=0.8, color="#888888", edgecolor="black", lw=0.5)
axes[2].set_ylabel("주 수확\n(kg)")
axes[2].set_xlabel("주차")
axes[2].set_xlim(W0, W1 + 1)
axes[2].set_xticks(list(weeks))

for ax in axes:
    ax.axvspan(W0, W + 1, color="#ebebeb", zorder=0)
    ax.axvline(W + 1, color="black", lw=0.7, ls="--")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.02)
print(OUT)
