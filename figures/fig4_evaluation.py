"""그림 4: 연도 홀드아웃과 시간순 평가.

행 = 개체, 열 = 예측 기준 주차, 칸 하나 = 표본 하나 (4주 누적 목표가 있는 표본만).
시간순 평가는 2018년 26-29, 30-33, 34-37주를 각각 평가 구간으로 두고,
학습 표본의 향후 4주 목표가 평가 목표와 겹치지 않도록 평가 시작 전 3주를 제외한다.

    python figures/fig4_evaluation.py      -> figures/out/fig4_evaluation.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out" / "fig4_evaluation.png"

plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9
plt.rcParams["hatch.linewidth"] = 0.6

K = 4                                  # 목표 = 다음 4주 누적
TEST_STARTS = [26, 30, 34]             # 평가 구간 시작 주차 (각 4주)
UNUSED, TRAIN, EXCL, TEST = 0, 1, 2, 3
COLORS = ["#efefef", "#c8c8c8", "#ffffff", "#4d4d4d"]
HATCH_EC = "#7a7a7a"

d = pd.read_csv(ROOT / "data" / "samples_summary.csv")
d = d[d.yield_K4_kg.notna()]
d18, d19 = d[d.year == 2018], d[d.year == 2019]


def row_order(df):
    first = df.groupby("plant").week.min().reset_index()
    return {p: i for i, p in enumerate(first.sort_values(["week", "plant"]).plant)}


def grid(df, w0, w1, label_of_week):
    rows = row_order(df)
    g = np.full((len(rows), w1 - w0 + 1), np.nan)
    for p, w in zip(df.plant, df.week):
        g[rows[p], w - w0] = label_of_week(w)
    return g


def draw(ax, g, w0, w1):
    ax.imshow(np.where(np.isnan(g), np.nan, g), cmap=ListedColormap(COLORS), vmin=0, vmax=3,
              aspect="auto", interpolation="nearest",
              extent=[w0 - 0.5, w1 + 0.5, g.shape[0] - 0.5, -0.5])
    excl = np.ma.masked_where(g != EXCL, np.ones_like(g))
    xs = np.arange(w0, w1 + 2) - 0.5
    ys = np.arange(g.shape[0] + 1) - 0.5
    ax.pcolor(xs, ys, excl, hatch="//////", facecolor="none", edgecolor=HATCH_EC, linewidth=0)
    ax.set_xlim(w0 - 0.5, w1 + 0.5)
    ax.set_ylim(g.shape[0] - 0.5, -0.5)
    ax.set_yticks([])
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


W0, W1 = 18, 37
# 1단(약 86 mm) 폭 그대로 싣는 배치: 위 (a) 세 패널, 아래 (b). 축소 없이 글자 8 pt 안팎.
fig = plt.figure(figsize=(3.4, 4.7))
gl = fig.add_gridspec(1, 3, left=0.09, right=0.99, bottom=0.615, top=0.865, wspace=0.14)
gr = fig.add_gridspec(1, 1, left=0.27, right=0.99, bottom=0.215, top=0.455)
axes = [fig.add_subplot(gl[0, i]) for i in range(3)] + [fig.add_subplot(gr[0, 0])]

# (a) 시간순 평가 1-3
for i, (ax, s) in enumerate(zip(axes[:3], TEST_STARTS)):
    def lab(w, s=s):
        if s <= w <= s + 3:
            return TEST
        if w <= s - K:
            return TRAIN
        if w < s:
            return EXCL
        return UNUSED
    draw(ax, grid(d18, W0, W1, lab), W0, W1)
    for b in [s - K + 1, s, s + 4]:
        if W0 < b <= W1:
            ax.axvline(b - 0.5, color="white", lw=1.0)
    ax.set_title(f"평가 {i + 1}\n{s}–{s + 3}주", fontsize=8, linespacing=1.15, pad=3)
    ax.set_xticks([18, 22, 26, 30, 34])
    ax.tick_params(axis="x", labelsize=7.5, pad=2)
    if i == 0:
        ax.set_ylabel("개체 (2018)", fontsize=8.5)
axes[1].set_xlabel("예측 기준 주차", fontsize=8.5)

# (b) 연도 홀드아웃: 2018 학습 위, 2019 평가 아래
ax = axes[3]
Y0 = 13
g18 = grid(d18, Y0, W1, lambda w: TRAIN)
g19 = grid(d19, Y0, W1, lambda w: TEST)
GAP = 10
g = np.full((g18.shape[0] + GAP + g19.shape[0], W1 - Y0 + 1), np.nan)
g[:g18.shape[0]] = g18
g[g18.shape[0] + GAP:] = g19
draw(ax, g, Y0, W1)
ax.text(Y0 - 0.9, g18.shape[0] / 2, f"2018\n{len(d18):,}표본", ha="right", va="center", fontsize=8)
ax.text(Y0 - 0.9, g18.shape[0] + GAP + g19.shape[0] / 2, f"2019\n{len(d19):,}표본",
        ha="right", va="center", fontsize=8)
ax.set_xticks([13, 18, 23, 28, 33])
ax.tick_params(axis="x", labelsize=7.5, pad=2)
ax.set_xlabel("예측 기준 주차", fontsize=8.5)

# 묶음 제목
fig.text(0.54, 0.955, "(a) 시간순 평가 · 2018년", ha="center", va="bottom", fontsize=9)
fig.text(0.54, 0.475, "(b) 연도 홀드아웃", ha="center", va="bottom", fontsize=9)

fig.legend(handles=[Patch(facecolor=COLORS[TRAIN], label="학습"),
                    Patch(facecolor=COLORS[TEST], label="평가"),
                    Patch(facecolor=COLORS[UNUSED], label="미사용"),
                    Patch(facecolor="white", edgecolor=HATCH_EC, hatch="//////",
                          label="목표 구간 중첩 방지 제외")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.54, 0.0),
           fontsize=8, handlelength=1.6, columnspacing=1.4, labelspacing=0.4)
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
print(OUT)
