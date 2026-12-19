"""Plot the additional twenty independent visible-regime sequences."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

folder = Path(sys.argv[1])
df = pd.read_csv(folder / "extra.csv")
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(
    f
    for f in ("Hiragino Sans", "Noto Sans CJK JP", "Yu Gothic", "IPAexGothic")
    if f in fonts
)
plt.rcParams.update(
    {
        "font.family": font,
        "font.size": 11,
        "text.color": "#142e43",
        "xtick.color": "#314e62",
        "ytick.color": "#314e62",
    }
)
fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 5.0))
fig.subplots_adjust(left=0.065, right=0.97, top=0.68, bottom=0.16, wspace=0.22)
fig.text(
    0.06,
    0.90,
    "初期分割からの変化と、担当の更新を止めたときの誤差",
    fontsize=18,
    weight="bold",
)
fig.text(
    0.06,
    0.81,
    "合成・手掛かりあり   /   追加20系列   /   全条件で204ラウンドまで木を学習",
    color="#486173",
)
for ax in (a, b):
    ax.grid(axis="y", color="#e1e8ec")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
for i, (name, c) in enumerate(
    zip(
        ["auto", "interaction", "kmeans_features", "shuffle"],
        ["#007a75", "#d15218", "#4259a9", "#8f8393"],
        strict=True,
    )
):
    part = df[df.init == name]
    curve = part[part["mode"] == "step"].groupby("t").train_acc.mean()
    a.plot(curve.index, curve * 100, color=c, lw=2.3, label=name, marker=".", ms=5)
    if i < 2:
        errors = part.groupby("mode").rmse.agg(lambda x: np.sqrt(np.mean(x**2)))
        y = errors[["fixed", "once", "stop10", "stop20", "stop40", "full"]].values
        b.plot(range(6), y, color=c, marker="o", lw=2.3, label=name)
        for j in (0, 5):
            b.text(
                j, y[j] + (0.027 if i else -0.06), f"{y[j]:.3f}", ha="center", color=c
            )
a.set_xscale("log")
a.set_xticks([1, 5, 10, 20, 40, 80, 204], ["1", "5", "10", "20", "40", "80", "204"])
a.minorticks_off()
a.set_ylim(47, 103)
a.set_title("学習行の担当と真の状態の一致率（%）", loc="left", pad=12)
a.set_xlabel("ラウンド（対数目盛）", labelpad=9)
a.legend(frameon=False, ncol=2, loc="center", fontsize=10)
b.set_xticks(range(6), ["固定", "6", "10", "20", "40", "204"])
b.set_ylim(0.71, 1.36)
b.set_xlim(-0.4, 5.4)
b.set_title("204ラウンド後のテストRMSE（低いほど良い）", loc="left", pad=12)
b.set_xlabel("最後に担当を更新したラウンド", labelpad=9)
b.legend(frameon=False, loc="upper right", fontsize=10)
fig.savefig(folder / "learning.png", dpi=155)
