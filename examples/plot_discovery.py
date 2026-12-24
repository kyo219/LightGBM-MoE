"""Inspect the held-out trajectories of the delayed split from equal weights."""

import sys
from pathlib import Path

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from residual_discovery import grow
from switching_tasks import load


def trajectory(fold):
    d = load("visible", fold)
    x = np.column_stack([d.x, (d.x[:, 2] > 0).astype(float)])
    y = d.y + 200 * x[:, -1]
    a, b = d.splits[0].train, d.splits[0].test
    rows = []
    for method, checks in [("baseline", ()), ("probe", (16, 40, 80))]:
        params = {
            "boosting": "mixture",
            "objective": "regression",
            "mixture_init": "kmeans_features",
            "seed": 917,
            "verbosity": -1,
            "num_threads": 1,
            "force_col_wise": True,
            "num_leaves": 8,
            "min_data_in_leaf": 5,
            "learning_rate": 0.15,
            "num_iterations": 204,
        }
        m = lgb.Booster(params, lgb.Dataset(x[a], label=y[a]))
        grow(m, x[a], y[a], 204, np.full(len(a), 0.5), checks)
        r = m.get_responsibilities()[:, 1]
        reverse = np.mean((r > 0.5) == d.state[a]) < 0.5
        for t in (
            16,
            24,
            32,
            40,
            41,
            42,
            45,
            50,
            55,
            60,
            70,
            80,
            100,
            120,
            150,
            180,
            204,
        ):
            p = m.predict_regime_proba(x[b], num_iteration=t)[:, 1]
            if reverse:
                p = 1 - p
            if t <= 40 or method == "baseline":
                np.testing.assert_allclose(p, 0.5, atol=1e-12)
            err = m.predict(x[b], num_iteration=t) - y[b]
            rows.append(
                {
                    "fold": fold,
                    "method": method,
                    "t": t,
                    "mse": np.mean(err**2),
                    "weight": np.mean(np.where(d.state[b], p, 1 - p)),
                }
            )
    return rows


def plot(df, folder):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        f
        for f in ("Hiragino Sans", "Noto Sans CJK JP", "Yu Gothic", "IPAexGothic")
        if f in fonts
    )
    plt.rcParams.update({"font.family": font, "font.size": 11, "text.color": "#19334a"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.0))
    fig.subplots_adjust(left=0.075, right=0.96, top=0.65, bottom=0.17, wspace=0.25)
    fig.text(
        0.055,
        0.88,
        "40ラウンドまで同じ予測をしていた専門家が、そこから分かれる",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.055,
        0.79,
        "強い共通の変化を加えた合成データ 10系列  /  初期担当は全行50対50  /  帯は分担を誘導した期間",
        color="#536b81",
    )
    for ax in (a, b):
        ax.axvspan(40, 50, color="#ffedc6")
        ax.grid(axis="y", color="#dce3e8")
        ax.spines[:].set_visible(False)
        ax.set_xticks([20, 40, 80, 120, 160, 204])
        ax.set_xlabel("学習ラウンド")
        ax.tick_params(length=0, pad=5)
    for key, name, color in [
        ("baseline", "通常", "#71859a"),
        ("probe", "残差から分担を探索", "#007a71"),
    ]:
        s = df[df.method == key].groupby("t")[["weight", "mse"]].mean()
        a.plot(s.index, s.weight * 100, color=color, lw=2.6, label=name)
        b.plot(s.index[2:], s.mse.iloc[2:] ** 0.5, color=color, lw=2.6)
    a.set_title(
        "真の状態に対応する専門家への平均重み（%）", loc="left", fontsize=11, pad=10
    )
    b.set_title("テストRMSE（32ラウンド以降）", loc="left", fontsize=11, pad=10)
    a.legend(frameon=False, loc="center right")
    fig.savefig(folder / "late.png", dpi=150)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    df = pd.DataFrame([row for f in range(300, 310) for row in trajectory(f)])
    expected = pd.read_csv(folder / "late.csv").query(
        "init=='uniform' and method in ['baseline','probe']"
    )
    np.testing.assert_allclose(
        df.query("t==204").mse.to_numpy() ** 0.5, expected.rmse.to_numpy()
    )
    df.to_csv(folder / "trajectory.csv", index=False)
    plot(df, folder)
