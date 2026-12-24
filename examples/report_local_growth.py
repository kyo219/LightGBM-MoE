"""Summarize paired evaluations and verify where the learned experts actually fire."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_local_growth import generate
from lightgbm_moe.local_growth import Linear, fit


def pooled(z, key="rmse", n="test"):
    return np.sqrt(np.average(z[key] ** 2, weights=z[n]))


def report(folder):
    df = pd.read_csv(folder / "confirm.csv", keep_default_na=False, na_values=[""])
    assert len(df) == 865 and not df.duplicated(["task", "fold", "method"]).any()
    rows = []
    for task, group in df.groupby("task"):
        methods = {k: v.sort_values("fold") for k, v in group.groupby("method")}
        a, b = methods["global"], methods["stable"]
        np.testing.assert_array_equal(a.fold, b.fold)
        gain = 100 * (pooled(b) / pooled(a) - 1)
        row = {
            "task": task,
            "folds": len(b),
            **{k: pooled(v) for k, v in methods.items()},
            "pct": gain,
            "active": (b.experts > 0).sum(),
            "fit_ratio": b.seconds.sum() / a.seconds.sum(),
        }
        if b.affected.notna().all():
            # Resample paired synthetic sequences, never individual rows.
            ix = np.random.default_rng(808).integers(len(b), size=(5000, len(b)))
            ratio = np.sqrt(
                (b.rmse.to_numpy()[ix] ** 2).sum(1)
                / (a.rmse.to_numpy()[ix] ** 2).sum(1)
            )
            row["low"], row["high"] = np.quantile(100 * (ratio - 1), [0.025, 0.975])
            for method in ("global", "stable"):
                v = methods[method]
                row[method + "_region"] = pooled(v, "local_rmse", "affected")
                row[method + "_outside"] = np.sqrt(
                    np.average(v.rest_rmse**2, weights=v.test - v.affected)
                )
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False, float_format="%.7g")
    audit = []
    for task in ("dense", "noise"):
        for seed in range(9200, 9220):
            x, y, mask = generate(task, seed)
            m = fit(x[:4000], y[:4000], x[4000:5000], y[4000:5000])
            test = x[5000:]
            err = m.predict(test) - y[5000:]
            expected = df.query(
                'task==@task and fold==@seed and method=="stable"'
            ).iloc[0]
            np.testing.assert_allclose(np.mean(err**2) ** 0.5, expected.rmse, rtol=1e-7)
            row = {"task": task, "fold": seed, "experts": len(m.experts)}
            if m.experts:
                first = m.experts[0]
                active = first.weight(test) > 0.5
                region = mask[5000:]
                removed = err - sum(e.predict(test) for e in m.experts)
                row.update(
                    axis=first.axis,
                    cut=first.cut if isinstance(first, Linear) else np.nan,
                    hits=(region & active).sum(),
                    selected=active.sum(),
                    affected=region.sum(),
                    removed=np.mean(removed**2) ** 0.5,
                    final=np.mean(err**2) ** 0.5,
                )
            audit.append(row)
    pd.DataFrame(audit).to_csv(folder / "audit.csv", index=False)


def plot(folder):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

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
            "text.color": "#152e42",
            "xtick.color": "#345063",
            "ytick.color": "#345063",
        }
    )
    df = pd.read_csv(
        folder / "summary.csv", keep_default_na=False, na_values=[""]
    ).set_index("task")
    z = df.loc[["dense", "xor", "sparse", "two", "noise", "null"]]
    a = pd.read_csv(folder / "audit.csv").query("task=='dense'")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.7, 5.1))
    fig.subplots_adjust(left=0.065, right=0.92, wspace=0.55, bottom=0.18, top=0.70)
    fig.text(0.05, 0.89, "専門家はどこに追加されたか", weight="bold", fontsize=18)
    fig.text(
        0.05,
        0.805,
        "合成データ各20系列   /   右図は全体モデルからのテストRMSE変化率。横線は系列単位の再抽出による中央95%の範囲。",
        color="#435e74",
        fontsize=10,
    )
    for axis in (ax, bx):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=5)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e7ee")
    ax.set_title("6係数が変わる課題で最初に選んだ境界", loc="left", pad=10, fontsize=12)
    ax.axvline(1.5, color="#cb551e", lw=1.6, ls="--", label="真の境界 1.500")
    ax.scatter(a.cut, np.arange(20), s=24, color="#007671")
    ax.set_xlim(1.48, 1.58)
    ax.set_yticks([0, 4, 9, 14, 19], ["1", "5", "10", "15", "20"])
    ax.set_xlabel("特徴量 0 のしきい値", labelpad=8)
    ax.set_ylabel("系列")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    bx.set_title("局所補正の効果（左ほど改善）", loc="left", pad=10, fontsize=12)
    bx.axvline(0, color="#8ca1b3", lw=1)
    for i, r in enumerate(z.itertuples()):
        bx.plot([r.low, r.high], [i, i], lw=2, color="#458880")
        bx.scatter(r.pct, i, s=47, color="#007671" if r.pct else "#758897", zorder=3)
        bx.text(2, i, f"{r.pct:.1f}%", va="center", fontsize=10)
    bx.set_xlim(-34, 10)
    bx.set_ylim(5.5, -0.5)
    bx.set_yticks(
        np.arange(6),
        ["6係数が変化", "XOR", "1係数が変化", "2領域", "ノイズ増加", "変化なし"],
    )
    bx.set_xlabel("RMSE変化率（%）", labelpad=8)
    fig.savefig(folder / "discovery.png", dpi=160)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    report(path)
    plot(path)
