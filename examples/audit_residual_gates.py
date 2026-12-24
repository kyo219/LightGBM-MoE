"""Isolate the value of rebuilding the gate proposals after each joint fit."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_rediscovery import overlapping
from lightgbm_moe import residual


def best_iou(gates, x, z, target):
    # With a shared linear term, a split and its complement span the same basis.
    scores = []
    for gate in gates:
        group = gate.weight(x, z) > 0.5
        for side in (group, ~group):
            scores.append((side & target).sum() / max(1, (side | target).sum()))
    return max(scores, default=0.0)


def compare(seed):
    x, y, weak, (a, b, c, t) = overlapping(seed)
    propose = residual._propose
    initial = []

    def frozen(*args, stage):
        if stage == 0:
            initial.extend(propose(*args, stage=stage))
        for gate in initial:
            if stage < 2 or gate.kind in ("tree", "axis", "region"):
                yield gate

    def fit():
        return residual._fit_experts(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            lookahead=False,
        )

    # Restrict the intervention to proposal generation in this serial experiment.
    # Disable cut revisions in both arms so the frozen set really stays fixed.
    def unchanged(gates, x, z, y, beta):
        return gates, beta

    with patch.object(residual, "_revisit", unchanged):
        with patch.object(residual, "_propose", frozen):
            fixed = fit()
        updated = fit()
    for key in ("gate", "growth_rmse"):
        assert [h[key] for h in fixed.history[:1]] == [
            h[key] for h in updated.history[:1]
        ]
    z = residual._design(x[t], updated.center, updated.scale)
    row = {"seed": seed, "initial_iou": best_iou(initial, x[t], z, weak[t])}
    for name, model in (("frozen", fixed), ("rescan", updated)):
        # Measure discovery before any subsequent activation calibration.
        prediction = model.predict(x[t], calibrated=False)
        row[name] = np.sqrt(np.mean((prediction - y[t]) ** 2))
        row[name + "_iou"] = best_iou(model.gates, x[t], z, weak[t])
        row[name + "_path"] = "|".join(g.kind for g in model.gates)
    assert row["frozen_iou"] <= row["initial_iou"]
    return row


def plot(frame, filename):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5))
    fig.subplots_adjust(left=0.075, right=0.96, top=0.70, bottom=0.21, wspace=0.32)
    fig.text(0.038, 0.89, "Finding a second, weaker region", weight="bold", size=18)
    fig.text(
        0.038,
        0.81,
        "Each line pairs the same test rows. Both models refit all coefficients after each new gate.",
        size=11,
    )
    for ax, match in zip(axes, (True, False), strict=True):
        suffix = "_iou" if match else ""
        vals = frame[["frozen" + suffix, "rescan" + suffix]].to_numpy()
        metric = np.median(vals, axis=0) if match else np.sqrt(np.mean(vals**2, axis=0))
        ax.plot([0, 1], vals.T, color="#86a8bc", alpha=0.45, lw=1)
        ax.plot([0, 1], metric, color="#133e4a", lw=2.5)
        ax.scatter([0, 1], metric, c=["#3d6193", "#06766a"], s=70, zorder=3)
        for x, value in enumerate(metric):
            ax.annotate(
                f"{value:.3f}",
                (x, value),
                xytext=(-9 if x == 0 else 9, 0),
                textcoords="offset points",
                weight="bold",
                ha="right" if x == 0 else "left",
                va="center",
                color="#133e4a",
                fontsize=11,
            )
        ax.set(
            xlim=(-0.4, 1.4),
            xticks=[0, 1],
            xticklabels=["First gates only", "Rescan"],
            ylim=(-0.05, 1.05) if match else (0, np.ceil(vals.max())),
        )
        ax.set_title(
            "Region overlap (IoU)  ·  Higher is better"
            if match
            else "Test RMSE  ·  Lower is better",
            loc="left",
            fontsize=12,
            weight="bold",
            pad=12,
        )
        ax.grid(axis="y", alpha=0.20)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
    fig.text(
        0.038,
        0.05,
        "40 synthetic series with overlapping effects. Bold values show median IoU and pooled RMSE. Region labels are used only for scoring.",
        size=9,
    )
    fig.savefig(filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=14000)
    args = parser.parse_args()
    frame = pd.DataFrame(compare(i) for i in range(args.start, args.start + 40))
    frame.to_csv(args.out, index=False, float_format="%.10g")
    plot(frame, args.out.with_suffix(".png"))
    print(np.sqrt(frame[["frozen", "rescan"]].pow(2).mean()))
    print(frame[["initial_iou", "frozen_iou", "rescan_iou"]].median())
    missed = frame.initial_iou < 0.2
    print("Recovered", (frame.rescan_iou[missed] > 0.5).sum(), "of", missed.sum())
