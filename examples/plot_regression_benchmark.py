"""Render the six real tasks in a benchmark summary using only the standard library."""

import csv
import sys
from pathlib import Path

LABELS = {
    "bike": "Bike rentals",
    "power": "Electricity demand",
    "turbine": "Gas turbine NOx",
    "concrete": "Concrete strength",
    "airfoil": "Airfoil noise",
    "plant": "Plant output",
}


def render(summary):
    with summary.open(encoding="utf-8") as f:
        data = {r["task"]: r for r in csv.DictReader(f) if r["cap"] == "4096"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 358" role="img">',
        "<title>MoE RMSE changes against a single GBDT and against a constant blend</title>",
        '<rect width="940" height="358" fill="#ffffff" rx="8"/>',
        '<g font-family="Arial, sans-serif" font-size="15" fill="#172b40">',
        '<text x="22" y="32" font-size="20" font-weight="bold">MoE change in RMSE (%)</text>',
        '<text x="918" y="31" text-anchor="end">Lower is better · 4,096-leaf cap</text>',
    ]
    for i, text in enumerate(LABELS.values()):
        y = 103 + i * 35
        if not i % 2:
            svg.append(f'<rect x="14" y="{y - 17}" width="912" height="34" fill="#f2f6fa"/>')
        svg.append(f'<text x="22" y="{y + 5}">{text}</text>')
    for key, left, title, ticks in [
        ("single", 204, "vs single GBDT", [-10, 0, 10, 20, 30]),
        ("fixed", 590, "vs fixed expert weights", [-60, -50, -40, -30, -20, -10, 0]),
    ]:

        def x(value, start=left, domain=ticks):
            return start + (value - domain[0]) * 260 / (domain[-1] - domain[0])

        svg.append(f'<text x="{left}" y="68" font-weight="bold">{title}</text>')
        for t in ticks:
            stroke = "#53697d" if t == 0 else "#d8e2ea"
            svg.append(f'<path d="M{x(t):.1f} 83v213" stroke="{stroke}"/>')
            svg.append(f'<text x="{x(t):.1f}" y="315" text-anchor="middle" font-size="13">{t}</text>')
        for i, name in enumerate(LABELS):
            y = 103 + i * 35
            val, lo, hi = (float(data[name][f"vs_{key}_{k}"]) for k in ("pct", "lo", "hi"))
            color = "#006c67" if val < 0 else "#a83918"
            svg.append(f'<path d="M{x(lo):.1f} {y} H{x(hi):.1f}" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<circle cx="{x(val):.1f}" cy="{y}" r="5" fill="{color}"/>')
            svg.append(f'<text x="{left + 320}" y="{y + 5}" fill="{color}" text-anchor="end">{val:+.2f}</text>')
    svg.append(
        '<text x="22" y="343" font-size="13">Lines show the middle 95% of 2,000 paired block resamples. Each panel has its own scale.</text>'
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    print(render(Path(sys.argv[1])), end="")
