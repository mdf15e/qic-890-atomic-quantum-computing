"""Plot fixed-duration error probabilities and their differences near crossings."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .crossings import Row, analyze, pool, write_csv

COLORS = ["#24649A", "#C35119", "#008074"]
INK = "#182B43"
MUTED = "#456077"
NAMES = {"bb": "Bivariate bicycle codes", "mitten": "Mitten codes"}


def panel(ax: Axes, rows: list[Row], metric: str, fit: Row | None) -> None:
    """Draw probabilities for each size or their difference and the fitted zero."""
    sizes = sorted({int(r["n"]) for r in rows})
    curve = {}
    x = np.array(sorted({float(r["gate_pct"]) for r in rows}))
    for j, n in enumerate(sizes):
        by_rate = {float(r["gate_pct"]): r for r in rows if r["n"] == n}
        y = np.array([float(by_rate[p][metric]) for p in x]) * 100
        se = np.array([float(by_rate[p][metric + "_se"]) for p in x]) * 100
        curve[n] = y, se
        if fit is None:
            ax.errorbar(
                x,
                y,
                1.96 * se,
                color=COLORS[j],
                marker="os^"[j],
                markersize=5.2,
                markeredgecolor="white",
                markeredgewidth=0.65,
                capsize=2.4,
                linestyle=["-", "--", "-."][j],
                linewidth=1.4,
                elinewidth=1,
            )
    if fit is not None:
        small, se_a = curve[sizes[0]]
        large, se_b = curve[sizes[-1]]
        delta = large - small
        ax.axhline(0, color=INK, linewidth=0.9)
        if fit["status"] == "resolved":
            ax.axvspan(float(fit["low95_pct"]), float(fit["high95_pct"]), color="#D0EDE8", zorder=0)
            ax.axvline(float(fit["crossing_pct"]), color=COLORS[2], ls="--", lw=1)
        line = np.polyval(np.polyfit(x, delta, 1), x)
        ax.plot(x, line, color=COLORS[1], linewidth=1.7)
        ax.errorbar(
            x,
            delta,
            1.96 * np.hypot(se_a, se_b),
            color=COLORS[0],
            fmt="o",
            markersize=5,
            elinewidth=1,
            capsize=2.6,
        )
    else:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=2))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.set_facecolor("#F7F9FC")
    ax.grid(axis="y", color="#DAE1EC", lw=0.6)
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.margins(x=0.055, y=0.18)
    if fit is None:
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(0, lo), min(100, hi))


def page(
    family: str,
    points: list[Row],
    results: list[Row],
    pair: tuple[int, int] | None = None,
    sensitivity: bool = False,
) -> Figure:
    """Compare both encodings on their respective local gate-rate grids."""
    differences = pair is not None
    fig = Figure(figsize=(11, 8.4))
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.751, bottom=0.16, wspace=0.20, hspace=0.46)
    points = [r for r in points if r["family"] == family and (pair is None or r["n"] in pair)]
    sizes = sorted({int(r["n"]) for r in points})
    heading = f"{NAMES[family]}    /    12 rounds    /    BP and OSD-0"
    fig.text(0.047, 0.949, heading, fontsize=11, color=MUTED)
    title = (
        "Where the larger code loses its advantage"
        if differences
        else "Block and bit error probabilities"
    )
    if sensitivity:
        title = "Ground-state crossings depend on the fit range"
    fig.text(0.047, 0.891, title, color=INK, fontsize=20, weight="bold")
    if differences:
        desc = f"Error probability for {sizes[-1]} data ions minus that for {sizes[0]}, in percentage points. Negative values favor the larger code."
        fig.text(0.047, 0.843, desc, color=MUTED, fontsize=11)
    else:
        handles = []
        for j, n in enumerate(sizes):
            k = next(r["k"] for r in points if r["family"] == family and r["n"] == n)
            label = f"{n} data ions, {k} logical bits"
            line = ["-", "--", "-."][j]
            key = Line2D([], [], label=label, color=COLORS[j], marker="os^"[j], ls=line)
            handles.append(key)
        layout = dict(
            bbox_to_anchor=(0.034, 0.879), loc="upper left", frameon=False, labelcolor=INK
        )
        fig.legend(handles=handles, ncol=len(sizes), **layout)
    for i, metric in enumerate(["block", "bit"]):
        for j, encoding in enumerate(["ground", "metastable"]):
            ax = axes[i, j]
            window = "follow_up" if sensitivity and j == 1 else "common"
            if sensitivity:
                encoding = "ground"
            fit = next(
                r
                for r in results
                if r["window"] == window
                and r["family"] == family
                and r["encoding"] == encoding
                and r["metric"] == metric
                and r["n_small"] == sizes[0]
                and r["n_large"] == sizes[-1]
            )
            low, high = float(fit["fit_low_pct"]), float(fit["fit_high_pct"])
            group = [
                r
                for r in points
                if r["encoding"] == encoding and low <= float(r["gate_pct"]) <= high
            ]
            panel(ax, group, metric, fit if differences else None)
            name = "Ground state" if j == 0 else "Metastable state"
            if sensitivity:
                name = f"{low:.2f}% to {high:.2f}%"
            heading = f"{name}    /    {metric} error"
            ax.set_title(heading, loc="left", color=INK, weight="bold", fontsize=11, pad=10)
            if differences:
                label = (
                    f"{fit['crossing_pct']:.2f}%  [{fit['low95_pct']:.2f}, {fit['high95_pct']:.2f}]"
                    if fit["status"] == "resolved"
                    else "Unresolved"
                )
                ax.set_title(label, loc="right", color=COLORS[2], fontsize=10, pad=10)
            if i == 1:
                ax.set_xlabel("Gate error probability", fontsize=10, color=INK, labelpad=7)
    details = (
        "Orange lines fit the differences locally. Shading marks 95% bootstrap intervals for the crossings."
        if differences
        else "Each marker estimates the probability of at least one bit error (top) or an error on a random logical bit (bottom)."
    )
    if sensitivity:
        details = "Right panels use 10,000 trials per point. The bit error difference is already near zero at 0.80%, so this fit cannot locate its crossing."
    fig.text(0.047, 0.062, details, color=INK, fontsize=10)
    bars = "Bars show approximate 95% sampling intervals. We resample whole blocks at each gate error probability, code size and encoding."
    fig.text(0.047, 0.033, bars, color=MUTED, fontsize=9)
    return fig


def main() -> None:
    """Save the pooled counts, fits and a separate report for each family."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    points, estimates = analyze(pool(args.files))
    if not estimates:
        parser.error("at least two sizes are required")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "points.csv", points)
    write_csv(args.out / "crossings.csv", estimates)
    for family in sorted({str(r["family"]) for r in estimates}):
        with PdfPages(args.out / f"{family}_crossings.pdf") as pdf:
            pdf.savefig(page(family, points, estimates))
            sizes = sorted({int(r["n"]) for r in points if r["family"] == family})
            for pair in sorted(combinations(sizes, 2), key=lambda p: p[0] - p[1]):
                pdf.savefig(page(family, points, estimates, pair))
            if any(r["family"] == family and r["window"] == "follow_up" for r in estimates):
                pdf.savefig(page(family, points, estimates, (150, 200), sensitivity=True))


if __name__ == "__main__":
    main()
