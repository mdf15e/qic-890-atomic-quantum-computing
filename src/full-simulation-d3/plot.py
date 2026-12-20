"""Plot the logical failure probability and the paired change for each encoding."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

STYLES = (
    ("stim", "Stim", "#59687f", "o"),
    ("pauli", "Qulacs · completed CNOT + Pauli", "#b54b15", "s"),
    ("interrupted", "Qulacs · interrupted MS", "#00746b", "D"),
)


def comparison(rows: list[dict[str, str]]) -> Figure:
    """Show exact marginal intervals and conservative intervals for the paired difference."""
    ordered = sorted(rows, key=lambda r: float(r["gate_rate"]))
    if not ordered or len({(r["encoding"], r["shots"], r["stim_shots"]) for r in ordered}) != 1:
        raise ValueError("expected one encoding and fixed trial counts per figure")
    first = ordered[0]
    labels = [f"{100 * float(r['gate_rate']):.5g}" for r in ordered]
    x = np.arange(len(labels))
    fig = Figure(figsize=(8.3, 6.1), facecolor="white")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1.65, 1))
    fig.subplots_adjust(top=0.8, bottom=0.17, left=0.125, right=0.97, hspace=0.14)
    name = "Ground-state" if first["encoding"] == "ground" else "Metastable"
    fig.text(
        0.05,
        0.935,
        f"{name} qubits   /   distance-three surface code",
        color="#152f44",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.05,
        0.89,
        f"Logical Z memory over three rounds    ·    {int(first['shots']):,} paired trials"
        f" and {int(first['stim_shots']):,} Stim trials per point",
        fontsize=10,
        color="#475569",
    )
    for i, (key, text, color, marker) in enumerate(STYLES):
        y, low, high = values(ordered, key)
        top.errorbar(
            x + (i - 1) * 0.15,
            y,
            yerr=np.vstack((y - low, high - y)),
            label=text,
            color=color,
            fmt=marker,
            ms=5,
            elinewidth=1.2,
            capsize=3,
        )
    top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=3, fontsize=9)
    top.set_ylabel("Logical failure (%)")
    # Leave space for markers and confidence limits at zero failures.
    top.set_ylim(bottom=-0.04 * top.get_ylim()[1])
    y, low, high = values(ordered, "delta")
    bottom.axhline(0, color="#72859a", ls="--", lw=1)
    bottom.errorbar(
        x,
        y,
        yerr=np.vstack((y - low, high - y)),
        fmt="o",
        color="#643699",
        ms=5,
        elinewidth=1.2,
        capsize=3,
    )
    bottom.set_ylabel("Interrupted − Pauli\n(percentage points)")
    bottom.set_xlabel("Two-ion gate fault probability (%)", labelpad=7)
    bottom.set_xticks(x, labels)
    bottom.set_xlim(-0.45, len(labels) - 0.55)
    for ax in (top, bottom):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dfe6ed", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    fig.text(
        0.05,
        0.035,
        "Each bar shows a 95% interval. The lower panel uses paired trials in which only one model failed.",
        color="#475569",
        fontsize=9,
    )
    return fig


def values(rows: list[dict[str, str]], key: str) -> np.ndarray:
    """Read a probability or difference and its confidence limits in percentage units."""
    return 100 * np.array(
        [[float(row[key + suffix]) for row in rows] for suffix in ("", "_low95", "_high95")]
    )


def plot_results(path: Path, root: Path) -> list[Path]:
    """Render separate vector PDFs for ground and metastable encodings from one sweep."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row.get("encoding") not in ("ground", "metastable") for row in rows):
        raise ValueError("expected a nonempty distance-three comparison file")
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figures = []
    for encoding in sorted({r["encoding"] for r in rows}):
        figure = comparison([r for r in rows if r["encoding"] == encoding])
        output = folder / f"{encoding}_{path.stem}.pdf"
        figure.savefig(output)
        figures.append(output)
    return figures
