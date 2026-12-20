"""Plot mitten performance and unequal exposure to flagged gate faults."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .plot_common import BLUE, GRAY, INK, RUST, Row, family_figure, format_axis, header, save


def plot(rows: list[Row], root: Path, stamp: str) -> Path:
    """Compare the encodings for each weight-nine check schedule."""
    fig = family_figure(
        rows,
        "Mitten codes",
        "Each check uses nine CNOTs. A block fails if any logical Z outcome is wrong.",
    )
    return save(fig, root, "mitten", "mitten_memory", stamp)


def exposure(flag: np.ndarray, degree: int) -> np.ndarray:
    """Compute the chance of at least one flagged incident CNOT per data ion per round."""
    return -np.expm1(degree * np.log1p(-flag))


def plot_exposure(rows: list[Row], root: Path, stamp: str) -> Path:
    """Compare the two data degrees at the simulated physical gate probabilities."""
    rates = {
        float(r["gate_rate"]): float(r["gate_flag"]) for r in rows if r["encoding"] == "metastable"
    }
    x = np.array(sorted(rates))
    flags = np.array([rates[p] for p in x])
    fig = Figure(figsize=(8.4, 5.1))
    header(
        fig,
        "Flagged gates on a mitten data ion",
        "Metastable encoding   /   one check round   /   independent gate flags",
    )
    ax = fig.subplots()
    format_axis(ax, rows)
    for d, c, marker, text in [
        (12, RUST, "s", "Block 5   ·   12 CNOTs"),
        (6, BLUE, "o", "Blocks 1–4   ·   6 CNOTs"),
    ]:
        ax.plot(x, exposure(flags, d), color=c, lw=2, marker=marker, label=text)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Probability of at least one flag", color=INK)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.subplots_adjust(left=0.14, right=0.965, top=0.77, bottom=0.23)
    fig.text(
        0.065,
        0.055,
        r"For $w$ incident CNOTs, the probability is $1-(1-p_{\rm flag})^w$.  Each block contains $n/5$ data ions.",
        color=GRAY,
        fontsize=10,
    )
    return save(fig, root, "mitten", "mitten_exposure", stamp)
