"""Draw separate code panels with comparable scales and exact block intervals."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

Row = dict[str, str]
INK = "#172F48"
GRAY = "#475D70"
BLUE = "#305AAC"
TEAL = "#00796F"
RUST = "#B34D20"
FAMILIES = {"surface": "Surface", "bb": "BB", "mitten": "Mitten"}
STYLES = {"ground": (RUST, "o", "--"), "metastable": (TEAL, "s", "-")}


def names(rows: list[Row]) -> list[str]:
    """Order code instances by data size within a family."""
    return sorted({r["instance"] for r in rows}, key=lambda s: int(s.split("_")[0]))


def label(row: Row) -> str:
    """Identify the code independently of its encoding."""
    if row["code"] == "surface":
        return f"Surface   d = {row['distance']}"
    return FAMILIES[row["code"]] + "   [[" + row["instance"].replace("_", ", ") + "]]"


def description(row: Row) -> str:
    """State what one plotted trial measures and which decoder was used."""
    return (
        f"Logical Z memory   /   {row['rounds']} rounds   /   {int(row['shots']):,} shots per point"
        f"   /   BP-OSD-{row['osd_order']}   /   {row['iterations']} BP iterations max."
    )


def header(fig: Figure, title: str, detail: str) -> None:
    """Separate the scientific question from the run parameters."""
    fig.text(0.065, 0.94, title, fontsize=16, weight="bold", color=INK, va="top")
    fig.text(0.065, 0.87, detail, fontsize=9.5, color=GRAY, va="top")


def save(fig: Figure, root: Path, family: str, stem: str, stamp: str) -> Path:
    """Write a timestamped vector PDF to the corresponding figure directory."""
    folder = root / family / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}_{stamp}.pdf"
    fig.savefig(path, format="pdf", facecolor="white")
    return path


def format_axis(ax: Axes, rows: list[Row]) -> None:
    """Use a common gate probability axis and remove redundant framing."""
    xs = sorted({float(r["gate_rate"]) for r in rows})
    if min(xs) > 0:
        ax.set_xscale("log")
        ax.set_xlim(min(xs) / 1.14, max(xs) * 1.14)
    if len(xs) <= 9:
        ax.set_xticks(xs)
    else:
        ax.set_xticks([xs[i] for i in np.linspace(0, len(xs) - 1, 7, dtype=int)])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", alpha=0.24, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", which="both", labelsize=9, length=0, pad=5, colors=GRAY)
    ax.set_xlabel("Two-ion gate fault probability (%)", color=INK, labelpad=7)


def measured(ax: Axes, rows: list[Row], encoding: str) -> None:
    """Plot block failure with binomial intervals and upper limits for zero counts."""
    data = sorted(
        (r for r in rows if r["encoding"] == encoding), key=lambda r: float(r["gate_rate"])
    )
    if not data:
        return
    x, y, lo, hi = np.array(
        [[float(r[key]) for r in data] for key in ("gate_rate", "block", "low95", "high95")]
    )
    color, marker, ls = STYLES[encoding]
    ok = y > 0
    ax.plot(x, np.where(ok, y, np.nan), ls, color=color, lw=1.7)
    ax.errorbar(
        x[ok],
        y[ok],
        yerr=np.array([y[ok] - lo[ok], hi[ok] - y[ok]]),
        color=color,
        fmt=marker,
        ms=5,
        capsize=2,
        elinewidth=1,
        mec="white",
        mew=0.65,
    )
    offset = -4 if encoding == "ground" else 4
    for p, limit in zip(x[~ok], hi[~ok], strict=True):
        ax.annotate(
            "▼",
            (p, limit),
            xytext=(offset, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            color=color,
            fontsize=9,
        )


def family_figure(rows: list[Row], title: str, subtitle: str) -> Figure:
    """Compare ground and metastable failure probabilities panel by panel."""
    ids = names(rows)
    fig = Figure(figsize=(max(8.5, 4.3 * len(ids)), 5.55))
    header(fig, title, description(rows[0]))
    axes = fig.subplots(1, len(ids), squeeze=False, sharey=True)[0]
    floor = min(float(r["low95"]) if float(r["block"]) else float(r["high95"]) for r in rows)
    for ax, name in zip(axes, ids, strict=True):
        group = [r for r in rows if r["instance"] == name]
        ax.set_title(label(group[0]), color=INK, fontsize=11, weight="bold", pad=11)
        format_axis(ax, rows)
        ax.set_yscale("log")
        ax.set_ylim(min(0.0001, floor * 0.7), 1.45)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 100:g}%"))
        ax.yaxis.set_minor_locator(NullLocator())
        for encoding in STYLES:
            measured(ax, group, encoding)
    axes[0].set_ylabel("Block failure probability", color=INK)
    keys = [
        Line2D([], [], color=c, marker=m, ls=ls, label=e.title())
        for e, (c, m, ls) in STYLES.items()
        if any(r["encoding"] == e for r in rows)
    ]
    fig.legend(
        handles=keys,
        loc="upper left",
        bbox_to_anchor=(0.052, 0.827),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.text(0.065, 0.084, subtitle, color=INK, fontsize=9)
    fig.text(
        0.065,
        0.04,
        "Bars show exact 95% intervals.  ▼ marks the upper endpoint for zero failures.",
        fontsize=9,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.112, right=0.976, top=0.69, bottom=0.225, wspace=0.14)
    return fig
