"""Collect matched memory sweeps and draw one figure per family plus comparisons."""

import csv
from datetime import datetime
from itertools import cycle
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from . import plot_bb, plot_mitten, plot_surface
from .plot_common import (
    BLUE,
    FAMILIES,
    GRAY,
    INK,
    RUST,
    TEAL,
    Row,
    description,
    format_axis,
    header,
    label,
    names,
    save,
)
from .plot_resources import plot_resources


def read_sweeps(paths: list[Path]) -> list[Row]:
    """Reject duplicate points, incomplete grids and incompatible decoder settings."""
    rows = []
    columns: list[str] | None = None
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "bit_failures" not in reader.fieldnames:
                raise ValueError("expected BP-OSD memory data")
            if columns is None:
                columns = list(reader.fieldnames)
            if columns != list(reader.fieldnames):
                raise ValueError("different CSV schemas")
            points = list(reader)
            if not points or any(None in p.values() for p in points):
                raise ValueError("empty or incomplete CSV")
            rows.extend(points)
    settings = ("rounds", "shots", "iterations", "osd_order", "flag_prior", "decoder")
    if len({tuple(r[key] for key in settings) for r in rows}) != 1:
        raise ValueError("use the same number of rounds, shots, decoder and flag prior")
    grid: dict[tuple[str, str], set[tuple[str, float]]] = {}
    for r in rows:
        if r["code"] not in FAMILIES or r["decoder"] != "bp-osd":
            raise ValueError("unsupported family or decoder")
        group = grid.setdefault((r["code"], r["instance"]), set())
        key = r["encoding"], float(r["gate_rate"])
        if key in group:
            raise ValueError("duplicate memory point")
        group.add(key)
    rates = {float(r["gate_rate"]) for r in rows}
    expected = {(r["encoding"], x) for r in rows for x in rates}
    if any(points_set != expected for points_set in grid.values()):
        raise ValueError("mismatched gate rate or encoding grid")
    return sorted(
        rows,
        key=lambda r: (
            list(FAMILIES).index(r["code"]),
            int(r["data_ions"]),
            r["encoding"],
            float(r["gate_rate"]),
        ),
    )


def plot_bound(rows: list[Row], root: Path, stamp: str) -> Path:
    """Compare the erasure-only lower bound with observed metastable block failures."""
    families = [code for code in FAMILIES if any(r["code"] == code for r in rows)]
    fig = Figure(figsize=(max(8.6, len(families) * 4.35), 5.6))
    header(fig, "Metastable block failures and the erasure bound", description(rows[0]))
    axes = fig.subplots(1, len(families), squeeze=False)[0]
    for ax, code in zip(axes, families, strict=True):
        group = [r for r in rows if r["code"] == code]
        format_axis(ax, group)
        ax.set_title(FAMILIES[code], color=INK, weight="bold", fontsize=11, pad=9)
        for name, c in zip(names(group), cycle((BLUE, TEAL, RUST, "#985BA4", "#A27B06", INK))):
            data = [r for r in group if r["instance"] == name]
            xs = [float(r["gate_rate"]) for r in data]
            ax.plot(
                xs,
                [float(r["block"]) for r in data],
                "-o",
                color=c,
                ms=4,
                label=label(data[0]).split("   ")[1],
            )
            ax.plot(xs, [float(r["bound"]) for r in data], "--s", color=c, ms=4, mfc="white")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8)
    axes[0].set_ylabel("Block failure probability", color=INK)
    keys = [
        Line2D([], [], color=INK, marker="o", label="BP-OSD"),
        Line2D([], [], color=INK, marker="s", ls="--", mfc="white", label="Estimated lower bound"),
    ]
    fig.legend(
        handles=keys,
        loc="upper left",
        bbox_to_anchor=(0.052, 0.827),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.085, right=0.975, top=0.69, bottom=0.228, wspace=0.28)
    fig.text(
        0.065,
        0.07,
        r"The bound averages $1-2^{-r}$ over flag patterns. "
        r"Here $r$ counts independent logical flips hidden from the syndrome.",
        fontsize=9,
        color=GRAY,
    )
    return save(fig, root, "comparison", "erasure_bound", stamp)


def plot_sweeps(paths: list[Path], outputs: Path) -> Path:
    """Write matched data and create only the figures supported by these runs."""
    rows = read_sweeps(paths)
    stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    folder = outputs / "comparison" / "data"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"matched_{stamp}.csv"
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)
    for family, plotter in (("surface", plot_surface), ("bb", plot_bb), ("mitten", plot_mitten)):
        if group := [r for r in rows if r["code"] == family]:
            print(plotter.plot(group, outputs, stamp))
    metastable = [r for r in rows if r["encoding"] == "metastable"]
    if metastable:
        print(plot_bound(metastable, outputs, stamp))
        if mitten := [r for r in metastable if r["code"] == "mitten"]:
            print(plot_mitten.plot_exposure(mitten, outputs, stamp))
    if len({r["encoding"] for r in rows}) == 2:
        print(plot_resources(rows, outputs, stamp))
    return path
