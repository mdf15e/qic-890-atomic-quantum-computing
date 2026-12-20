"""Display the rotated surface-code baseline at each distance."""

from pathlib import Path

from .plot_common import Row, family_figure, save


def plot(rows: list[Row], root: Path, stamp: str) -> Path:
    """Show the failure of the single logical bit of each surface code."""
    fig = family_figure(
        rows,
        "Rotated surface code",
        "Each patch stores one logical bit. A block failure is a wrong logical Z outcome.",
    )
    return save(fig, root, "surface", "surface_memory", stamp)
