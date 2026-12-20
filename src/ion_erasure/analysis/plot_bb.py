"""Display finite-memory failures for bivariate bicycle codes."""

from pathlib import Path

from .plot_common import Row, family_figure, save


def plot(rows: list[Row], root: Path, stamp: str) -> Path:
    """Compare the two encodings for the weight-six check schedules."""
    fig = family_figure(
        rows,
        "Bivariate bicycle codes",
        "Each check uses six CNOTs. A block fails if any of the 12 logical Z outcomes is wrong.",
    )
    return save(fig, root, "bb", "bb_memory", stamp)
