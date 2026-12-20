"""Check the finite-size crossing plots with synthetic correlated trials."""

from pathlib import Path

import numpy as np
import pytest

from ion_erasure.analysis.crossings import analyze
from ion_erasure.analysis.plot_crossings import page


@pytest.mark.parametrize("difference", [False, True])
def test_plot(tmp_path: Path, difference: bool) -> None:
    """Plot one resolved and one unresolved encoding without inventing a crossing."""
    counts = {}
    for enc, lo, hi in [("ground", 160, 190), ("metastable", 330, 380)]:
        for bp in range(lo, hi + 1, 5):
            for n in [72, 144]:
                nerr = 5000 + int((bp - (lo + hi) / 2) * n) if enc == "ground" else 5000
                counts["bb", enc, n, bp] = np.array([10000 - nerr, nerr] + [0] * 11)
    points, estimates = analyze(counts, 200)
    fig = page("bb", points, estimates, (72, 144) if difference else None)
    assert len(fig.axes) == 4
    if difference:
        assert "1.75%" in fig.axes[0].get_title(loc="right")
        assert "Unresolved" in fig.axes[1].get_title(loc="right")
    fig.savefig(tmp_path / "plot.pdf")
    assert (tmp_path / "plot.pdf").stat().st_size > 10000


def test_sensitivity() -> None:
    """Show both ground-state grids and keep probability axes within physical bounds."""
    counts = {}
    for n in (150, 200):
        for enc, lo, hi in [("ground", 60, 100), ("metastable", 190, 225)]:
            for p in range(lo, hi + 1, 5):
                e = 900 + (p - lo) * 2
                counts["mitten", enc, n, p] = np.array([1000 - e, e] + [0] * (n // 5 - 1))
    points, results = analyze(counts, 200)
    fig = page("mitten", points, results, (150, 200), sensitivity=True)
    assert "0.80% to 1.00%" in fig.axes[1].get_title(loc="left")
    assert "0.60% to 0.90%" in fig.axes[0].get_title(loc="left")
    prob = page("mitten", points, results)
    assert all(ax.get_ylim()[1] <= 100 for ax in prob.axes)
