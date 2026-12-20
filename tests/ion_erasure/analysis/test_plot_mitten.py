"""Check the mitten memory plot destination and encoding."""

from pathlib import Path

import numpy as np

from ion_erasure.analysis.plot_mitten import exposure, plot


def test_save(tmp_path: Path) -> None:
    """Write a separate mitten PDF including the supplied run identifier."""
    row = dict(
        code="mitten",
        distance="10",
        instance="150_30_10",
        shots="100",
        rounds="12",
        iterations="20",
        osd_order="0",
        encoding="ground",
        gate_rate=".01",
        block=".1",
        low95=".05",
        high95=".17",
    )
    pdf = plot([row], tmp_path, "trial")
    assert pdf == tmp_path / "mitten" / "figures" / "mitten_memory_trial.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")


def test_exposure() -> None:
    """Twelve independent gates are two independent groups of six."""
    p = np.array([0, 0.001, 0.1])
    assert np.allclose(exposure(p, 12), 1 - (1 - exposure(p, 6)) ** 2)
