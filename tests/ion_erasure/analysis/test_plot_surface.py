"""Check the surface memory plot destination and encoding."""

from pathlib import Path

from ion_erasure.analysis.plot_surface import plot


def test_save(tmp_path: Path) -> None:
    """Write a separate surface PDF including the supplied run identifier."""
    row = dict(
        code="surface",
        distance="5",
        instance="25_1_5",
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
    assert pdf == tmp_path / "surface" / "figures" / "surface_memory_trial.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")
