"""Check the bb memory plot destination and encoding."""

from pathlib import Path

from ion_erasure.analysis.plot_bb import plot


def test_save(tmp_path: Path) -> None:
    """Write a separate bb PDF including the supplied run identifier."""
    row = dict(
        code="bb",
        distance="6",
        instance="72_12_6",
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
    assert pdf == tmp_path / "bb" / "figures" / "bb_memory_trial.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")
