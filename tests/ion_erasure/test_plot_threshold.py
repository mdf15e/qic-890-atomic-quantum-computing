"""Check aggregation, finite-distance crossings, and confidence-interval plots."""

from pathlib import Path

import pytest

from ion_erasure.plot_threshold import Counts, crossings, plot, read_counts


def test_curve_crossing() -> None:
    """Linearly interpolated probabilities cross halfway between the two sampled rates."""
    small = {0.01: Counts(2, 10), 0.03: Counts(3, 10)}
    large = {0.01: Counts(1, 10), 0.03: Counts(4, 10)}
    assert crossings(small, large) == pytest.approx([0.02])


def test_plot_saved_counts(tmp_path: Path) -> None:
    """Pool independent samples and render a PDF including points with zero failures."""
    path = tmp_path / "counts.csv"
    path.write_text(
        "encoding,gate_rate,distance,shots,failures,seed\n"
        "ground,0.01,3,10,0,1\nground,0.01,3,10,0,2\n"
    )
    assert read_counts([path])["ground", 3][0.01] == Counts(0, 20)
    pdf = tmp_path / "test.pdf"
    plot([path], pdf)
    assert pdf.read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError, match="repeated"):
        read_counts([path, path])
