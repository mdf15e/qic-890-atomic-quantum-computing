"""Check resource comparisons against a small surface-code patch."""

from pathlib import Path

from ion_erasure.analysis.plot_resources import plot_resources


def test_resource_table(tmp_path: Path) -> None:
    """Render zero counts alongside nonzero estimates for the same code."""
    base = dict(
        code="surface",
        distance="3",
        rounds="3",
        shots="100",
        iterations="20",
        osd_order="0",
        gate_rate=".01",
        ions="17",
        logical_bits="1",
    )
    path = plot_resources(
        [
            dict(base, encoding="ground", block=".15", marginal=".15"),
            dict(base, encoding="metastable", block="0", marginal="0"),
        ],
        tmp_path,
        "trial",
    )
    assert path.read_bytes().startswith(b"%PDF")
