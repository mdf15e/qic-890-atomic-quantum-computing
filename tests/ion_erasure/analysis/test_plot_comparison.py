"""Verify that only compatible sweeps enter a common comparison."""

from pathlib import Path

import pytest

import main as program
from ion_erasure.analysis.plot_comparison import read_sweeps


def test_sweep_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate one vector figure per family and preserve the raw results."""
    monkeypatch.setattr(program, "OUTPUTS", tmp_path)
    inputs = []
    for family, instance in [
        ("surface", []),
        ("bb", ["--instance", "72_12_6"]),
        ("mitten", ["--instance", "150_30_10"]),
    ]:
        path = program.main(["--code", family, *instance, "--shots", "4", "--rounds", "1"])
        inputs.append(path)
    merged = program.main(["--plot", *map(str, inputs)])
    assert read_sweeps([merged]) == read_sweeps(inputs)
    assert len(list(tmp_path.glob("*/figures/*.pdf"))) == 6
    with pytest.raises(ValueError, match="duplicate"):
        read_sweeps(inputs * 2)
    wrong = program.main(["--code", "surface", "--shots", "4", "--rounds", "2"])
    with pytest.raises(ValueError, match="same"):
        read_sweeps([*inputs, wrong])
    partial = program.main(
        ["--code", "surface", "--shots", "4", "--gate-rate", ".02", "--rounds", "1"]
    )
    with pytest.raises(ValueError, match="grid"):
        read_sweeps([*inputs, partial])
