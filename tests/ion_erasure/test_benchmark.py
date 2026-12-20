"""Check that one command generates all family plots from distinct shot streams."""

import csv
from pathlib import Path

import pytest

import main as program


def test_small_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Process all seven memories with short circuits and no gate errors."""
    monkeypatch.setattr(program, "OUTPUTS", tmp_path)
    result = program.main(["--code", "all", "--shots", "2", "--gate-rate", "0", "--rounds", "1"])
    with result.open() as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 14
    assert len({r["instance"] for r in data}) == 7
    assert len({r["seed"] for r in data}) == 14
    assert all(int(r["failures"]) == 0 for r in data)
    assert len(list(tmp_path.glob("*/figures/*.pdf"))) == 6


def test_wrong_benchmark_args() -> None:
    """Reject mixtures of the full comparison and single-instance options."""
    with pytest.raises(SystemExit):
        program.main(["--code", "all", "--distance", "3"])
