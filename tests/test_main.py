"""Exercise the main program with both ion encodings."""

import csv
from pathlib import Path

import pytest

import main as program


def test_small_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save reproducible counts and matched physical inputs for both encodings."""
    monkeypatch.setattr(program, "OUTPUTS", tmp_path)
    args = ["--distance", "3", "--gate-rate", "0", "0.02", "--shots", "12", "--seed", "1"]
    path = program.main(args)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert all(int(row["failures"]) == 0 for row in rows if float(row["gate_rate"]) == 0)
    assert path.read_bytes() == program.main(args).read_bytes()


@pytest.mark.parametrize(("code", "name"), [("bb", "72_12_6"), ("mitten", "150_30_10")])
def test_ldpc_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, name: str) -> None:
    """Write both encodings with reproducible logical and block outcomes."""
    monkeypatch.setattr(program, "OUTPUTS", tmp_path)
    args = [
        "--code",
        code,
        "--instance",
        name,
        "--gate-rate",
        "0",
        ".01",
        "--rounds",
        "2",
        "--shots",
        "6",
    ]
    path = program.main(args)
    assert path.parent == tmp_path / code / "data"
    assert path.read_bytes() == program.main(args).read_bytes()
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for row in rows:
        assert len(row["bit_failures"].split()) == int(row["logical_bits"])
        assert float(row["marginal"]) <= float(row["block"])
        if float(row["gate_rate"]) == 0:
            assert int(row["failures"]) == 0


@pytest.mark.parametrize(
    "args",
    [
        ["--code", "surface", "--instance", "9_1_3"],
        ["--code", "bb", "--distance", "5"],
        ["--code", "mitten", "--decoder", "mwpm"],
        ["--rounds", "0"],
    ],
)
def test_reject_incompatible_options(args: list[str]) -> None:
    """Reject a wrong family, round count or incompatible decoder."""
    with pytest.raises(SystemExit):
        program.main(args)
