"""Exercise the command-line sweep and CSV outputs."""

import csv
from importlib import import_module
from pathlib import Path

import pytest

program = import_module("src.full-simulation-d3.main")


def test_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write paired counts, separate seed streams and one plot per encoding."""
    monkeypatch.setattr(program, "OUTPUTS", tmp_path)
    args = ["--encoding", "ground", "metastable", "--gate-rate", "0.01", "--shots", "4"]
    path = program.main(args)
    assert path.parent == tmp_path / "data"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["encoding"] for r in rows} == {"ground", "metastable"}
    assert rows[0]["seed"] != rows[1]["seed"]
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 2
    assert program.main(["--plot", str(path)]) == path


@pytest.mark.parametrize(
    "args",
    [["--shots", "0"], ["--gate-rate", "-0.5"], ["--workers", "0"], ["--gate-rate", ".01", ".01"]],
)
def test_cli_rejects_invalid_points(args: list[str]) -> None:
    """Invalid requests fail before starting the trajectory sweep."""
    with pytest.raises(SystemExit):
        program.main(args)
