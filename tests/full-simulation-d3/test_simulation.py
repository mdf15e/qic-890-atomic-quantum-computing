"""Validate paired estimates, flags, and agreement with the Clifford reference."""

from importlib import import_module

import pytest

simulation = import_module("src.full-simulation-d3.simulation")


def test_paired_difference() -> None:
    """Count discordant failures with the sign interrupted minus completed."""
    diff = simulation.paired_stats(3, 5, 100)
    assert diff["delta"] == 0.02
    assert diff["delta_low95"] < 0.02 < diff["delta_high95"]
    zero = simulation.paired_stats(0, 0, 100)
    assert zero["delta_low95"] < 0 < zero["delta_high95"]
    with pytest.raises(ValueError):
        simulation.paired_stats(56, 45, 100)


def test_noiseless_point() -> None:
    """All three methods have zero failures when the noise strength is zero."""
    result = simulation.run_point("ground", 0, 3, 32)
    assert result["stim"] == result["pauli"] == result["interrupted"] == 0
    assert result["flags_seen"] == result["affected_shots"] == 0


@pytest.mark.parametrize("encoding", ["ground", "metastable"])
def test_seeded_comparison(encoding: str) -> None:
    """The paired counts are reproducible and use the same detected leakage locations."""
    row = simulation.run_point(encoding, 0.045062, 25, 42, 220)
    assert row == simulation.run_point(encoding, 0.045062, 25, 42, 220)
    assert row["gates"] == 72 and row["stim_shots"] == 220
    assert row["pauli_failures"] == row["both_failed"] + row["pauli_only"]
    assert row["interrupted_failures"] == row["both_failed"] + row["interrupted_only"]
    assert row["delta"] == pytest.approx(row["interrupted"] - row["pauli"])
    assert row["affected_shots"] >= row["pauli_only"] + row["interrupted_only"]
    assert (row["flags_seen"] > 0) == (encoding == "metastable")


def test_stim_control() -> None:
    """A noisy ground-state run agrees with independent Stim trials within sampling error."""
    row = simulation.run_point("ground", 0.045062, 360, 2431, 10000)
    assert row["affected_shots"] > 0
    assert 0.1 < row["stim"] < 0.3
    pooled = (row["stim_failures"] + row["pauli_failures"]) / (row["shots"] + row["stim_shots"])
    variance = pooled * (1 - pooled) * (1 / row["shots"] + 1 / row["stim_shots"])
    assert abs(row["pauli"] - row["stim"]) < 5 * variance**0.5
