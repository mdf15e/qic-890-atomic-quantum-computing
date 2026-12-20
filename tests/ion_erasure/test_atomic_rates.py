"""Check calcium scattering probabilities and matching between encodings."""

import pytest

from ion_erasure.atomic_rates import match_gate_rate, scattering


@pytest.mark.parametrize(("encoding", "per_ion"), [("ground", 0.00175), ("metastable", 0.00315)])
def test_calcium_rate_scale(encoding: str, per_ion: float) -> None:
    """Check both calcium curves near a tenth of the fine-structure splitting."""
    rates = scattering(encoding, 0.1)
    assert rates.total == pytest.approx(per_ion, rel=0.04)


def test_erasure_fraction() -> None:
    """Check the limiting metastable fraction and the absence of ground-state flags."""
    meta = scattering("metastable", 0.002)
    assert meta.erasure / meta.total == pytest.approx(0.9509, abs=0.0001)
    assert scattering("ground", 0.002).erasure == 0


@pytest.mark.parametrize("encoding", ["ground", "metastable"])
def test_gate_probability(encoding: str) -> None:
    """Verify the independent-ion equation at both published threshold scales."""
    for goal in (0.0012, 0.0122, 0.0342):
        _, rates = match_gate_rate(encoding, goal)
        assert 1 - (1 - rates.total) ** 2 == pytest.approx(goal)
    assert match_gate_rate(encoding, 0)[1].total == 0


def test_unattainable_probability() -> None:
    """Reject an unreachable positive scattering probability for the selected branch."""
    with pytest.raises(ValueError, match="below"):
        match_gate_rate("ground", 1e-6)


def test_minimum_ground_rate() -> None:
    """The lowest feasible gate probability rounds to the published calcium minimum."""
    rates = scattering("ground", 0.5144)
    assert 2 * rates.total - rates.total**2 == pytest.approx(1.14e-3, abs=5e-6)


def test_matched_detunings_against_calcium_curves() -> None:
    """Check a published pair of matched calcium detunings to digitization precision."""
    ground, _ = match_gate_rate("ground", 0.011417)
    metastable, _ = match_gate_rate("metastable", 0.011417)
    assert ground == pytest.approx(0.028993, rel=0.001)
    assert metastable == pytest.approx(0.055152, rel=0.001)
