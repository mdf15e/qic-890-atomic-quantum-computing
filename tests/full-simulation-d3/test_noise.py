"""Check the sampling law and isolation of the two leakage models."""

from importlib import import_module

import numpy as np
import pytest
from qulacs import QuantumState

from src.ion_erasure.atomic_rates import IonRates
from src.ion_erasure.gate_noise import cnot_noise

noise = import_module("src.full-simulation-d3.noise")
Event = noise.Event


def test_output_pauli_law() -> None:
    """Sample a mixture with frequent simultaneous faults and compare all 16 outcomes."""
    rng = np.random.default_rng(24)
    rates = IonRates(0.16, 0.09, 0.25, 0.10)
    expected = cnot_noise(rates)
    n = 45000
    faults = noise.sample_faults(rates, n, rng)
    counts = np.zeros((2, 16))
    counts[0, 0] = n - len(faults)
    for fault in faults.values():
        c, t = fault.paulis
        if fault.side == 0:
            c ^= int(rng.integers(4))
            t ^= int(fault.partner_x)
        if fault.side == 1:
            t ^= int(rng.integers(4))
            c ^= 3 * int(fault.partner_x)
        counts[int(fault.flagged), 4 * c + t] += 1
    assert counts[1].sum() / n == pytest.approx(expected.flag, abs=0.01)
    np.testing.assert_allclose(counts[0] / counts[0].sum(), expected.paulis, atol=0.009)
    np.testing.assert_allclose(counts[1] / counts[1].sum(), 1 / 16, atol=0.011)


def test_flags_and_double_leaks() -> None:
    """A shared reset reveals a flag only if at least one leakage was detected."""
    rng = np.random.default_rng(2)
    for other in Event:
        assert noise.gate_fault((Event.FLAG, other), rng).flagged
        assert noise.gate_fault((other, Event.FLAG), rng).side is None
    double = noise.gate_fault((Event.LEAK, Event.LEAK), rng)
    assert double.side is None and not double.flagged
    assert not noise.sample_faults(IonRates(0, 0, 0, 0), 72, rng)


def test_coincident_pauli_and_leak() -> None:
    """Retain a simultaneous direct Raman error on the surviving control or target."""
    rng = np.random.default_rng(7)
    assert noise.gate_fault((Event.LEAK, Event.BIT), rng).paulis == (0, 1)
    assert noise.gate_fault((Event.BIT, Event.LEAK), rng).paulis == (3, 0)


def test_no_double_counting_of_partner_flip() -> None:
    """Only the completed-CNOT control samples the extra propagated X fault."""
    for mode, expected in (("pauli", 1), ("interrupted", 0)):
        state = QuantumState(2)
        fault = noise.Fault(side=0, fraction=1.0, partner_x=True)
        noise.apply_faulty_cnot(state, 0, 1, fault, mode, np.random.default_rng(0))
        assert 1 - state.get_zero_probability(1) == pytest.approx(expected, abs=1e-12)
