"""Check fault propagation and conditioning at a single gate."""

import numpy as np
import pytest

from ion_erasure.atomic_rates import IonRates
from ion_erasure.gate_noise import cnot_noise, ion_faults, partner_flip


def test_partner_channel() -> None:
    """Uniform leakage times leave a uniformly mixed ion and a conditional partner flip."""
    assert partner_flip() == pytest.approx(0.207795506550668, abs=1e-12)
    table = ion_faults(IonRates(0, 0, 1, 0))
    np.testing.assert_allclose(table.sum(axis=1), 0.25)
    np.testing.assert_allclose(table.sum(axis=0), [1 - partner_flip(), partner_flip(), 0, 0])


def test_conditional_paulis() -> None:
    """An MS bit flip on the control becomes Z, while one on the target remains X."""
    channel = cnot_noise(IonRates(0.1, 0, 0, 0.2))
    q = 0.1 / 0.8
    assert channel.flag == pytest.approx(0.36)
    assert sum(channel.paulis) == pytest.approx(1)
    assert channel.paulis[0] == pytest.approx((1 - q) ** 2)
    assert channel.paulis[1] == pytest.approx(q * (1 - q))
    assert channel.paulis[12] == pytest.approx(q * (1 - q))
    assert channel.paulis[13] == pytest.approx(q * q)


def test_phase_faults() -> None:
    """The four propagated phase-fault alternatives have the intended weights."""
    table = ion_faults(IonRates(0, 1, 0, 0))
    np.testing.assert_allclose(table[[2, 3], :2], [[0.1349, 0.3651], [0.3651, 0.1349]])
