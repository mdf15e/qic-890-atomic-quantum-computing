"""Check XX pulse phases and the CNOT decomposition on superpositions."""

from importlib import import_module
from math import pi

import numpy as np
import pytest
from qulacs import QuantumState
from qulacs.gate import CNOT
from scipy.integrate import quad

from src.ion_erasure.gate_noise import partner_flip

ms = import_module("src.full-simulation-d3.ms_gate")


def test_angle_and_mean() -> None:
    """The single-loop pulse has the correct endpoints and isolated leakage average."""
    assert ms.theta(0) == 0
    assert ms.theta(0.5) == pytest.approx(pi / 8)
    assert ms.theta(1) == pytest.approx(pi / 4)
    mean = quad(lambda u: np.sin(ms.theta(u)) ** 2, 0, 1)[0]
    assert mean == pytest.approx(0.20779550655)
    assert mean == pytest.approx(partner_flip())
    for u in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            ms.theta(u)


@pytest.mark.parametrize("fraction", [0.0, 0.14, 0.5, 1.0])
def test_xx_phase(fraction: float) -> None:
    """Preserve the negative imaginary amplitude of the doubly excited state."""
    state = QuantumState(2)
    ms.apply_ms(state, 0, 1, fraction)
    angle = ms.theta(fraction)
    expected = [np.cos(angle), 0, 0, -1j * np.sin(angle)]
    np.testing.assert_allclose(state.get_vector(), expected, atol=1e-14)


@pytest.mark.parametrize("control,target", [(0, 2), (2, 0)])
def test_cnot_on_entangled_input(control: int, target: int) -> None:
    """The completed pulse and local rotations equal CNOT up to one global phase."""
    state = QuantumState(3)
    state.set_Haar_random_state(173)
    native = state.copy()
    CNOT(control, target).update_quantum_state(native)
    ms.start_cnot(state, control, target, 1.0)
    ms.finish_cnot(state, control, target)
    np.testing.assert_allclose(
        state.get_vector(), np.exp(-1j * pi / 4) * native.get_vector(), atol=1e-13
    )
