"""Check the physical reset against exact small density matrices."""

from importlib import import_module

import numpy as np
import pytest
from qulacs import QuantumState
from qulacs.state import partial_trace

from src.ion_erasure.gate_noise import partner_flip

ms = import_module("src.full-simulation-d3.ms_gate")
leakage = import_module("src.full-simulation-d3.leakage")


def test_replace_entangled_ion() -> None:
    """Replacing one ion preserves the full reduced state of the other two."""
    state = QuantumState(3)
    state.set_Haar_random_state(42)
    remaining = partial_trace(state, [2]).get_matrix()
    expected = np.kron(np.eye(2) / 2, remaining)
    rng = np.random.default_rng(31)
    estimate = np.zeros_like(expected)
    for _ in range(4096):
        trial = state.copy()
        leakage.replace_ion(trial, 2, rng)
        v = trial.get_vector()
        estimate += np.outer(v, v.conj())
    np.testing.assert_allclose(estimate / 4096, expected, atol=0.02)


@pytest.mark.parametrize("leaked", [0, 1])
def test_partial_gate_on_correlated_input(leaked: int) -> None:
    """Compare both leaking sides with an independent three-ion density calculation."""
    state = QuantumState(3)
    state.set_Haar_random_state(233)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    identity = np.eye(2)
    # The least significant bit indexes the control, and bit two is a spectator.
    ry = (identity + 1j * y) / np.sqrt(2)
    rx = (identity - 1j * x) / np.sqrt(2)
    u = 0.31
    theta = np.pi * u / 4 - np.sin(2 * np.pi * u) / 8
    xx = np.cos(theta) * np.eye(4) - 1j * np.sin(theta) * np.kron(x, x)
    unitary = np.kron(rx, ry.conj().T @ rx.conj().T) @ xx @ np.kron(identity, ry)
    expected = QuantumState(3)
    expected.load(np.kron(identity, unitary) @ state.get_vector())
    reduced = partial_trace(expected, [leaked]).get_matrix()
    rng = np.random.default_rng(561)
    estimate = np.zeros_like(reduced)
    for _ in range(4096):
        trial = state.copy()
        leakage.interrupt_cnot(trial, 0, 1, leaked, u, rng)
        estimate += partial_trace(trial, [leaked]).get_matrix()
    np.testing.assert_allclose(estimate / 4096, reduced, atol=0.025)


def test_control_leak_keeps_time_dependence() -> None:
    """An early and a late interruption give different target Z statistics."""
    rng = np.random.default_rng(136)
    for u, target_one in [(0, 0.5), (0.5, np.sin(np.pi / 8) ** 2), (1, 0)]:
        trial = QuantumState(2)
        leakage.interrupt_cnot(trial, 0, 1, 0, u, rng)
        assert 1 - trial.get_zero_probability(1) == pytest.approx(target_one, abs=1e-12)
    with pytest.raises(ValueError):
        leakage.interrupt_cnot(QuantumState(3), 0, 1, 2, 0.5, rng)


def test_isolated_ion_flip_probability() -> None:
    """Uniform interruption of a bare XX pulse reproduces the partner flip probability."""
    rng = np.random.default_rng(768)
    flips = 0.0
    shots = 8192
    for _ in range(shots):
        state = QuantumState(2)
        ms.apply_ms(state, 0, 1, rng.random())
        leakage.replace_ion(state, 0, rng)
        flips += 1 - state.get_zero_probability(1)
    mean = partner_flip()
    assert flips / shots == pytest.approx(mean, abs=5 * np.sqrt(mean * (1 - mean) / shots))
