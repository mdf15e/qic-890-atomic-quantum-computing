"""Trace out a leaked ion without discarding correlations among the remaining ions."""

import numpy as np
from qulacs import QuantumState
from qulacs.gate import P0, P1, X

from .ms_gate import finish_cnot, start_cnot


def replace_ion(state: QuantumState, ion: int, rng: np.random.Generator) -> None:
    """Sample one pure trajectory of the trace-out and maximally mixed reset."""
    prob_zero = state.get_zero_probability(ion)
    outcome = int(rng.random() >= prob_zero)
    (P0 if outcome == 0 else P1)(ion).update_quantum_state(state)
    state.normalize(state.get_squared_norm())
    # Discard the measurement outcome. An independent fair bit initializes the ion.
    if outcome != rng.integers(2):
        X(ion).update_quantum_state(state)


def interrupt_cnot(
    state: QuantumState,
    control: int,
    target: int,
    leaked: int,
    fraction: float,
    rng: np.random.Generator,
) -> None:
    """Interrupt the XX pulse, trace out the leaked ion and rotate the survivor."""
    if leaked not in (control, target):
        raise ValueError("the leaked ion must participate in this gate")
    start_cnot(state, control, target, fraction)
    replace_ion(state, leaked, rng)
    finish_cnot(state, control, target, leaked)
