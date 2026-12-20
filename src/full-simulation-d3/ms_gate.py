"""Implement the single-loop spin evolution and the local rotations of a CNOT."""

from math import pi, sin

from qulacs import QuantumState
from qulacs.gate import PauliRotation, RotX, RotY


def theta(fraction: float) -> float:
    """Return the accumulated XX angle at time t/T in a single motional loop."""
    if not 0 <= fraction <= 1:
        raise ValueError("t/T must lie in [0, 1]")
    return pi * fraction / 4 - sin(2 * pi * fraction) / 8


def apply_ms(state: QuantumState, control: int, target: int, fraction: float) -> None:
    """Apply exp(-i theta XX) using Qulacs' positive half-angle convention."""
    PauliRotation([control, target], [1, 1], -2 * theta(fraction)).update_quantum_state(state)


def start_cnot(state: QuantumState, control: int, target: int, fraction: float) -> None:
    """Rotate the control into the MS basis and evolve until the specified time."""
    RotY(control, -pi / 2).update_quantum_state(state)
    apply_ms(state, control, target, fraction)


def finish_cnot(state: QuantumState, control: int, target: int, leaked: int | None = None) -> None:
    """Apply the final local rotations to the ions still in the qubit subspace."""
    if control != leaked:
        RotX(control, -pi / 2).update_quantum_state(state)
        RotY(control, pi / 2).update_quantum_state(state)
    if target != leaked:
        RotX(target, pi / 2).update_quantum_state(state)
