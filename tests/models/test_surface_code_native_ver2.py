from __future__ import annotations

import pytest
import numpy as np
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise
from qulacs.gate import CNOT

from src.models.surface_code_native_ver2 import NativeGateErrorRates, SurfaceCode


class CountingSurfaceCode(SurfaceCode):
    """Surface-code subclass that counts native primitive emissions."""

    def __init__(self, d: int) -> None:
        """Initialize the counter-backed native surface code."""
        super().__init__(d=d, noise_model=DepolarizingNoise)
        self.native_counts = {"global_xy": 0, "local_z": 0, "local_cz": 0}

    def _add_native_global_xy(self, circuit, theta, phi, error_rates):  # type: ignore[no-untyped-def]
        """Count one global-XY primitive before adding it."""
        self.native_counts["global_xy"] += 1
        super()._add_native_global_xy(circuit, theta, phi, error_rates)

    def _add_native_local_z(self, circuit, qubit, theta, error_rates):  # type: ignore[no-untyped-def]
        """Count one local-Z primitive before adding it."""
        self.native_counts["local_z"] += 1
        super()._add_native_local_z(circuit, qubit, theta, error_rates)

    def _add_native_local_cz(self, circuit, qubit0, qubit1, error_rates):  # type: ignore[no-untyped-def]
        """Count one local-CZ primitive before adding it."""
        self.native_counts["local_cz"] += 1
        super()._add_native_local_cz(circuit, qubit0, qubit1, error_rates)


def test_d3_hand_compiled_logical_zero_gate_counts_match_discussion_pdf() -> None:
    """Verify the d=3 |0_L> hand-compiled sequence has the PDF native counts."""
    surface_code = CountingSurfaceCode(d=3)

    surface_code.build_hand_compiled_logical_zero_circuit(p=0.0)

    assert surface_code.native_counts == {"global_xy": 6, "local_z": 5, "local_cz": 8}


def test_native_cnot_uses_pdf_h_cz_h_decomposition() -> None:
    """Verify one CNOT is compiled as target H, CZ, target H in native gates."""
    surface_code = CountingSurfaceCode(d=3)
    circuit = QuantumCircuit(surface_code.n_qubit())

    surface_code._add_native_cnot(circuit, control=0, target=4, error_rates=NativeGateErrorRates())

    assert surface_code.native_counts == {"global_xy": 4, "local_z": 2, "local_cz": 1}


def test_native_cnot_matches_qulacs_cnot_without_noise() -> None:
    """Verify the native CNOT decomposition has the same action as a Qulacs CNOT."""
    surface_code = SurfaceCode(d=3)
    native_state = QuantumState(surface_code.n_qubit())
    reference_state = QuantumState(surface_code.n_qubit())
    native_state.set_computational_basis(1 << 0)
    reference_state.set_computational_basis(1 << 0)

    circuit = QuantumCircuit(surface_code.n_qubit())
    surface_code._add_native_cnot(circuit, control=0, target=4, error_rates=NativeGateErrorRates())
    circuit.update_quantum_state(native_state)
    CNOT(0, 4).update_quantum_state(reference_state)

    native_vector = native_state.get_vector()
    reference_vector = reference_state.get_vector()
    overlap = np.vdot(reference_vector, native_vector)

    assert abs(overlap) == pytest.approx(1.0)


def test_d5_hand_compiled_logical_zero_gate_counts_match_discussion_pdf() -> None:
    """Verify the d=5 |0_L> hand-compiled preparation counts before rotations."""
    surface_code = CountingSurfaceCode(d=5)

    surface_code.build_hand_compiled_logical_zero_circuit(p=0.0)

    assert surface_code.native_counts == {"global_xy": 10, "local_z": 28, "local_cz": 28}


def test_d3_hand_compiled_logical_plus_adds_one_global_h() -> None:
    """Verify the d=3 |+_L> schedule is |0_L> followed by one global H."""
    surface_code = CountingSurfaceCode(d=3)
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    surface_code.prepare_logical_plus_by_circuit(state, p=0.0)

    assert surface_code.native_counts == {"global_xy": 8, "local_z": 5, "local_cz": 8}
    assert state.get_qubit_count() == surface_code.n_qubit()


def test_hand_compiled_logical_rotations_use_path_native_layers() -> None:
    """Verify logical rotations emit only the path-local native operations from the PDF."""
    surface_code = CountingSurfaceCode(d=3)
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    surface_code.apply_logical_x_rotation(state, theta=0.125, p=NativeGateErrorRates())
    assert surface_code.native_counts == {"global_xy": 6, "local_z": 3, "local_cz": 0}

    surface_code.native_counts = {"global_xy": 0, "local_z": 0, "local_cz": 0}
    surface_code.apply_logical_z_rotation(state, theta=0.125, p=NativeGateErrorRates())
    assert surface_code.native_counts == {"global_xy": 0, "local_z": 3, "local_cz": 0}


def test_cached_hand_compiled_zero_matches_fresh_builder() -> None:
    """Verify cached logical-zero preparation is equivalent to a freshly built circuit."""
    surface_code = SurfaceCode(d=3)
    cached_state = QuantumState(surface_code.n_qubit())
    fresh_state = QuantumState(surface_code.n_qubit())
    cached_state.set_zero_state()
    fresh_state.set_zero_state()

    surface_code.prepare_logical_zero_by_circuit(cached_state, p=0.0)
    fresh_circuit = surface_code.build_hand_compiled_logical_zero_circuit(p=0.0)
    fresh_circuit.update_quantum_state(fresh_state)
    overlap = np.vdot(fresh_state.get_vector(), cached_state.get_vector())

    assert abs(overlap) == pytest.approx(1.0)


def test_cached_hand_compiled_zero_reuses_circuit_without_state_leakage() -> None:
    """Verify repeated cached preparation does not leak state between QuantumState objects."""
    surface_code = SurfaceCode(d=3)
    first_state = QuantumState(surface_code.n_qubit())
    second_state = QuantumState(surface_code.n_qubit())
    first_state.set_zero_state()
    second_state.set_zero_state()

    surface_code.prepare_logical_zero_by_circuit(first_state, p=0.0)
    surface_code.prepare_logical_zero_by_circuit(second_state, p=0.0)
    overlap = np.vdot(first_state.get_vector(), second_state.get_vector())

    assert abs(overlap) == pytest.approx(1.0)
