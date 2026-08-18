from __future__ import annotations

import pytest
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise

from src.models.surface_code import MultiPatchSurfaceCode, SurfaceCode
from src.simulations.logical.logical_katsuda_projection import (
    katsuda_serialized_schedule,
    project_patch_with_katsuda_schedule,
)


def test_distance_three_schedule_matches_katsuda_hook_safe_order() -> None:
    """Verify every distance-three check uses the intended hook-safe CNOT order."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)

    observed = [
        (measurement.stabilizer_type, measurement.cnot_slots)
        for measurement in katsuda_serialized_schedule(patch)
    ]

    assert observed == [
        ("Bp", (2, 1, None, None)),
        ("Bp", (4, 3, 0, 1)),
        ("Bp", (8, 7, 4, 5)),
        ("Bp", (None, None, 6, 7)),
        ("As", (0, 3, None, None)),
        ("As", (4, 7, 6, 3)),
        ("As", (2, 5, 4, 1)),
        ("As", (None, None, 8, 5)),
    ]


def test_serialization_preserves_parallel_cnot_precedence() -> None:
    """Verify shared data qubits retain their CNOT order from the four-layer circuit."""
    patch = SurfaceCode(d=5, noise_model=DepolarizingNoise)
    schedule = katsuda_serialized_schedule(patch)

    for stabilizer_type in ("Bp", "As"):
        measurements = [
            measurement
            for measurement in schedule
            if measurement.stabilizer_type == stabilizer_type
        ]
        serialized_index = {
            measurement.support: index for index, measurement in enumerate(measurements)
        }
        for first_index, first in enumerate(measurements):
            first_slots = {
                qubit: slot for slot, qubit in enumerate(first.cnot_slots) if qubit is not None
            }
            for second in measurements[first_index + 1 :]:
                second_slots = {
                    qubit: slot for slot, qubit in enumerate(second.cnot_slots) if qubit is not None
                }
                for shared_qubit in first_slots.keys() & second_slots.keys():
                    assert first_slots[shared_qubit] < second_slots[shared_qubit]
                    assert serialized_index[first.support] < serialized_index[second.support]


def test_schedule_contains_every_stabilizer_once() -> None:
    """Verify serialization neither drops nor duplicates any surface-code stabilizer."""
    patch = SurfaceCode(d=5, noise_model=DepolarizingNoise)
    schedule = katsuda_serialized_schedule(patch)

    observed_x = {
        frozenset(measurement.support)
        for measurement in schedule
        if measurement.stabilizer_type == "Bp"
    }
    observed_z = {
        frozenset(measurement.support)
        for measurement in schedule
        if measurement.stabilizer_type == "As"
    }

    assert observed_x == {frozenset(support) for support in patch._get_Bp_position()}
    assert observed_z == {frozenset(support) for support in patch._get_As_position()}
    assert len(schedule) == (patch.d**2) - 1


def test_noiseless_projection_accepts_a_logical_plus_state_and_resets_ancilla() -> None:
    """Verify one ideal Katsuda round preserves the code state and resets its reused ancilla."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=1)
    patch = multi.patch(0)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()
    patch.prepare_logical_plus_by_circuit(state, p=0.0)

    accepted = project_patch_with_katsuda_schedule(
        multi,
        state,
        patch_idx=0,
        projection_error_rate=0.0,
    )

    assert accepted
    ancilla = multi.ancilla_index(0)
    assert all(((sample >> ancilla) & 1) == 0 for sample in state.sampling(32))


def test_projection_resets_the_reused_ancilla_after_every_stabilizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify one ancilla is measured and reset before the next stabilizer begins."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=1)
    patch = multi.patch(0)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()
    patch.prepare_logical_plus_by_circuit(state, p=0.0)
    reset_registers: list[int] = []
    original_reset = patch._reset_ancilla_if_needed

    def record_reset(
        measured_state: QuantumState,
        register_idx: int,
        ancilla_idx: int,
    ) -> None:
        reset_registers.append(register_idx)
        original_reset(measured_state, register_idx, ancilla_idx)

    monkeypatch.setattr(patch, "_reset_ancilla_if_needed", record_reset)

    accepted = project_patch_with_katsuda_schedule(
        multi,
        state,
        patch_idx=0,
        projection_error_rate=0.0,
        rounds=3,
    )

    assert accepted
    assert reset_registers == list(range(3 * ((patch.d**2) - 1)))


def test_projection_rejects_nonpositive_round_counts() -> None:
    """Verify projection requires at least one complete syndrome round."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=1)
    state = QuantumState(multi.n_qubit())

    with pytest.raises(ValueError, match="rounds must be positive"):
        project_patch_with_katsuda_schedule(
            multi,
            state,
            patch_idx=0,
            projection_error_rate=0.0,
            rounds=0,
        )
