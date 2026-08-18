from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import Measurement, TwoQubitDepolarizingNoise

from src.models.surface_code import MultiPatchSurfaceCode, SurfaceCode


StabilizerType = Literal["Bp", "As"]


@dataclass(frozen=True)
class KatsudaStabilizerMeasurement:
    """One stabilizer measurement placed in the serialized Katsuda schedule."""

    stabilizer_type: StabilizerType
    support: tuple[int, ...]
    cnot_slots: tuple[int | None, int | None, int | None, int | None]

    @property
    def ordered_qubits(self) -> tuple[int, ...]:
        """Return the data qubits in their hook-safe CNOT order."""
        return tuple(qubit for qubit in self.cnot_slots if qubit is not None)


def _stabilizer_center_twice(support: tuple[int, ...], distance: int) -> tuple[int, int]:
    """Return twice the plaquette-center coordinates without using floating point."""
    coordinates = [divmod(qubit, distance) for qubit in support]
    rows = {row for row, _ in coordinates}
    columns = {column for _, column in coordinates}

    if len(support) == 4:
        return min(rows) + max(rows), min(columns) + max(columns)
    if len(support) != 2:
        raise ValueError("A rotated surface-code stabilizer must have weight two or four.")
    if len(rows) == 1:
        row = next(iter(rows))
        center_row_twice = -1 if row == 0 else (2 * distance) - 1
        return center_row_twice, min(columns) + max(columns)
    if len(columns) == 1:
        column = next(iter(columns))
        center_column_twice = -1 if column == 0 else (2 * distance) - 1
        return min(rows) + max(rows), center_column_twice
    raise ValueError("A weight-two boundary stabilizer must occupy one row or one column.")


def _cnot_slots(
    support: tuple[int, ...],
    distance: int,
    stabilizer_type: StabilizerType,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Place a stabilizer's CNOTs in the four hook-safe time slots."""
    center_row_twice, center_column_twice = _stabilizer_center_twice(support, distance)
    if stabilizer_type == "Bp":
        # X checks proceed clockwise from the bottom-right corner.
        corner_to_slot = {
            ("bottom", "right"): 0,
            ("bottom", "left"): 1,
            ("top", "left"): 2,
            ("top", "right"): 3,
        }
    else:
        # Z checks proceed clockwise from the top-right corner.
        corner_to_slot = {
            ("top", "right"): 0,
            ("bottom", "right"): 1,
            ("bottom", "left"): 2,
            ("top", "left"): 3,
        }

    slots: list[int | None] = [None, None, None, None]
    for qubit in support:
        row, column = divmod(qubit, distance)
        vertical = "top" if (2 * row) < center_row_twice else "bottom"
        horizontal = "left" if (2 * column) < center_column_twice else "right"
        slot = corner_to_slot[(vertical, horizontal)]
        if slots[slot] is not None:
            raise RuntimeError("Two CNOTs were assigned to the same stabilizer time slot.")
        slots[slot] = qubit
    return slots[0], slots[1], slots[2], slots[3]


def _serialize_one_stabilizer_type(
    supports: Sequence[Sequence[int]],
    distance: int,
    stabilizer_type: StabilizerType,
) -> tuple[KatsudaStabilizerMeasurement, ...]:
    """Serialize one check type without reversing any CNOTs from the parallel circuit."""
    measurements = [
        KatsudaStabilizerMeasurement(
            stabilizer_type=stabilizer_type,
            support=tuple(support),
            cnot_slots=_cnot_slots(tuple(support), distance, stabilizer_type),
        )
        for support in supports
    ]
    slot_by_data = [
        {qubit: slot for slot, qubit in enumerate(measurement.cnot_slots) if qubit is not None}
        for measurement in measurements
    ]

    successors: list[set[int]] = [set() for _ in measurements]
    indegree = [0 for _ in measurements]
    for first_index, first_slots in enumerate(slot_by_data):
        for second_index in range(first_index + 1, len(measurements)):
            second_slots = slot_by_data[second_index]
            for shared_qubit in first_slots.keys() & second_slots.keys():
                first_slot = first_slots[shared_qubit]
                second_slot = second_slots[shared_qubit]
                if first_slot == second_slot:
                    raise RuntimeError(
                        "The parallel syndrome circuit assigns two CNOTs to the same data qubit "
                        "in one time slot."
                    )
                earlier, later = (
                    (first_index, second_index)
                    if first_slot < second_slot
                    else (second_index, first_index)
                )
                if later not in successors[earlier]:
                    successors[earlier].add(later)
                    indegree[later] += 1

    serialized: list[KatsudaStabilizerMeasurement] = []
    remaining = set(range(len(measurements)))
    while remaining:
        available = [index for index in sorted(remaining) if indegree[index] == 0]
        if not available:
            raise RuntimeError("The stabilizer CNOT constraints contain a cycle.")
        selected = available[0]
        remaining.remove(selected)
        serialized.append(measurements[selected])
        for successor in successors[selected]:
            indegree[successor] -= 1
    return tuple(serialized)


@lru_cache(maxsize=None)
def _schedule_from_geometry(
    distance: int,
    x_supports: tuple[tuple[int, ...], ...],
    z_supports: tuple[tuple[int, ...], ...],
) -> tuple[KatsudaStabilizerMeasurement, ...]:
    """Build and cache a schedule from immutable surface-code geometry."""
    x_measurements = _serialize_one_stabilizer_type(x_supports, distance, "Bp")
    z_measurements = _serialize_one_stabilizer_type(z_supports, distance, "As")
    return x_measurements + z_measurements


def katsuda_serialized_schedule(patch: SurfaceCode) -> tuple[KatsudaStabilizerMeasurement, ...]:
    """Return the complete one-round Katsuda schedule for one surface-code patch."""
    x_supports = tuple(tuple(support) for support in patch._get_Bp_position())
    z_supports = tuple(tuple(support) for support in patch._get_As_position())
    return _schedule_from_geometry(patch.d, x_supports, z_supports)


def project_patch_with_katsuda_schedule(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    *,
    patch_idx: int,
    projection_error_rate: float,
    rounds: int = 1,
) -> bool:
    """Run complete hook-safe syndrome rounds and accept only trivial syndromes."""
    if rounds <= 0:
        raise ValueError("rounds must be positive.")
    patch = multi.patch(patch_idx)
    ancilla_idx = multi.ancilla_index(patch_idx)
    qubit_offset = multi.patch_offset(patch_idx)
    register_offset = 0
    accepted = True

    for _ in range(rounds):
        for measurement in katsuda_serialized_schedule(patch):
            circuit = QuantumCircuit(multi.n_qubit())
            if measurement.stabilizer_type == "Bp":
                circuit.add_H_gate(ancilla_idx)
            for local_qubit in measurement.ordered_qubits:
                data_qubit = qubit_offset + local_qubit
                if measurement.stabilizer_type == "Bp":
                    circuit.add_CNOT_gate(ancilla_idx, data_qubit)
                else:
                    circuit.add_CNOT_gate(data_qubit, ancilla_idx)
                if projection_error_rate > 0.0:
                    circuit.add_gate(
                        TwoQubitDepolarizingNoise(
                            ancilla_idx,
                            data_qubit,
                            projection_error_rate,
                        )
                    )
            if measurement.stabilizer_type == "Bp":
                circuit.add_H_gate(ancilla_idx)
            circuit.add_gate(Measurement(ancilla_idx, register_offset))
            circuit.update_quantum_state(state)
            outcome = state.get_classical_value(register_offset)
            accepted = accepted and outcome == 0
            patch._reset_ancilla_if_needed(state, register_offset, ancilla_idx)
            register_offset += 1

    return accepted
