from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import log

import numpy as np
import pymatching


@dataclass(frozen=True)
class SpacetimeDecodeResult:
    """Data-fault estimate obtained from a complete syndrome history."""

    data_faults_by_round: np.ndarray
    final_recovery: np.ndarray


def syndrome_history_to_detection_events(syndrome_history: np.ndarray) -> np.ndarray:
    """Convert repeated syndrome measurements into changes between adjacent rounds."""
    history = np.asarray(syndrome_history, dtype=np.uint8)
    if history.ndim != 2 or history.shape[0] == 0 or history.shape[1] == 0:
        raise ValueError("syndrome_history must be a nonempty two-dimensional array.")
    events = np.empty_like(history)
    events[0] = history[0]
    events[1:] = history[1:] ^ history[:-1]
    return events


def decode_syndrome_history(
    syndrome_history: np.ndarray,
    stabilizer_supports: Sequence[Sequence[int]],
    *,
    n_data_qubits: int,
    data_error_probability: float,
    measurement_error_probability: float,
) -> SpacetimeDecodeResult:
    """Decode spatial and temporal detection events with minimum-weight matching."""
    history = np.asarray(syndrome_history, dtype=np.uint8)
    supports = _normalize_supports(stabilizer_supports)
    if history.ndim != 2 or history.shape[1] != len(supports):
        raise ValueError("syndrome_history width must match the stabilizer count.")
    if history.shape[0] == 0:
        raise ValueError("syndrome_history must contain at least one round.")
    matching = _build_spacetime_matching(
        supports,
        n_data_qubits,
        history.shape[0],
        data_error_probability,
        measurement_error_probability,
    )
    detection_events = syndrome_history_to_detection_events(history)
    decoded = np.asarray(matching.decode(detection_events.reshape(-1)), dtype=np.uint8)
    expected_size = history.shape[0] * n_data_qubits
    if decoded.size != expected_size:
        raise RuntimeError(
            f"spacetime decoder returned {decoded.size} fault bits; expected {expected_size}."
        )
    data_faults_by_round = decoded.reshape(history.shape[0], n_data_qubits)
    final_recovery = np.bitwise_xor.reduce(data_faults_by_round, axis=0)
    return SpacetimeDecodeResult(
        data_faults_by_round=data_faults_by_round,
        final_recovery=final_recovery,
    )


@lru_cache(maxsize=32)
def spacetime_recovery_lookup_table(
    stabilizer_supports: tuple[tuple[int, ...], ...],
    n_data_qubits: int,
    n_rounds: int,
    data_error_probability: float,
    measurement_error_probability: float,
) -> tuple[tuple[int, ...], ...]:
    """Tabulate final recovery supports for native d=3 syndrome-history kernels."""
    if n_rounds <= 0:
        raise ValueError("n_rounds must be positive.")
    matching = _build_spacetime_matching(
        stabilizer_supports,
        n_data_qubits,
        n_rounds,
        data_error_probability,
        measurement_error_probability,
    )
    n_detection_events = n_rounds * len(stabilizer_supports)
    table: list[tuple[int, ...]] = []
    for event_index in range(1 << n_detection_events):
        events = np.asarray(
            [(event_index >> bit_index) & 1 for bit_index in range(n_detection_events)],
            dtype=np.uint8,
        )
        decoded = np.asarray(matching.decode(events), dtype=np.uint8)
        faults = decoded.reshape(n_rounds, n_data_qubits)
        final_recovery = np.bitwise_xor.reduce(faults, axis=0)
        table.append(tuple(int(index) for index in np.flatnonzero(final_recovery)))
    return tuple(table)


def _normalize_supports(
    stabilizer_supports: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    """Convert stabilizer supports into a hashable validated representation."""
    supports = tuple(tuple(int(qubit) for qubit in support) for support in stabilizer_supports)
    if not supports or any(not support for support in supports):
        raise ValueError("stabilizer_supports must contain nonempty supports.")
    return supports


@lru_cache(maxsize=64)
def _build_spacetime_matching(
    stabilizer_supports: tuple[tuple[int, ...], ...],
    n_data_qubits: int,
    n_rounds: int,
    data_error_probability: float,
    measurement_error_probability: float,
) -> pymatching.Matching:
    """Build a matching graph with data-error edges in space and readout edges in time."""
    if n_data_qubits <= 0:
        raise ValueError("n_data_qubits must be positive.")
    if n_rounds <= 0:
        raise ValueError("n_rounds must be positive.")
    for name, probability in (
        ("data_error_probability", data_error_probability),
        ("measurement_error_probability", measurement_error_probability),
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{name} must satisfy 0 <= value <= 1.")

    n_stabilizers = len(stabilizer_supports)
    matching = pymatching.Matching()
    boundary_nodes: set[int] = set()
    next_boundary_node = n_rounds * n_stabilizers
    data_weight = _matching_weight(data_error_probability)
    measurement_weight = _matching_weight(measurement_error_probability)

    incident_stabilizers = [
        tuple(
            stabilizer_index
            for stabilizer_index, support in enumerate(stabilizer_supports)
            if data_qubit in support
        )
        for data_qubit in range(n_data_qubits)
    ]
    for data_qubit, incident in enumerate(incident_stabilizers):
        if len(incident) not in {1, 2}:
            raise ValueError(
                f"data qubit {data_qubit} touches {len(incident)} stabilizers; expected 1 or 2."
            )

    for round_index in range(n_rounds):
        round_offset = round_index * n_stabilizers
        for data_qubit, incident in enumerate(incident_stabilizers):
            fault_id = (round_index * n_data_qubits) + data_qubit
            if len(incident) == 2:
                matching.add_edge(
                    round_offset + incident[0],
                    round_offset + incident[1],
                    fault_ids=fault_id,
                    weight=data_weight,
                )
            else:
                boundary_node = next_boundary_node
                next_boundary_node += 1
                boundary_nodes.add(boundary_node)
                matching.add_edge(
                    round_offset + incident[0],
                    boundary_node,
                    fault_ids=fault_id,
                    weight=data_weight,
                )

    for round_index in range(n_rounds):
        for stabilizer_index in range(n_stabilizers):
            node = (round_index * n_stabilizers) + stabilizer_index
            if round_index + 1 < n_rounds:
                later_node = ((round_index + 1) * n_stabilizers) + stabilizer_index
                matching.add_edge(node, later_node, weight=measurement_weight)
            else:
                boundary_node = next_boundary_node
                next_boundary_node += 1
                boundary_nodes.add(boundary_node)
                matching.add_edge(node, boundary_node, weight=measurement_weight)

    matching.set_boundary_nodes(boundary_nodes)
    return matching


def _matching_weight(probability: float) -> float:
    """Return a finite positive log-likelihood weight for one graph edge."""
    clipped = min(max(probability, 1.0e-12), 0.5 - 1.0e-12)
    return log((1.0 - clipped) / clipped)
