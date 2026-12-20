"""Build the rotated Z-memory circuit and locate erasures in space and time."""

from dataclasses import dataclass
from collections import defaultdict

import stim

from .gate_noise import GateNoise


@dataclass(frozen=True)
class Signature:
    """Detectors and logical parity toggled by a single propagated Pauli."""

    detectors: tuple[int, ...]
    logical: bool


@dataclass
class MemoryCircuit:
    """Stim circuit conditional on no flags, plus four Pauli signatures per CNOT."""

    circuit: stim.Circuit
    erasures: list[tuple[Signature, ...]]
    num_gates: int


def memory_circuit(distance: int, noise: GateNoise) -> MemoryCircuit:
    """Build d rounds and determine the effect of X and Z on each flagged ion."""
    if distance < 3 or distance % 2 != 1:
        raise ValueError("distance must be odd and at least three")
    ideal = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=distance, rounds=distance
    ).flattened()
    noisy = stim.Circuit()
    locations: list[tuple[int, int, int]] = []
    tick = 0
    for instruction in ideal:
        noisy.append(instruction)
        if instruction.name == "TICK":
            tick += 1
        if instruction.name == "CX":
            targets = instruction.targets_copy()
            locations.extend((tick, c.value, t.value) for c, t in zip(targets[::2], targets[1::2]))
            if any(noise.paulis[1:]):
                noisy.append("PAULI_CHANNEL_2", targets, noise.paulis[1:])

    erasures: list[tuple[Signature, ...]] = []
    if noise.flag:
        # The tick immediately after a CNOT layer has that layer's output frame.
        regions = ideal.detecting_regions(ticks={t for t, _, _ in locations})
        effects: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        logical_id = ideal.num_detectors
        for target, by_tick in regions.items():
            index = logical_id if target.is_logical_observable_id() else target.val
            for time, sensitivity in by_tick.items():
                for qubit in sensitivity.pauli_indices():
                    for pauli in (1, 3):
                        if pauli != sensitivity[qubit]:
                            effects[time, qubit, pauli].append(index)
        for time, control, target_id in locations:
            generators = []
            for q in (control, target_id):
                for pauli in (1, 3):
                    indices = effects[time, q, pauli]
                    detectors = tuple(i for i in indices if i != logical_id)
                    if len(detectors) > 2:
                        raise ValueError("erasure generator is not a matching edge")
                    generators.append(Signature(detectors, logical_id in indices))
            erasures.append(tuple(generators))
    return MemoryCircuit(noisy, erasures, len(locations))
