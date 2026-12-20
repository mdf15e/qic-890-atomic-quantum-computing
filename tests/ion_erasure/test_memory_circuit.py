"""Check the syndrome circuit and the space-time signature of a flagged gate."""

import numpy as np
import stim

from ion_erasure.atomic_rates import IonRates
from ion_erasure.gate_noise import cnot_noise
from ion_erasure.memory_circuit import memory_circuit


def test_distance_three_layout() -> None:
    """The central data ion interacts with four checks in their prescribed order."""
    memory = memory_circuit(3, cnot_noise(IonRates(0, 0, 0, 0)))
    neighbors = []
    for op in memory.circuit:
        if op.name == "CX":
            targets = op.targets_copy()
            for c, t in zip(targets[::2], targets[1::2]):
                if 10 in (c.value, t.value):
                    neighbors.append((c.value, t.value))
    assert neighbors == [(10, 9), (11, 10), (16, 10), (10, 18)] * 3
    assert memory.num_gates == 72


def test_erasure_signatures_against_injected_paulis() -> None:
    """Compare the four erasure generators to actual Stim faults after a middle-round gate."""
    memory = memory_circuit(3, cnot_noise(IonRates(0, 0, 0, 1)))
    for k, (pauli, ion) in enumerate([("X", 0), ("Z", 0), ("X", 1), ("Z", 1)]):
        circuit = stim.Circuit()
        gate = 0
        for op in memory.circuit:
            circuit.append(op)
            if op.name == "CX":
                targets = op.targets_copy()
                if gate <= 38 < gate + len(targets) // 2:
                    qubit = targets[2 * (38 - gate) + ion]
                    circuit.append(pauli + "_ERROR", [qubit], 1)
                gate += len(targets) // 2
        detectors, logical = circuit.compile_detector_sampler(seed=7).sample(
            1, separate_observables=True
        )
        effect = memory.erasures[38][k]
        assert set(np.flatnonzero(detectors[0])) == set(effect.detectors)
        assert logical[0, 0] == effect.logical
