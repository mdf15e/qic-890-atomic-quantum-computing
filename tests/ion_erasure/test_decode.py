"""Verify erasure-aware decoding and the final logical comparison."""

import itertools

import numpy as np
import stim

from ion_erasure.atomic_rates import IonRates
from ion_erasure.decode import apply_erasure, count_failures, flagged_matching
from ion_erasure.gate_noise import cnot_noise
from ion_erasure.memory_circuit import Signature, memory_circuit


def test_all_uniform_pair_paulis() -> None:
    """One shared flag admits all sixteen equally weighted two-ion Pauli choices."""
    generators = [Signature((k,), k == 2) for k in range(4)]
    seen = set()
    for bits in itertools.product([0, 1], repeat=4):
        syndrome = np.zeros(4, dtype=bool)
        flip = apply_erasure(syndrome, generators, np.array(bits))
        assert flip == bits[2]
        seen.add(tuple(syndrome))
    assert len(seen) == 16


def test_flag_changes_correction() -> None:
    """The same syndrome can have a different logical correction when a gate is flagged."""
    model = stim.DetectorErrorModel("error(0.01) D0\nlogical_observable L0")
    assert flagged_matching(model, []).decode([1])[0] == 0
    assert flagged_matching(model, [Signature((0,), True)]).decode([1])[0] == 1


def test_noiseless_memory() -> None:
    """An ideal memory never changes the prepared logical Z parity."""
    noise = cnot_noise(IonRates(0, 0, 0, 0))
    assert count_failures(memory_circuit(3, noise), noise.flag, 50, 0) == 0


def test_single_data_error() -> None:
    """A deterministic data X fault has the logical prediction of its matching correction."""
    noise = cnot_noise(IonRates(0.001, 0.001, 0.001, 0))
    model = memory_circuit(3, noise).circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    circuit = stim.Circuit()
    inserted = False
    for op in memory_circuit(3, cnot_noise(IonRates(0, 0, 0, 0))).circuit:
        circuit.append(op)
        if op.name == "MR" and not inserted:
            circuit.append("X_ERROR", [1], 1)
            inserted = True
    syndromes, logical = circuit.compile_detector_sampler().sample(1, separate_observables=True)
    assert syndromes.any()
    assert flagged_matching(model, []).decode(syndromes[0])[0] == logical[0, 0]
