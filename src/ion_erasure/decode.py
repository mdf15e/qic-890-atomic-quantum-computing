"""Sample the memory and decode each syndrome with its own set of flagged gates."""

import numpy as np
import pymatching
import stim

from .memory_circuit import MemoryCircuit, Signature


def flagged_matching(
    model: stim.DetectorErrorModel, erased: list[Signature]
) -> pymatching.Matching:
    """Make fair Pauli errors at the known erased locations zero-cost matching edges."""
    matching = pymatching.Matching.from_detector_error_model(model)
    matching.ensure_num_fault_ids(1)
    for signature in erased:
        nodes = signature.detectors
        faults = {0} if signature.logical else set()
        if len(nodes) == 1:
            matching.add_boundary_edge(
                nodes[0], fault_ids=faults, weight=0, merge_strategy="smallest-weight"
            )
        elif len(nodes) == 2:
            matching.add_edge(*nodes, fault_ids=faults, weight=0, merge_strategy="smallest-weight")
    return matching


def apply_erasure(syndrome: np.ndarray, generators: list[Signature], bits: np.ndarray) -> bool:
    """Apply fair X and Z bits on both ions and return the change in logical parity."""
    logical = False
    for signature, apply in zip(generators, bits, strict=True):
        if apply:
            for index in signature.detectors:
                syndrome[index] ^= True
            logical ^= signature.logical
    return logical


def count_failures(memory: MemoryCircuit, flag_probability: float, shots: int, seed: int) -> int:
    """Sample conditional Pauli faults with Stim and decode shared two-ion erasures."""
    if shots < 1 or seed < 0 or not 0 <= flag_probability <= 1:
        raise ValueError("invalid shot count, seed, or erasure probability")
    if flag_probability and len(memory.erasures) != memory.num_gates:
        raise ValueError("missing gate locations for erasure sampling")
    streams = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(streams[0])
    sampler = memory.circuit.compile_detector_sampler(
        seed=int(streams[1].generate_state(1, dtype=np.uint64)[0])
    )
    # Independent graphlike components approximate disjoint Pauli alternatives
    # only for matching weights. Stim samples the original categorical channel.
    model = memory.circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    unflagged = flagged_matching(model, [])
    failures = 0
    for start in range(0, shots, 256):
        size = min(256, shots - start)
        syndromes, outcomes = sampler.sample(size, separate_observables=True)
        if not flag_probability:
            predictions = unflagged.decode_batch(syndromes)
            failures += int(np.count_nonzero(predictions[:, 0] != outcomes[:, 0]))
            continue
        flags = rng.random((size, memory.num_gates)) < flag_probability
        for row, fired in enumerate(flags):
            # A uniform two-ion Pauli absorbs any previously sampled Pauli at
            # this gate. Clifford propagation lets us apply it at the detectors.
            generators = [g for gate in np.flatnonzero(fired) for g in memory.erasures[gate]]
            true_parity = outcomes[row, 0] ^ apply_erasure(
                syndromes[row], generators, rng.integers(2, size=len(generators))
            )
            matching = flagged_matching(model, generators) if generators else unflagged
            prediction = matching.decode(syndromes[row])[0]
            failures += int(prediction != true_parity)
    return failures
