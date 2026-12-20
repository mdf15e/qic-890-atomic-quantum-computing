"""Sample the physical Pauli channel and independent gate flags before decoding."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import stim

from ..gate_noise import GateNoise
from .fault_matrix import FaultMatrix


@dataclass
class Shots:
    """Store decoder inputs separately from the logical values used to score predictions."""

    syndrome: np.ndarray
    flags: np.ndarray
    logical: np.ndarray


def noisy_circuit(ideal: stim.Circuit, noise: GateNoise) -> stim.Circuit:
    """Insert the conditional Pauli channel once after every CNOT."""
    out = stim.Circuit()
    for op in ideal.flattened():
        out.append(op)
        if op.name == "CX" and any(noise.paulis[1:]):
            out.append("PAULI_CHANNEL_2", op.targets_copy(), noise.paulis[1:])
    return out


def sample(
    ideal: stim.Circuit,
    faults: FaultMatrix,
    noise: GateNoise,
    shots: int,
    seed: int,
    batch: int = 128,
) -> Iterator[Shots]:
    """Sample correlated Paulis with Stim and apply fair X components on erased outputs."""
    if shots < 1 or batch < 1:
        raise ValueError("shots and batch size must be positive")
    s1, s2, s3 = np.random.SeedSequence(seed).spawn(3)
    flags_rng, bits_rng = np.random.default_rng(s1), np.random.default_rng(s2)
    sampler = noisy_circuit(ideal, noise).compile_detector_sampler(
        seed=int(s3.generate_state(1, np.uint64)[0])
    )
    for start in range(0, shots, batch):
        size = min(batch, shots - start)
        synd, logical = sampler.sample(size, separate_observables=True)
        synd = synd[:, faults.detector_ids].astype(np.uint8)
        flags = flags_rng.random((size, len(faults.columns))) < noise.flag
        if flags.any():
            # Uniform random Pauli components absorb any previously sampled Pauli.
            # Z components affect neither Z comparisons nor logical Z outcomes.
            trial, gate = np.nonzero(flags)
            ids = faults.columns[gate, :2]
            flips = bits_rng.integers(2, size=ids.shape, dtype=np.uint8)
            errors = np.zeros((size, len(faults.masks)), dtype=np.uint8)
            np.bitwise_xor.at(errors, (trial.repeat(2), ids.ravel()), flips.ravel())
            synd ^= (faults.checks @ errors[:, :-1].T).T % 2
            logical ^= ((faults.logical @ errors[:, :-1].T).T % 2).astype(bool)
        yield Shots(synd, flags, logical)
