"""Bound block failure from the logical ambiguity of flagged CNOT outputs."""

from collections.abc import Iterable

import numpy as np

from ..circuits.fault_matrix import FaultMatrix


def ambiguity(masks: Iterable[int], k: int) -> int:
    """Compute rank([H;L])-rank(H) by pivoting on high detector bits first."""
    pivots: dict[int, int] = {}
    for value in masks:
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = value
                break
            value ^= pivots[pivot]
    return sum(bit < k for bit in pivots)


def ranks(faults: FaultMatrix, flags: np.ndarray) -> np.ndarray:
    """Return the number of independent hidden logical flips for each pattern."""
    k = faults.logical.shape[0]
    if flags.dtype != bool or flags.shape[1] != len(faults.columns):
        raise ValueError("expected one boolean flag per CNOT")
    if not flags.any():
        return np.zeros(len(flags), dtype=int)
    return np.array(
        [ambiguity((faults.masks[i] for i in faults.columns[row, :2].flat), k) for row in flags]
    )


def sample_bounds(faults: FaultMatrix, probability: float, shots: int, seed: int) -> np.ndarray:
    """Draw only gate flags for a decoder-independent estimate without Pauli sampling."""
    if not 0 <= probability <= 1 or shots < 1:
        raise ValueError("invalid probability or shot count")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    return np.concatenate(
        [
            ranks(faults, rng.random((min(128, shots - i), len(faults.columns))) < probability)
            for i in range(0, shots, 128)
        ]
    )
