"""Test replacement sampling and replay of the observed flag stream."""

import numpy as np

from ion_erasure.analysis.logical_bound import ranks, sample_bounds
from ion_erasure.circuits.fault_matrix import fault_matrix
from ion_erasure.circuits.sampling import sample
from ion_erasure.experiment import ideal_memory
from ion_erasure.gate_noise import GateNoise


def test_uniform_replacement() -> None:
    """Even a deterministic pre-existing Pauli is absorbed by a full reset."""
    c = ideal_memory("surface", "9_1_3", 1)
    f = fault_matrix(c)
    noise = GateNoise(1.0, (0.0, 1.0) + (0.0,) * 14)
    batches = list(sample(c, f, noise, 2048, 54))
    assert all(b.flags.all() for b in batches)
    assert abs(np.mean(np.vstack([b.logical for b in batches])) - 0.5) < 0.04
    assert np.all(np.abs(np.vstack([b.syndrome for b in batches]).mean(0) - 0.5) < 0.05)


def test_same_flags() -> None:
    """The bound-only and memory experiments reuse the same seeded erasures."""
    c = ideal_memory("surface", "9_1_3", 3)
    f = fault_matrix(c)
    noise = GateNoise(0.08, (1.0,) + (0.0,) * 15)
    observed = np.concatenate([ranks(f, b.flags) for b in sample(c, f, noise, 301, 52)])
    assert np.array_equal(observed, sample_bounds(f, 0.08, 301, 52))
