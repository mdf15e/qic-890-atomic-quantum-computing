"""Verify the complete three-round circuit and its observable convention."""

from importlib import import_module

import numpy as np
import pytest

from src.ion_erasure.atomic_rates import match_gate_rate
from src.ion_erasure.gate_noise import cnot_noise
from src.ion_erasure.memory_circuit import memory_circuit

patch = import_module("src.full-simulation-d3.surface_code")
Fault = import_module("src.full-simulation-d3.noise").Fault


def test_noiseless_memory() -> None:
    """Clean rounds have no detection events even when individual X outcomes vary."""
    code = patch.SurfaceCode()
    assert code.n_qubit() == 17
    assert code.num_gates == 72
    for seed in range(10):
        syndrome, logical = code.shot({}, "interrupted", seed)
        assert syndrome.shape == (24,)
        assert not syndrome.any() and not logical


def test_all_single_fault_signatures() -> None:
    """Match the detector and logical effects of X and Z on all 144 CNOT outputs."""
    code = patch.SurfaceCode()
    _, rates = match_gate_rate("metastable", 0.01)
    baseline = memory_circuit(3, cnot_noise(rates))
    assert len(baseline.erasures) == code.num_gates
    for i, signatures in enumerate(baseline.erasures):
        for pair, sig in zip(((1, 0), (3, 0), (0, 1), (0, 3)), signatures, strict=True):
            detectors, flip = code.shot({i: Fault(pair)}, "pauli", i)
            assert tuple(np.flatnonzero(detectors)) == sig.detectors
            assert flip == sig.logical


def test_invalid_schedule_inputs() -> None:
    """Reject undefined model names or faults outside the three rounds."""
    code = patch.SurfaceCode()
    with pytest.raises(ValueError):
        code.shot({}, "unknown", 0)
    with pytest.raises(ValueError):
        code.shot({72: Fault((1, 0))}, "interrupted", 0)
