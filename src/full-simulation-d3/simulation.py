"""Compare interrupted MS trajectories with a paired Pauli control and independent Stim runs."""

import numpy as np
from scipy.stats import binomtest

from src.ion_erasure.atomic_rates import match_gate_rate
from src.ion_erasure.decode import count_failures, flagged_matching
from src.ion_erasure.gate_noise import cnot_noise
from src.ion_erasure.memory_circuit import memory_circuit

from .noise import sample_faults
from .surface_code import SurfaceCode


def interval(count: int, shots: int, confidence: float = 0.95) -> tuple[float, float]:
    """Return an exact two-sided Clopper-Pearson interval, including zero counts."""
    ci = binomtest(count, shots).proportion_ci(confidence_level=confidence, method="exact")
    return float(ci.low), float(ci.high)


def paired_stats(pauli_only: int, interrupted_only: int, shots: int) -> dict:
    """Bound the paired risk difference using simultaneous intervals for discordant shots."""
    if min(pauli_only, interrupted_only) < 0 or pauli_only + interrupted_only > shots or shots < 1:
        raise ValueError("inconsistent paired counts")
    # Each interval misses with probability at most 2.5%, irrespective of dependence.
    lower_a, upper_a = interval(pauli_only, shots, 0.975)
    lower_c, upper_c = interval(interrupted_only, shots, 0.975)
    return dict(
        pauli_only=pauli_only,
        interrupted_only=interrupted_only,
        delta=(interrupted_only - pauli_only) / shots,
        delta_low95=lower_c - upper_a,
        delta_high95=upper_c - lower_a,
    )


def run_point(
    encoding: str, gate_rate: float, shots: int, seed: int, stim_shots: int | None = None
) -> dict:
    """Compare both Qulacs modes with identical ion faults and a fixed matching decoder."""
    if stim_shots is None:
        stim_shots = shots
    if shots < 1 or stim_shots < 1 or seed < 0:
        raise ValueError("shot counts must be positive and the seed nonnegative")
    if encoding not in ("ground", "metastable"):
        raise ValueError("invalid encoding")
    ratio, rates = match_gate_rate(encoding, gate_rate)
    noise = cnot_noise(rates)
    code = SurfaceCode()
    memory = memory_circuit(code.distance, noise)
    if memory.num_gates != code.num_gates:
        raise ValueError("inconsistent CNOT counts")
    model = memory.circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    unflagged = flagged_matching(model, [])
    events, measurements, reference = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(events)
    trajectory_seeds = measurements.generate_state(shots, dtype=np.uint64)
    counts = np.zeros((2, 2), dtype=int)
    flags_seen = 0
    interrupted_gates = 0
    affected_shots = 0
    for trajectory_seed in trajectory_seeds:
        faults = sample_faults(rates, memory.num_gates, rng)
        flags = [i for i, fault in faults.items() if fault.flagged]
        flags_seen += len(flags)
        hidden = sum(fault.side is not None for fault in faults.values())
        interrupted_gates += hidden
        matching = unflagged
        if flags:
            erased = [sig for i in flags for sig in memory.erasures[i]]
            matching = flagged_matching(model, erased)

        # Only flags and syndrome bits are available to the decoder.
        syndrome, actual = code.shot(faults, "pauli", int(trajectory_seed))
        pauli = int(matching.decode(syndrome)[0] != actual)
        interrupted = pauli
        if hidden:
            affected_shots += 1
            syndrome, actual = code.shot(faults, "interrupted", int(trajectory_seed))
            interrupted = int(matching.decode(syndrome)[0] != actual)
        counts[pauli, interrupted] += 1

    stim_seed = int(reference.generate_state(1, dtype=np.uint64)[0])
    stim_failures = count_failures(memory, noise.flag, stim_shots, stim_seed)
    row = dict(
        encoding=encoding,
        gate_rate=gate_rate,
        distance=code.distance,
        rounds=code.rounds,
        gates=code.num_gates,
        shots=shots,
        seed=seed,
        stim_shots=stim_shots,
        stim_seed=stim_seed,
        detuning_ratio=ratio,
        ion_bit=rates.bit,
        ion_phase=rates.phase,
        ion_leakage=rates.leakage,
        ion_erasure=rates.erasure,
        gate_flag=noise.flag,
        flags_seen=flags_seen,
        interrupted_gates=interrupted_gates,
        affected_shots=affected_shots,
        both_failed=int(counts[1, 1]),
        **paired_stats(int(counts[1, 0]), int(counts[0, 1]), shots),
    )
    for label, failures, total in (
        ("stim", stim_failures, stim_shots),
        ("pauli", int(counts[1, :].sum()), shots),
        ("interrupted", int(counts[:, 1].sum()), shots),
    ):
        row[f"{label}_failures"] = failures
        row[label] = failures / total
        row[f"{label}_low95"], row[f"{label}_high95"] = interval(failures, total)
    return row
