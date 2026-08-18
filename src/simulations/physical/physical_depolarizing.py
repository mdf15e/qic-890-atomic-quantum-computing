from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from qulacs import DensityMatrix
from qulacs.gate import DepolarizingNoise

from src.simulations.physical.physical import (
    PhysicalFidelityEstimate,
    PhysicalProtocolSweepResult,
    combine_physical_fidelity_estimates,
    estimate_bell_d_standard_error,
    estimate_coherence_squared_standard_error,
    estimate_infidelity_standard_error,
)
from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.physical.physical_bell import (
    BellEstimate,
    build_bell_measurement_circuit,
    exact_singlet_probability,
)
from src.simulations.physical.physical_coherence import (
    estimate_coherence_squared,
    exact_coherence_squared,
)
from src.simulations.physical.physical_plot import (
    ComponentSweepResult,
    FidelitySweepResult,
    save_fidelity_sweep_plot,
)
from src.simulations.physical.physical_state import (
    physical_resource_density_matrix,
    target_fidelity,
    validate_density_matrix,
)


# ==========================================
# Depolarizing-channel simulation configuration
# ==========================================
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
DEPOLARIZING_ERROR_PROBABILITY = 0.0015
BELL_SHOTS = 100_000
PAULI_SHOTS_PER_BASIS = 100_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEED = 24680
BIAS_CORRECT_COHERENCE = True
OUTPUT_PATH = Path("src/simulations/outputs/physical_depolarizing_fidelity_sweep.pdf")


def apply_depolarizing_channel(rho: np.ndarray, error_probability: float) -> np.ndarray:
    """Apply the Qulacs channel with total X/Y/Z error probability p."""
    if not 0.0 <= error_probability <= 1.0:
        raise ValueError("error_probability must satisfy 0 <= p <= 1.")

    state = DensityMatrix(1)
    state.load(validate_density_matrix(rho))
    DepolarizingNoise(0, error_probability).update_quantum_state(state)
    return validate_density_matrix(np.asarray(state.get_matrix(), dtype=np.complex128))


def independently_depolarized_pair_density_matrix(
    theta: float,
    error_probability: float,
) -> np.ndarray:
    """Prepare two ideal copies and apply independent depolarizing channels to them."""
    if not 0.0 <= error_probability <= 1.0:
        raise ValueError("error_probability must satisfy 0 <= p <= 1.")

    ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)
    state = DensityMatrix(2)
    state.load(np.kron(ideal_rho, ideal_rho))
    DepolarizingNoise(0, error_probability).update_quantum_state(state)
    DepolarizingNoise(1, error_probability).update_quantum_state(state)
    return np.asarray(state.get_matrix(), dtype=np.complex128)


def estimate_independently_depolarized_singlet_probability(
    theta: float,
    error_probability: float,
    shots: int,
    seed: int,
) -> BellEstimate:
    """Estimate the singlet rate after independently depolarizing both Bell inputs."""
    if shots <= 0:
        raise ValueError("shots must be positive.")

    state = DensityMatrix(2)
    state.load(independently_depolarized_pair_density_matrix(theta, error_probability))
    build_bell_measurement_circuit().update_quantum_state(state)
    samples = state.sampling(shots, seed)
    return BellEstimate(
        shots=shots,
        singlet_count=sum(sample == 0b11 for sample in samples),
    )


def estimate_depolarizing_fidelity(
    *,
    theta: float,
    error_probability: float = DEPOLARIZING_ERROR_PROBABILITY,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> PhysicalFidelityEstimate:
    """Estimate fidelity after independent Qulacs depolarizing channels."""
    component_seeds = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint32)
    bell = estimate_independently_depolarized_singlet_probability(
        theta,
        error_probability,
        bell_shots,
        int(component_seeds[0]),
    )

    ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)
    noisy_rho = apply_depolarizing_channel(ideal_rho, error_probability)
    coherence = estimate_coherence_squared(
        noisy_rho,
        theta,
        pauli_shots_per_basis,
        int(component_seeds[1]),
        readout_error_rate=pauli_readout_error_rate,
    )
    return combine_physical_fidelity_estimates(
        bell,
        coherence,
        bias_correct_coherence=bias_correct_coherence,
    )


def run_depolarizing_protocol_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    error_probability: float = DEPOLARIZING_ERROR_PROBABILITY,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> PhysicalProtocolSweepResult:
    """Estimate both protocol components after independent depolarizing channels."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")

    sweep_seeds = np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint32)
    true_infidelities = np.empty(theta_values.size)
    estimated_infidelities = np.empty(theta_values.size)
    infidelity_standard_errors = np.empty(theta_values.size)
    exact_bell_values = np.empty(theta_values.size)
    estimated_bell_values = np.empty(theta_values.size)
    bell_standard_errors = np.empty(theta_values.size)
    exact_coherence_values = np.empty(theta_values.size)
    estimated_coherence_values = np.empty(theta_values.size)
    coherence_standard_errors = np.empty(theta_values.size)
    estimates: list[PhysicalFidelityEstimate] = []

    for index, theta_over_pi in enumerate(theta_values):
        theta = float(theta_over_pi * np.pi)
        ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)
        noisy_rho = apply_depolarizing_channel(ideal_rho, error_probability)
        estimate = estimate_depolarizing_fidelity(
            theta=theta,
            error_probability=error_probability,
            bell_shots=bell_shots,
            pauli_shots_per_basis=pauli_shots_per_basis,
            seed=int(sweep_seeds[index]),
            bias_correct_coherence=bias_correct_coherence,
            pauli_readout_error_rate=pauli_readout_error_rate,
        )
        estimates.append(estimate)
        true_infidelities[index] = 1.0 - target_fidelity(noisy_rho, theta)
        estimated_infidelities[index] = estimate.infidelity_hat
        infidelity_standard_errors[index] = estimate_infidelity_standard_error(estimate, theta)
        exact_bell_values[index] = exact_singlet_probability(noisy_rho)
        estimated_bell_values[index] = estimate.bell.d_hat
        bell_standard_errors[index] = estimate_bell_d_standard_error(estimate.bell)
        exact_coherence_values[index] = exact_coherence_squared(noisy_rho, theta)
        estimated_coherence_values[index] = (
            estimate.coherence.coherence_squared_unbiased
            if bias_correct_coherence
            else estimate.coherence.coherence_squared_plugin
        )
        coherence_standard_errors[index] = estimate_coherence_squared_standard_error(
            estimate.coherence,
            theta,
            bias_correct_coherence=bias_correct_coherence,
        )

    return PhysicalProtocolSweepResult(
        fidelity=FidelitySweepResult(
            theta_over_pi=theta_values,
            true_infidelities=true_infidelities,
            estimated_infidelities=estimated_infidelities,
            infidelity_standard_errors=infidelity_standard_errors,
        ),
        bell=ComponentSweepResult(
            theta_over_pi=theta_values,
            exact_values=exact_bell_values,
            estimated_values=estimated_bell_values,
            standard_errors=bell_standard_errors,
        ),
        coherence=ComponentSweepResult(
            theta_over_pi=theta_values,
            exact_values=exact_coherence_values,
            estimated_values=estimated_coherence_values,
            standard_errors=coherence_standard_errors,
        ),
        estimates=tuple(estimates),
    )


def run_depolarizing_fidelity_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    error_probability: float = DEPOLARIZING_ERROR_PROBABILITY,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> FidelitySweepResult:
    """Estimate depolarized resource-state fidelity over selected theta/pi values."""
    return run_depolarizing_protocol_sweep(
        theta_over_pi_values,
        error_probability=error_probability,
        bell_shots=bell_shots,
        pauli_shots_per_basis=pauli_shots_per_basis,
        seed=seed,
        bias_correct_coherence=bias_correct_coherence,
        pauli_readout_error_rate=pauli_readout_error_rate,
    ).fidelity


def _run_depolarizing_fidelity_sweep_main(output_path: str | Path = OUTPUT_PATH) -> None:
    """Run and plot the fidelity sweep for an isotropic depolarizing channel."""
    result = run_depolarizing_fidelity_sweep(
        THETA_OVER_PI_VALUES,
        error_probability=DEPOLARIZING_ERROR_PROBABILITY,
        bell_shots=BELL_SHOTS,
        pauli_shots_per_basis=PAULI_SHOTS_PER_BASIS,
        seed=RANDOM_SEED,
        bias_correct_coherence=BIAS_CORRECT_COHERENCE,
        pauli_readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )
    print(f"depolarizing error probability={DEPOLARIZING_ERROR_PROBABILITY:.6f}")
    print(f"paper per-Pauli error rate={DEPOLARIZING_ERROR_PROBABILITY / 3.0:.6f}")
    for theta_over_pi, true_infidelity, estimated_infidelity in zip(
        result.theta_over_pi,
        result.true_infidelities,
        result.estimated_infidelities,
        strict=True,
    ):
        print(
            f"theta/pi={theta_over_pi:.4f}: true infidelity={true_infidelity:.6f}, "
            f"estimated infidelity={estimated_infidelity:.6f}"
        )
    copies_per_theta = (2 * BELL_SHOTS) + (3 * PAULI_SHOTS_PER_BASIS)
    print(f"copies used per theta={copies_per_theta}")
    saved_path = save_fidelity_sweep_plot(
        result,
        output_path,
        title="Depolarizing-channel fidelity estimation",
    )
    print(f"saved plot={saved_path}")


def main(output_path: str | Path = OUTPUT_PATH) -> None:
    """Run the depolarizing sweep and save console output next to the PDF."""
    output_path = Path(output_path)
    log_path = output_path.with_suffix(".txt")
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving depolarizing physical log to {saved_log_path}")
        _run_depolarizing_fidelity_sweep_main(output_path)


if __name__ == "__main__":
    main()
