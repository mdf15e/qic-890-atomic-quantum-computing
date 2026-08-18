from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

import numpy as np

from src.simulations.physical.physical_bell import (
    BellEstimate,
    estimate_singlet_probability,
    exact_singlet_probability,
)
from src.simulations.physical.physical_coherence import (
    CoherenceEstimate,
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
)
from src.simulations.physical.physical_state_tomography import (
    allocate_tomography_shots,
    run_state_tomography_sweep,
)
from src.simulations.logging_utils import tee_stdout_to_file


# ==========================================
# Physical simulation configuration
# ==========================================
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
RESOURCE_INFIDELITY = 0.001
RESOURCE_COHERENCE_FRACTION = 0.20
RESOURCE_COHERENCE_PHASE = 0.35 * np.pi
BELL_SHOTS = 400_000
PAULI_SHOTS_PER_BASIS = 400_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEED = 24680
BIAS_CORRECT_COHERENCE = True
OUTPUT_PATH = Path("src/simulations/outputs/physical_fidelity_sweep.pdf")


@dataclass(frozen=True)
class PhysicalFidelityEstimate:
    """Combined Bell/coherence estimate of one physical resource-state fidelity."""

    bell: BellEstimate
    coherence: CoherenceEstimate
    s_hat_raw: float
    s_hat_physical: float
    fidelity_hat: float
    infidelity_hat: float
    used_bias_correction: bool

    @property
    def copies_used(self) -> int:
        return self.bell.copies_used + self.coherence.copies_used

    @property
    def physical_projection_applied(self) -> bool:
        return not np.isclose(self.s_hat_raw, self.s_hat_physical)


@dataclass(frozen=True)
class PhysicalProtocolSweepResult:
    """Bell, coherence, and combined results from one physical protocol sweep."""

    fidelity: FidelitySweepResult
    bell: ComponentSweepResult
    coherence: ComponentSweepResult
    estimates: tuple[PhysicalFidelityEstimate, ...]


def combine_physical_fidelity_estimates(
    bell: BellEstimate,
    coherence: CoherenceEstimate,
    *,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
) -> PhysicalFidelityEstimate:
    """Combine independently sampled Bell and coherence estimates."""
    coherence_squared = (
        coherence.coherence_squared_unbiased
        if bias_correct_coherence
        else coherence.coherence_squared_plugin
    )
    s_hat_raw = bell.d_hat + coherence_squared
    s_hat_physical = float(np.clip(s_hat_raw, 0.0, 0.25))
    infidelity_hat = 0.5 * (1.0 - np.sqrt(1.0 - 4.0 * s_hat_physical))
    return PhysicalFidelityEstimate(
        bell=bell,
        coherence=coherence,
        s_hat_raw=s_hat_raw,
        s_hat_physical=s_hat_physical,
        fidelity_hat=1.0 - infidelity_hat,
        infidelity_hat=infidelity_hat,
        used_bias_correction=bias_correct_coherence,
    )


def estimate_bell_d_standard_error(bell: BellEstimate) -> float:
    """Return the standard error of the Bell singlet-branch estimate d_hat."""
    return float(np.sqrt(bell.d_hat * (1.0 - bell.d_hat) / bell.shots))


def estimate_coherence_squared_standard_error(
    coherence: CoherenceEstimate,
    theta: float,
    *,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
) -> float:
    """Propagate X/Y/Z sampling variance to the coherence estimate |c|^2 by the delta method."""
    x_variance = max(0.0, 1.0 - coherence.x.mean**2) / coherence.x.shots
    y_variance = max(0.0, 1.0 - coherence.y.mean**2) / coherence.y.shots
    z_variance = max(0.0, 1.0 - coherence.z.mean**2) / coherence.z.shots
    sin_weight = float(np.sin(2.0 * theta))
    cos_weight = float(np.cos(2.0 * theta))

    if bias_correct_coherence:
        x_gradient = 0.5 * (
            (sin_weight**2) * coherence.x.shots * coherence.x.mean / (coherence.x.shots - 1.0)
            + sin_weight * cos_weight * coherence.y.mean
        )
        y_gradient = 0.5 * (
            (cos_weight**2) * coherence.y.shots * coherence.y.mean / (coherence.y.shots - 1.0)
            + sin_weight * cos_weight * coherence.x.mean
        )
        z_gradient = 0.5 * coherence.z.shots * coherence.z.mean / (coherence.z.shots - 1.0)
    else:
        x_gradient = 0.5 * coherence.a_hat * sin_weight
        y_gradient = 0.5 * coherence.a_hat * cos_weight
        z_gradient = 0.5 * coherence.z.mean

    coherence_variance = (
        (x_gradient**2) * x_variance + (y_gradient**2) * y_variance + (z_gradient**2) * z_variance
    )
    return float(np.sqrt(coherence_variance))


def estimate_infidelity_standard_error(
    estimate: PhysicalFidelityEstimate,
    theta: float,
) -> float:
    """Propagate Bell and Pauli sampling variances to infidelity by the delta method."""
    bell_standard_error = estimate_bell_d_standard_error(estimate.bell)
    coherence_standard_error = estimate_coherence_squared_standard_error(
        estimate.coherence, theta, bias_correct_coherence=estimate.used_bias_correction
    )
    s_standard_error = np.sqrt(bell_standard_error**2 + coherence_standard_error**2)
    discriminant = 1.0 - 4.0 * estimate.s_hat_physical
    if discriminant <= 0.0:
        return float("inf")
    return float(s_standard_error / np.sqrt(discriminant))


def estimate_physical_fidelity(
    *,
    theta: float,
    fidelity: float,
    coherence: complex,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> PhysicalFidelityEstimate:
    """Run the complete physical-level estimator using Qulacs measurement samples."""
    if fidelity < 0.5:
        raise ValueError("the high-fidelity inversion requires fidelity >= 1/2.")

    rho = physical_resource_density_matrix(theta, fidelity, coherence)
    component_seeds = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint32)
    bell = estimate_singlet_probability(rho, bell_shots, int(component_seeds[0]))
    coherence_estimate = estimate_coherence_squared(
        rho,
        theta,
        pauli_shots_per_basis,
        int(component_seeds[1]),
        readout_error_rate=pauli_readout_error_rate,
    )
    return combine_physical_fidelity_estimates(
        bell,
        coherence_estimate,
        bias_correct_coherence=bias_correct_coherence,
    )


def run_physical_protocol_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    resource_infidelity: float = RESOURCE_INFIDELITY,
    coherence_fraction: float = RESOURCE_COHERENCE_FRACTION,
    coherence_phase: float = RESOURCE_COHERENCE_PHASE,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> PhysicalProtocolSweepResult:
    """Estimate both protocol components and fidelity over selected theta/pi values."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")

    fidelity = 1.0 - resource_infidelity
    coherence = (
        coherence_fraction * np.sqrt(fidelity * (1.0 - fidelity)) * np.exp(1j * coherence_phase)
    )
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
        estimate = estimate_physical_fidelity(
            theta=theta,
            fidelity=fidelity,
            coherence=coherence,
            bell_shots=bell_shots,
            pauli_shots_per_basis=pauli_shots_per_basis,
            seed=int(sweep_seeds[index]),
            bias_correct_coherence=bias_correct_coherence,
            pauli_readout_error_rate=pauli_readout_error_rate,
        )
        rho = physical_resource_density_matrix(theta, fidelity, coherence)
        estimates.append(estimate)
        true_infidelities[index] = 1.0 - target_fidelity(rho, theta)
        estimated_infidelities[index] = estimate.infidelity_hat
        infidelity_standard_errors[index] = estimate_infidelity_standard_error(estimate, theta)
        exact_bell_values[index] = exact_singlet_probability(rho)
        estimated_bell_values[index] = estimate.bell.d_hat
        bell_standard_errors[index] = estimate_bell_d_standard_error(estimate.bell)
        exact_coherence_values[index] = exact_coherence_squared(rho, theta)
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


def run_physical_fidelity_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    resource_infidelity: float = RESOURCE_INFIDELITY,
    coherence_fraction: float = RESOURCE_COHERENCE_FRACTION,
    coherence_phase: float = RESOURCE_COHERENCE_PHASE,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> FidelitySweepResult:
    """Estimate general physical-state fidelity over selected theta/pi values."""
    return run_physical_protocol_sweep(
        theta_over_pi_values,
        resource_infidelity=resource_infidelity,
        coherence_fraction=coherence_fraction,
        coherence_phase=coherence_phase,
        bell_shots=bell_shots,
        pauli_shots_per_basis=pauli_shots_per_basis,
        seed=seed,
        bias_correct_coherence=bias_correct_coherence,
        pauli_readout_error_rate=pauli_readout_error_rate,
    ).fidelity


def _run_physical_fidelity_sweep_main(output_path: str | Path = OUTPUT_PATH) -> None:
    """Run the physical protocol and matched-budget tomography comparisons."""
    result = run_physical_fidelity_sweep(
        THETA_OVER_PI_VALUES,
        resource_infidelity=RESOURCE_INFIDELITY,
        coherence_fraction=RESOURCE_COHERENCE_FRACTION,
        coherence_phase=RESOURCE_COHERENCE_PHASE,
        bell_shots=BELL_SHOTS,
        pauli_shots_per_basis=PAULI_SHOTS_PER_BASIS,
        seed=RANDOM_SEED,
        bias_correct_coherence=BIAS_CORRECT_COHERENCE,
        pauli_readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )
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
    tomography_shots_by_basis = allocate_tomography_shots(copies_per_theta)
    tomography_result = run_state_tomography_sweep(
        THETA_OVER_PI_VALUES,
        resource_infidelity=RESOURCE_INFIDELITY,
        coherence_fraction=RESOURCE_COHERENCE_FRACTION,
        coherence_phase=RESOURCE_COHERENCE_PHASE,
        total_copies=copies_per_theta,
        seed=RANDOM_SEED + 1,
        readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )
    print(f"copies used per theta={copies_per_theta}")
    print(
        "state tomography copies per theta="
        f"{sum(tomography_shots_by_basis.values())} "
        f"(X={tomography_shots_by_basis['X']}, "
        f"Y={tomography_shots_by_basis['Y']}, Z={tomography_shots_by_basis['Z']})"
    )
    saved_path = save_fidelity_sweep_plot(
        result,
        output_path,
        title="General physical-state infidelity estimation",
        estimate_label=f"Proposed protocol (N={copies_per_theta:,})",
        comparison_result=tomography_result,
        comparison_label=f"State tomography (N={sum(tomography_shots_by_basis.values()):,})",
    )
    print(f"saved plot={saved_path}")


def main(output_path: str | Path = OUTPUT_PATH) -> None:
    """Run the physical sweep and save console output next to the PDF."""
    output_path = Path(output_path)
    log_path = output_path.with_suffix(".txt")
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving physical log to {saved_log_path}")
        _run_physical_fidelity_sweep_main(output_path)


if __name__ == "__main__":
    main()
