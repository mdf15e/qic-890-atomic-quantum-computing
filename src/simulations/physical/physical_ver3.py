from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.physical.physical import (
    BIAS_CORRECT_COHERENCE,
    estimate_bell_d_standard_error,
)
from src.simulations.physical.physical_bell import (
    BellEstimate,
    estimate_singlet_probability,
    exact_singlet_probability,
)
from src.simulations.physical.physical_coherence import (
    PAULI_BASES,
    PauliEstimate,
    estimate_pauli_mean,
    sample_pauli_outcomes,
)
from src.simulations.physical.physical_state import validate_density_matrix
from src.simulations.physical.physical_ver2 import FlammiaLiuEstimate


# ==========================================
# General physical-state configuration
# ==========================================
TARGET_ALPHA = np.sqrt(0.50) + 0.0j
TARGET_BETA = np.sqrt(0.50) * np.exp(0.37j * np.pi)

RESOURCE_INFIDELITY = 0.002
RESOURCE_COHERENCE_FRACTION = 0.20
RESOURCE_COHERENCE_PHASE = 0.4 * np.pi

BELL_SHOTS = 40_000
PAULI_SHOTS_PER_BASIS = 10_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEEDS = [24600, 24601, 24602, 24603,24604, 24605, 24606, 24607, 24608, 24609, 24610, 24611, 24612, 24613, 24614, 24615, 24616, 24617, 24618, 24619]
BIAS_CORRECT_GENERAL_COHERENCE = BIAS_CORRECT_COHERENCE

OUTPUT_ROOT = Path("src/simulations/outputs")
OUTPUT_BELL_FILENAME = "physical_general_state_bell_d.pdf"
OUTPUT_COHERENCE_FILENAME = "physical_general_state_coherence_c2.pdf"
OUTPUT_FIDELITY_FILENAME = "physical_general_state_fidelity_flammia_liu.pdf"

DEFAULT_RANDOM_SEED = RANDOM_SEEDS[0]


@dataclass(frozen=True)
class GeneralCoherenceEstimate:
    """Pauli estimates and the resulting coherence squared for an arbitrary target."""

    x: PauliEstimate
    y: PauliEstimate
    z: PauliEstimate
    coherence_squared_plugin: float
    coherence_squared_unbiased: float

    @property
    def copies_used(self) -> int:
        """Return the number of resource states measured in the three Pauli bases."""
        return self.x.shots + self.y.shots + self.z.shots


@dataclass(frozen=True)
class GeneralPhysicalFidelityEstimate:
    """Combined Bell and coherence estimate for an arbitrary one-qubit target."""

    bell: BellEstimate
    coherence: GeneralCoherenceEstimate
    s_hat_raw: float
    s_hat_physical: float
    fidelity_hat: float
    infidelity_hat: float
    used_bias_correction: bool

    @property
    def copies_used(self) -> int:
        """Return the total number of resource states used by the proposed protocol."""
        return self.bell.copies_used + self.coherence.copies_used

    @property
    def physical_projection_applied(self) -> bool:
        """Return whether the estimate was clipped to the physical inversion interval."""
        return not np.isclose(self.s_hat_raw, self.s_hat_physical)


@dataclass(frozen=True)
class GeneralStateSimulationResult:
    """Exact quantities and sampled estimates for one configured target and noisy state."""

    target: np.ndarray
    noisy_state: np.ndarray
    exact_infidelity: float
    exact_bell: float
    exact_coherence_squared: float
    protocol: GeneralPhysicalFidelityEstimate
    protocol_infidelity_standard_error: float
    bell_standard_error: float
    coherence_standard_error: float
    dfe: FlammiaLiuEstimate


def validate_target_amplitudes(alpha: complex, beta: complex) -> np.ndarray:
    """Validate normalized amplitudes and return the corresponding target vector."""
    target = np.asarray([alpha, beta], dtype=np.complex128)
    if not np.all(np.isfinite(target)):
        raise ValueError("alpha and beta must be finite complex numbers.")
    norm_squared = float(np.real(np.vdot(target, target)))
    if not np.isclose(norm_squared, 1.0, atol=1.0e-12):
        raise ValueError("alpha and beta must satisfy |alpha|^2 + |beta|^2 = 1.")
    return target


def target_basis(alpha: complex, beta: complex) -> np.ndarray:
    """Return a unitary whose columns are the target and one orthogonal state."""
    target = validate_target_amplitudes(alpha, beta)
    orthogonal = np.asarray([-np.conj(beta), np.conj(alpha)], dtype=np.complex128)
    return np.column_stack((target, orthogonal))


def general_target_density_matrix(alpha: complex, beta: complex) -> np.ndarray:
    """Return the density matrix of alpha|0> + beta|1>."""
    target = validate_target_amplitudes(alpha, beta)
    return np.outer(target, target.conj())


def general_noisy_density_matrix(
    alpha: complex,
    beta: complex,
    *,
    fidelity: float,
    coherence: complex,
) -> np.ndarray:
    """Construct an arbitrary valid noisy state in the target and orthogonal basis."""
    if not 0.0 <= fidelity <= 1.0:
        raise ValueError("fidelity must satisfy 0 <= fidelity <= 1.")
    if abs(coherence) ** 2 > fidelity * (1.0 - fidelity) + 1.0e-14:
        raise ValueError("coherence violates positivity: |c|^2 must not exceed F(1-F).")

    basis = target_basis(alpha, beta)
    matrix_in_target_basis = np.asarray(
        [[fidelity, coherence], [np.conj(coherence), 1.0 - fidelity]],
        dtype=np.complex128,
    )
    return validate_density_matrix(basis @ matrix_in_target_basis @ basis.conj().T)


def target_pauli_means(alpha: complex, beta: complex) -> dict[str, float]:
    """Return the I, X, Y, and Z expectation values of the configured target."""
    target = validate_target_amplitudes(alpha, beta)
    overlap = np.conj(target[0]) * target[1]
    return {
        "I": 1.0,
        "X": float(2.0 * np.real(overlap)),
        "Y": float(2.0 * np.imag(overlap)),
        "Z": float(abs(target[0]) ** 2 - abs(target[1]) ** 2),
    }


def exact_target_fidelity(rho: np.ndarray, alpha: complex, beta: complex) -> float:
    """Return the fidelity between a density matrix and the configured pure target."""
    matrix = validate_density_matrix(rho)
    target = validate_target_amplitudes(alpha, beta)
    return float(np.real(np.vdot(target, matrix @ target)))


def exact_general_coherence_squared(
    rho: np.ndarray,
    alpha: complex,
    beta: complex,
) -> float:
    """Return the squared off-diagonal element in the configured target basis."""
    matrix = validate_density_matrix(rho)
    basis = target_basis(alpha, beta)
    coherence = np.vdot(basis[:, 0], matrix @ basis[:, 1])
    return float(abs(coherence) ** 2)


def _unbiased_squared_mean(estimate: PauliEstimate) -> float:
    """Return the unbiased square of one Pauli expectation estimate."""
    if estimate.shots < 2:
        raise ValueError("at least two shots are required for unbiased squared means.")
    return (estimate.shots * estimate.mean**2 - 1.0) / (estimate.shots - 1.0)


def combine_general_pauli_estimates(
    x: PauliEstimate,
    y: PauliEstimate,
    z: PauliEstimate,
    alpha: complex,
    beta: complex,
) -> GeneralCoherenceEstimate:
    """Estimate coherence squared from independent X, Y, and Z sample means."""
    estimates = (x, y, z)
    for expected_basis, estimate in zip(PAULI_BASES, estimates, strict=True):
        if estimate.basis != expected_basis:
            raise ValueError(f"expected {expected_basis} estimate, got {estimate.basis}.")

    target_bloch = np.asarray(
        [target_pauli_means(alpha, beta)[basis] for basis in PAULI_BASES],
        dtype=float,
    )
    sampled_bloch = np.asarray([estimate.mean for estimate in estimates], dtype=float)
    target_component = float(np.dot(target_bloch, sampled_bloch))
    plugin = 0.25 * (float(np.dot(sampled_bloch, sampled_bloch)) - target_component**2)

    squared_means = np.asarray(
        [_unbiased_squared_mean(estimate) for estimate in estimates],
        dtype=float,
    )
    unbiased = 0.25 * float(
        np.sum((1.0 - target_bloch**2) * squared_means)
        - 2.0
        * sum(
            target_bloch[first]
            * target_bloch[second]
            * sampled_bloch[first]
            * sampled_bloch[second]
            for first in range(3)
            for second in range(first + 1, 3)
        )
    )
    return GeneralCoherenceEstimate(
        x=x,
        y=y,
        z=z,
        coherence_squared_plugin=plugin,
        coherence_squared_unbiased=unbiased,
    )


def estimate_general_coherence_squared(
    rho: np.ndarray,
    alpha: complex,
    beta: complex,
    *,
    shots_per_basis: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> GeneralCoherenceEstimate:
    """Sample X, Y, and Z with Qulacs and estimate coherence squared."""
    if shots_per_basis < 2:
        raise ValueError("shots_per_basis must be at least two.")
    basis_seeds = np.random.SeedSequence(seed).generate_state(3, dtype=np.uint32)
    estimates = tuple(
        estimate_pauli_mean(
            rho,
            basis,
            shots_per_basis,
            int(basis_seed),
            readout_error_rate=readout_error_rate,
        )
        for basis, basis_seed in zip(PAULI_BASES, basis_seeds, strict=True)
    )
    return combine_general_pauli_estimates(
        estimates[0],
        estimates[1],
        estimates[2],
        alpha,
        beta,
    )


def combine_general_fidelity_estimates(
    bell: BellEstimate,
    coherence: GeneralCoherenceEstimate,
    *,
    bias_correct_coherence: bool = BIAS_CORRECT_GENERAL_COHERENCE,
) -> GeneralPhysicalFidelityEstimate:
    """Combine the Bell and coherence estimates on the high-fidelity branch."""
    coherence_squared = (
        coherence.coherence_squared_unbiased
        if bias_correct_coherence
        else coherence.coherence_squared_plugin
    )
    s_hat_raw = bell.d_hat + coherence_squared
    s_hat_physical = float(np.clip(s_hat_raw, 0.0, 0.25))
    infidelity_hat = 0.5 * (1.0 - np.sqrt(1.0 - 4.0 * s_hat_physical))
    return GeneralPhysicalFidelityEstimate(
        bell=bell,
        coherence=coherence,
        s_hat_raw=s_hat_raw,
        s_hat_physical=s_hat_physical,
        fidelity_hat=1.0 - infidelity_hat,
        infidelity_hat=infidelity_hat,
        used_bias_correction=bias_correct_coherence,
    )


def estimate_general_coherence_standard_error(
    estimate: GeneralCoherenceEstimate,
    alpha: complex,
    beta: complex,
    *,
    bias_correct_coherence: bool,
) -> float:
    """Propagate Pauli sampling variance to the general coherence estimate."""
    estimates = (estimate.x, estimate.y, estimate.z)
    target_bloch = np.asarray(
        [target_pauli_means(alpha, beta)[basis] for basis in PAULI_BASES],
        dtype=float,
    )
    sampled_bloch = np.asarray([basis_estimate.mean for basis_estimate in estimates])
    variances = np.asarray(
        [
            max(0.0, 1.0 - basis_estimate.mean**2) / basis_estimate.shots
            for basis_estimate in estimates
        ]
    )
    target_component = float(np.dot(target_bloch, sampled_bloch))
    if bias_correct_coherence:
        gradients = np.empty(3, dtype=float)
        for index, basis_estimate in enumerate(estimates):
            other_target_component = target_component - (
                target_bloch[index] * sampled_bloch[index]
            )
            gradients[index] = 0.5 * (
                (1.0 - target_bloch[index] ** 2)
                * basis_estimate.shots
                * sampled_bloch[index]
                / (basis_estimate.shots - 1.0)
                - target_bloch[index] * other_target_component
            )
    else:
        gradients = 0.5 * (sampled_bloch - target_component * target_bloch)
    return float(np.sqrt(np.sum((gradients**2) * variances)))


def estimate_general_infidelity_standard_error(
    estimate: GeneralPhysicalFidelityEstimate,
    alpha: complex,
    beta: complex,
) -> float:
    """Propagate component standard errors through the fidelity inversion."""
    bell_standard_error = estimate_bell_d_standard_error(estimate.bell)
    coherence_standard_error = estimate_general_coherence_standard_error(
        estimate.coherence,
        alpha,
        beta,
        bias_correct_coherence=estimate.used_bias_correction,
    )
    s_standard_error = np.sqrt(bell_standard_error**2 + coherence_standard_error**2)
    discriminant = 1.0 - 4.0 * estimate.s_hat_physical
    if discriminant <= 0.0:
        return float("inf")
    return float(s_standard_error / np.sqrt(discriminant))


def estimate_general_physical_fidelity(
    rho: np.ndarray,
    alpha: complex,
    beta: complex,
    *,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = DEFAULT_RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_GENERAL_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> GeneralPhysicalFidelityEstimate:
    """Run the complete physical estimator for an arbitrary pure target."""
    matrix = validate_density_matrix(rho)
    fidelity = exact_target_fidelity(matrix, alpha, beta)
    if fidelity < 0.5:
        raise ValueError("the high-fidelity inversion requires target fidelity >= 1/2.")

    component_seeds = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint32)
    bell = estimate_singlet_probability(matrix, bell_shots, int(component_seeds[0]))
    coherence = estimate_general_coherence_squared(
        matrix,
        alpha,
        beta,
        shots_per_basis=pauli_shots_per_basis,
        seed=int(component_seeds[1]),
        readout_error_rate=pauli_readout_error_rate,
    )
    return combine_general_fidelity_estimates(
        bell,
        coherence,
        bias_correct_coherence=bias_correct_coherence,
    )


def estimate_general_flammia_liu_fixed_budget(
    rho: np.ndarray,
    alpha: complex,
    beta: complex,
    *,
    physical_copy_budget: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> FlammiaLiuEstimate:
    """Estimate fidelity with fixed-budget DFE for an arbitrary pure target."""
    matrix = validate_density_matrix(rho)
    if not isinstance(physical_copy_budget, (int, np.integer)):
        raise TypeError("physical_copy_budget must be an integer.")
    copy_budget = int(physical_copy_budget)
    if copy_budget < 2:
        raise ValueError("physical_copy_budget must be at least two.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")

    target_means = target_pauli_means(alpha, beta)
    weights = np.asarray([target_means[basis] ** 2 for basis in PAULI_BASES], dtype=float)
    if not np.isclose(np.sum(weights), 1.0, atol=1.0e-12):
        raise RuntimeError("the nonidentity target Pauli weights must sum to one.")

    generated_seeds = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint32)
    selection_rng = np.random.default_rng(int(generated_seeds[0]))
    selected_counts = selection_rng.multinomial(copy_budget, weights)
    physical_copies_by_basis = {
        basis: int(count)
        for basis, count in zip(PAULI_BASES, selected_counts, strict=True)
    }

    contribution_sum = 0.0
    contribution_squared_sum = 0.0
    for basis, basis_seed in zip(PAULI_BASES, generated_seeds[1:], strict=True):
        shots = physical_copies_by_basis[basis]
        if shots == 0:
            continue
        target_mean = target_means[basis]
        if np.isclose(target_mean, 0.0, atol=1.0e-15):
            raise RuntimeError("a zero-probability Pauli observable was selected.")
        outcomes = sample_pauli_outcomes(
            matrix,
            basis,
            shots,
            int(basis_seed),
            readout_error_rate=readout_error_rate,
        )
        contributions = outcomes / (2.0 * target_mean)
        contribution_sum += float(np.sum(contributions, dtype=np.float64))
        contribution_squared_sum += float(np.sum(contributions**2, dtype=np.float64))

    contribution_mean = contribution_sum / copy_budget
    centered_sum_squares = contribution_squared_sum - contribution_sum**2 / copy_budget
    sample_variance = max(0.0, centered_sum_squares / (copy_budget - 1))
    standard_error = float(np.sqrt(sample_variance / copy_budget))
    fidelity_hat_raw = 0.5 + contribution_mean
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))
    draw_counts = {"I": 0, **physical_copies_by_basis}
    measurements_per_draw = {
        "I": 0,
        **{
            basis: int(not np.isclose(target_means[basis], 0.0, atol=1.0e-15))
            for basis in PAULI_BASES
        },
    }
    return FlammiaLiuEstimate(
        additive_error=None,
        failure_probability=None,
        observable_draws=copy_budget,
        draw_counts=draw_counts,
        measurements_per_draw=measurements_per_draw,
        physical_copies_by_basis=physical_copies_by_basis,
        formal_copies_used=copy_budget,
        fidelity_hat_raw=fidelity_hat_raw,
        fidelity_hat_physical=fidelity_hat_physical,
        infidelity_hat=1.0 - fidelity_hat_physical,
        infidelity_standard_error=standard_error,
        copy_budget=copy_budget,
    )


def run_general_state_simulation(
    *,
    alpha: complex = TARGET_ALPHA,
    beta: complex = TARGET_BETA,
    resource_infidelity: float = RESOURCE_INFIDELITY,
    coherence_fraction: float = RESOURCE_COHERENCE_FRACTION,
    coherence_phase: float = RESOURCE_COHERENCE_PHASE,
    bell_shots: int = BELL_SHOTS,
    pauli_shots_per_basis: int = PAULI_SHOTS_PER_BASIS,
    seed: int = DEFAULT_RANDOM_SEED,
    bias_correct_coherence: bool = BIAS_CORRECT_GENERAL_COHERENCE,
    pauli_readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> GeneralStateSimulationResult:
    """Run the proposed protocol and equal-budget DFE for one arbitrary target."""
    validate_target_amplitudes(alpha, beta)
    if not 0.0 <= resource_infidelity <= 0.5:
        raise ValueError("resource_infidelity must satisfy 0 <= value <= 1/2.")
    if not 0.0 <= coherence_fraction <= 1.0:
        raise ValueError("coherence_fraction must satisfy 0 <= value <= 1.")

    fidelity = 1.0 - resource_infidelity
    coherence = (
        coherence_fraction
        * np.sqrt(fidelity * resource_infidelity)
        * np.exp(1j * coherence_phase)
    )
    noisy_state = general_noisy_density_matrix(
        alpha,
        beta,
        fidelity=fidelity,
        coherence=coherence,
    )
    generated_seeds = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint32)
    protocol = estimate_general_physical_fidelity(
        noisy_state,
        alpha,
        beta,
        bell_shots=bell_shots,
        pauli_shots_per_basis=pauli_shots_per_basis,
        seed=int(generated_seeds[0]),
        bias_correct_coherence=bias_correct_coherence,
        pauli_readout_error_rate=pauli_readout_error_rate,
    )
    copy_budget = (2 * bell_shots) + (3 * pauli_shots_per_basis)
    dfe = estimate_general_flammia_liu_fixed_budget(
        noisy_state,
        alpha,
        beta,
        physical_copy_budget=copy_budget,
        seed=int(generated_seeds[1]),
        readout_error_rate=pauli_readout_error_rate,
    )
    return GeneralStateSimulationResult(
        target=validate_target_amplitudes(alpha, beta),
        noisy_state=noisy_state,
        exact_infidelity=1.0 - exact_target_fidelity(noisy_state, alpha, beta),
        exact_bell=exact_singlet_probability(noisy_state),
        exact_coherence_squared=exact_general_coherence_squared(noisy_state, alpha, beta),
        protocol=protocol,
        protocol_infidelity_standard_error=estimate_general_infidelity_standard_error(
            protocol,
            alpha,
            beta,
        ),
        bell_standard_error=estimate_bell_d_standard_error(protocol.bell),
        coherence_standard_error=estimate_general_coherence_standard_error(
            protocol.coherence,
            alpha,
            beta,
            bias_correct_coherence=protocol.used_bias_correction,
        ),
        dfe=dfe,
    )


def _save_single_estimate_plot(
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
    exact_value: float,
    estimated_values: list[float],
    standard_errors: list[float],
    labels: list[str],
) -> Path:
    """Save one exact value and one or more estimates with standard errors."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = np.arange(len(estimated_values), dtype=float)
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.errorbar(
        positions,
        estimated_values,
        yerr=standard_errors,
        fmt="o",
        color="tab:blue",
        capsize=5,
        markersize=7,
        label=r"Estimate ($\pm1$ s.e.)",
    )
    axis.axhline(exact_value, color="tab:green", linestyle="--", label="Exact value")
    axis.set_xticks(positions, labels)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def _timestamped_output_dir(output_root: str | Path = OUTPUT_ROOT) -> Path:
    """Create and return one timestamped output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / f"physical_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_main(output_dir: Path, seed: int) -> GeneralStateSimulationResult:
    """Run one configured seed and save its three result plots."""
    result = run_general_state_simulation(
        alpha=TARGET_ALPHA,
        beta=TARGET_BETA,
        resource_infidelity=RESOURCE_INFIDELITY,
        coherence_fraction=RESOURCE_COHERENCE_FRACTION,
        coherence_phase=RESOURCE_COHERENCE_PHASE,
        bell_shots=BELL_SHOTS,
        pauli_shots_per_basis=PAULI_SHOTS_PER_BASIS,
        seed=seed,
        bias_correct_coherence=BIAS_CORRECT_GENERAL_COHERENCE,
        pauli_readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )
    protocol_copies = result.protocol.copies_used
    target_means = target_pauli_means(TARGET_ALPHA, TARGET_BETA)
    coherence_estimate = (
        result.protocol.coherence.coherence_squared_unbiased
        if result.protocol.used_bias_correction
        else result.protocol.coherence.coherence_squared_plugin
    )

    print(f"=== random seed={seed}: starting ===")
    print(f"target alpha={TARGET_ALPHA}")
    print(f"target beta={TARGET_BETA}")
    print(f"target norm squared={float(np.vdot(result.target, result.target).real):.12f}")
    print(
        "target Pauli means="
        f"X={target_means['X']:.8f}, Y={target_means['Y']:.8f}, Z={target_means['Z']:.8f}"
    )
    print("noisy state in computational basis=")
    print(result.noisy_state)
    print(f"copies per method={protocol_copies}")
    print(
        f"Bell d={result.protocol.bell.d_hat:.8e} "
        f"(exact={result.exact_bell:.8e}, s.e.={result.bell_standard_error:.3e})"
    )
    print(
        f"coherence |c|^2={coherence_estimate:.8e} "
        f"(exact={result.exact_coherence_squared:.8e}, "
        f"s.e.={result.coherence_standard_error:.3e})"
    )
    print(
        f"infidelity={result.protocol.infidelity_hat:.8e} "
        f"(exact={result.exact_infidelity:.8e}, "
        f"s.e.={result.protocol_infidelity_standard_error:.3e})"
    )
    print(
        f"Flammia-Liu infidelity={result.dfe.infidelity_hat:.8e} "
        f"(s.e.={result.dfe.infidelity_standard_error:.3e})"
    )

    bell_path = _save_single_estimate_plot(
        output_dir / OUTPUT_BELL_FILENAME,
        title="General physical state: Bell part",
        ylabel=r"$d$",
        exact_value=result.exact_bell,
        estimated_values=[result.protocol.bell.d_hat],
        standard_errors=[result.bell_standard_error],
        labels=["Proposed protocol"],
    )
    coherence_path = _save_single_estimate_plot(
        output_dir / OUTPUT_COHERENCE_FILENAME,
        title="General physical state: coherence part",
        ylabel=r"$|c|^2$",
        exact_value=result.exact_coherence_squared,
        estimated_values=[coherence_estimate],
        standard_errors=[result.coherence_standard_error],
        labels=["Proposed protocol"],
    )
    fidelity_path = _save_single_estimate_plot(
        output_dir / OUTPUT_FIDELITY_FILENAME,
        title="General physical-state infidelity estimation",
        ylabel="Infidelity",
        exact_value=result.exact_infidelity,
        estimated_values=[result.protocol.infidelity_hat, result.dfe.infidelity_hat],
        standard_errors=[
            result.protocol_infidelity_standard_error,
            result.dfe.infidelity_standard_error,
        ],
        labels=["Proposed protocol", "Flammia-Liu DFE"],
    )
    print(f"saved Bell plot={bell_path}")
    print(f"saved coherence plot={coherence_path}")
    print(f"saved fidelity plot={fidelity_path}")
    print(f"=== random seed={seed}: done ===")
    return result


def _validate_random_seeds(seeds: list[int]) -> tuple[int, ...]:
    """Validate the configured seeds and return them as plain integers."""
    if not seeds:
        raise ValueError("RANDOM_SEEDS must contain at least one seed.")
    if any(not isinstance(seed, (int, np.integer)) for seed in seeds):
        raise TypeError("Every entry in RANDOM_SEEDS must be an integer.")
    normalized = tuple(int(seed) for seed in seeds)
    if len(set(normalized)) != len(normalized):
        raise ValueError("RANDOM_SEEDS must not contain duplicate seeds.")
    if any(seed < 0 for seed in normalized):
        raise ValueError("Every entry in RANDOM_SEEDS must be nonnegative.")
    return normalized


def _print_seed_summary(results: list[GeneralStateSimulationResult]) -> None:
    """Print empirical means and standard deviations across independent seeds."""
    if len(results) < 2:
        return

    protocol_infidelities = np.asarray(
        [result.protocol.infidelity_hat for result in results],
        dtype=float,
    )
    dfe_infidelities = np.asarray(
        [result.dfe.infidelity_hat for result in results],
        dtype=float,
    )
    bell_values = np.asarray([result.protocol.bell.d_hat for result in results], dtype=float)
    coherence_values = np.asarray(
        [
            result.protocol.coherence.coherence_squared_unbiased
            if result.protocol.used_bias_correction
            else result.protocol.coherence.coherence_squared_plugin
            for result in results
        ],
        dtype=float,
    )

    print(f"=== summary over {len(results)} random seeds ===")
    for label, values in (
        ("Bell d", bell_values),
        ("coherence |c|^2", coherence_values),
        ("infidelity", protocol_infidelities),
        ("Flammia-Liu infidelity", dfe_infidelities),
    ):
        print(
            f"{label}: mean={np.mean(values):.8e}, "
            f"empirical s.d.={np.std(values, ddof=1):.3e}"
        )


def main(output_dir: str | Path | None = None) -> Path:
    """Run every configured seed and save separate plots with one shared log."""
    seeds = _validate_random_seeds(RANDOM_SEEDS)
    resolved_output_dir = _timestamped_output_dir() if output_dir is None else Path(output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    log_path = resolved_output_dir / "physical_ver3_run_log.txt"
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving physical outputs under {resolved_output_dir}")
        print(f"Saving physical log to {saved_log_path}")
        print(f"random seeds={list(seeds)}")
        results = [
            _run_main(resolved_output_dir / f"seed-{seed}", seed)
            for seed in seeds
        ]
        _print_seed_summary(results)
    return resolved_output_dir


if __name__ == "__main__":
    main()
