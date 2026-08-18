from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.physical.physical import run_physical_protocol_sweep
from src.simulations.physical.physical_coherence import sample_pauli_outcomes
from src.simulations.physical.physical_plot import (
    FidelitySweepResult,
    save_component_sweep_plot,
    save_fidelity_sweep_plot,
)
from src.simulations.physical.physical_state import (
    physical_resource_density_matrix,
    target_fidelity,
    validate_density_matrix,
)


# ==========================================
# Physical simulation configuration
# ==========================================
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
RESOURCE_INFIDELITY = 0.001
RESOURCE_COHERENCE_FRACTION = 0.20
RESOURCE_COHERENCE_PHASE = 0.35 * np.pi
BELL_SHOTS = 400_000
PAULI_SHOTS_PER_BASIS = 100_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEED = 24680
BIAS_CORRECT_COHERENCE = True

OUTPUT_ROOT = Path("src/simulations/outputs")
OUTPUT_BELL_FILENAME = "physical_bell_d.pdf"
OUTPUT_COHERENCE_FILENAME = "physical_coherence_c2.pdf"
OUTPUT_FILENAME = "physical_fidelity_flammia_liu.pdf"

PAULI_LABELS = ("I", "X", "Y", "Z")
MEASURED_PAULI_LABELS = ("X", "Y", "Z")


@dataclass(frozen=True)
class FlammiaLiuEstimate:
    """One direct-fidelity estimate constructed from relevance-sampled Pauli data."""

    additive_error: float | None
    failure_probability: float | None
    observable_draws: int
    draw_counts: Mapping[str, int]
    measurements_per_draw: Mapping[str, int]
    physical_copies_by_basis: Mapping[str, int]
    formal_copies_used: int
    fidelity_hat_raw: float
    fidelity_hat_physical: float
    infidelity_hat: float
    infidelity_standard_error: float
    copy_budget: int | None = None

    @property
    def copies_used(self) -> int:
        """Return the number of resource states consumed by nonidentity measurements."""
        return sum(self.physical_copies_by_basis.values())

    @property
    def physical_projection_applied(self) -> bool:
        """Return whether the reported fidelity was clipped to the unit interval."""
        return not np.isclose(self.fidelity_hat_raw, self.fidelity_hat_physical)


@dataclass(frozen=True)
class FlammiaLiuSweepResult:
    """Direct-fidelity sweep together with the sampling record at every angle."""

    fidelity: FidelitySweepResult
    estimates: tuple[FlammiaLiuEstimate, ...]


def target_pauli_means(theta: float) -> dict[str, float]:
    """Return the ideal target state's I, X, Y, and Z expectation values."""
    return {
        "I": 1.0,
        "X": float(np.cos(2.0 * theta)),
        "Y": float(-np.sin(2.0 * theta)),
        "Z": 0.0,
    }


def flammia_liu_relevance_distribution(theta: float) -> dict[str, float]:
    """Return Pr(k)=chi_target(k)^2 for all one-qubit Pauli observables."""
    means = target_pauli_means(theta)
    probabilities = {basis: 0.5 * mean**2 for basis, mean in means.items()}
    normalization = sum(probabilities.values())
    if not np.isclose(normalization, 1.0, atol=1.0e-12):
        raise RuntimeError("the target Pauli relevance probabilities must sum to one.")
    return {basis: probability / normalization for basis, probability in probabilities.items()}


def flammia_liu_observable_draws(
    additive_error: float,
    failure_probability: float,
) -> int:
    """Return the number of relevance-distribution draws prescribed by the protocol."""
    if not 0.0 < additive_error < 1.0:
        raise ValueError("additive_error must satisfy 0 < value < 1.")
    if not 0.0 < failure_probability < 1.0:
        raise ValueError("failure_probability must satisfy 0 < value < 1.")
    return int(np.ceil(1.0 / ((additive_error**2) * failure_probability)))


def flammia_liu_measurements_per_draw(
    theta: float,
    *,
    additive_error: float,
    failure_probability: float,
    observable_draws: int | None = None,
) -> dict[str, int]:
    """Return the finite-precision measurement count for each sampled Pauli observable."""
    draws = (
        flammia_liu_observable_draws(additive_error, failure_probability)
        if observable_draws is None
        else observable_draws
    )
    if draws <= 0:
        raise ValueError("observable_draws must be positive.")

    scale = 2.0 * np.log(2.0 / failure_probability) / (draws * (additive_error**2))
    measurements: dict[str, int] = {}
    for basis, target_mean in target_pauli_means(theta).items():
        if np.isclose(target_mean, 0.0, atol=1.0e-15):
            measurements[basis] = 0
        else:
            measurements[basis] = int(np.ceil(scale / (target_mean**2)))
    return measurements


def estimate_flammia_liu_fidelity(
    rho: np.ndarray,
    theta: float,
    *,
    additive_error: float,
    failure_probability: float,
    seed: int,
    readout_error_rate: float = 0.0,
) -> FlammiaLiuEstimate:
    """Run the Flammia-Liu direct-fidelity estimator with Qulacs Pauli samples."""
    matrix = validate_density_matrix(rho)
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")

    observable_draws = flammia_liu_observable_draws(additive_error, failure_probability)
    relevance = flammia_liu_relevance_distribution(theta)
    measurements_per_draw = flammia_liu_measurements_per_draw(
        theta,
        additive_error=additive_error,
        failure_probability=failure_probability,
        observable_draws=observable_draws,
    )

    generated_seeds = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint32)
    selection_rng = np.random.default_rng(int(generated_seeds[0]))
    selected_counts = selection_rng.multinomial(
        observable_draws,
        [relevance[basis] for basis in PAULI_LABELS],
    )
    draw_counts = {
        basis: int(count) for basis, count in zip(PAULI_LABELS, selected_counts, strict=True)
    }

    estimator_sum = float(draw_counts["I"])
    estimator_squared_sum = float(draw_counts["I"])
    physical_copies_by_basis = dict.fromkeys(MEASURED_PAULI_LABELS, 0)
    target_means = target_pauli_means(theta)

    for basis, basis_seed in zip(MEASURED_PAULI_LABELS, generated_seeds[1:], strict=True):
        selected = draw_counts[basis]
        shots_per_draw = measurements_per_draw[basis]
        if selected == 0:
            continue
        if shots_per_draw == 0:
            raise RuntimeError("a zero-relevance Pauli observable was selected.")

        total_shots = selected * shots_per_draw
        outcomes = sample_pauli_outcomes(
            matrix,
            basis,
            total_shots,
            int(basis_seed),
            readout_error_rate=readout_error_rate,
        )
        block_means = outcomes.reshape(selected, shots_per_draw).mean(axis=1)
        weighted_estimates = block_means / target_means[basis]
        estimator_sum += float(np.sum(weighted_estimates, dtype=np.float64))
        estimator_squared_sum += float(np.sum(weighted_estimates**2, dtype=np.float64))
        physical_copies_by_basis[basis] = total_shots

    fidelity_hat_raw = estimator_sum / observable_draws
    centered_sum_squares = estimator_squared_sum - ((estimator_sum**2) / observable_draws)
    sample_variance = max(0.0, centered_sum_squares / (observable_draws - 1))
    standard_error = float(np.sqrt(sample_variance / observable_draws))
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))
    formal_copies_used = sum(
        draw_counts[basis] * measurements_per_draw[basis] for basis in PAULI_LABELS
    )

    return FlammiaLiuEstimate(
        additive_error=additive_error,
        failure_probability=failure_probability,
        observable_draws=observable_draws,
        draw_counts=draw_counts,
        measurements_per_draw=measurements_per_draw,
        physical_copies_by_basis=physical_copies_by_basis,
        formal_copies_used=formal_copies_used,
        fidelity_hat_raw=fidelity_hat_raw,
        fidelity_hat_physical=fidelity_hat_physical,
        infidelity_hat=1.0 - fidelity_hat_physical,
        infidelity_standard_error=standard_error,
    )


def estimate_flammia_liu_fidelity_fixed_budget(
    rho: np.ndarray,
    theta: float,
    *,
    physical_copy_budget: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> FlammiaLiuEstimate:
    """Run the Flammia-Liu estimator using exactly the specified physical copies."""
    matrix = validate_density_matrix(rho)
    if not isinstance(physical_copy_budget, (int, np.integer)):
        raise TypeError("physical_copy_budget must be an integer.")
    copy_budget = int(physical_copy_budget)
    if copy_budget < 2:
        raise ValueError("physical_copy_budget must be at least two.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")

    target_means = target_pauli_means(theta)
    nonidentity_weights = np.asarray(
        [target_means[basis] ** 2 for basis in MEASURED_PAULI_LABELS],
        dtype=float,
    )
    weight_sum = float(np.sum(nonidentity_weights))
    if not np.isclose(weight_sum, 1.0, atol=1.0e-12):
        raise RuntimeError("the nonidentity target Pauli weights must sum to one.")
    selection_probabilities = nonidentity_weights / weight_sum

    generated_seeds = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint32)
    selection_rng = np.random.default_rng(int(generated_seeds[0]))
    selected_counts = selection_rng.multinomial(copy_budget, selection_probabilities)
    physical_copies_by_basis = {
        basis: int(count)
        for basis, count in zip(MEASURED_PAULI_LABELS, selected_counts, strict=True)
    }
    draw_counts = {"I": 0, **physical_copies_by_basis}
    measurements_per_draw = {
        basis: int(not np.isclose(target_means[basis], 0.0, atol=1.0e-15)) for basis in PAULI_LABELS
    }
    measurements_per_draw["I"] = 0

    contribution_sum = 0.0
    contribution_squared_sum = 0.0
    for basis, basis_seed in zip(MEASURED_PAULI_LABELS, generated_seeds[1:], strict=True):
        shots = physical_copies_by_basis[basis]
        if shots == 0:
            continue
        target_mean = target_means[basis]
        if np.isclose(target_mean, 0.0, atol=1.0e-15):
            raise RuntimeError("a zero-relevance Pauli observable was selected.")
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
    centered_sum_squares = contribution_squared_sum - ((contribution_sum**2) / copy_budget)
    sample_variance = max(0.0, centered_sum_squares / (copy_budget - 1))
    standard_error = float(np.sqrt(sample_variance / copy_budget))
    fidelity_hat_raw = 0.5 + contribution_mean
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))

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


def run_flammia_liu_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    resource_infidelity: float = RESOURCE_INFIDELITY,
    coherence_fraction: float = RESOURCE_COHERENCE_FRACTION,
    coherence_phase: float = RESOURCE_COHERENCE_PHASE,
    physical_copy_budget: int | None = None,
    seed: int = RANDOM_SEED,
    readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> FlammiaLiuSweepResult:
    """Run fixed-budget Flammia-Liu estimation over selected target angles."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")
    if not 0.0 <= resource_infidelity <= 0.5:
        raise ValueError("resource_infidelity must satisfy 0 <= value <= 1/2.")
    copy_budget = (
        (2 * BELL_SHOTS) + (3 * PAULI_SHOTS_PER_BASIS)
        if physical_copy_budget is None
        else physical_copy_budget
    )

    fidelity = 1.0 - resource_infidelity
    coherence = (
        coherence_fraction * np.sqrt(fidelity * resource_infidelity) * np.exp(1j * coherence_phase)
    )
    sweep_seeds = np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint32)
    true_infidelities = np.empty(theta_values.size)
    estimated_infidelities = np.empty(theta_values.size)
    standard_errors = np.empty(theta_values.size)
    estimates: list[FlammiaLiuEstimate] = []

    for index, theta_over_pi in enumerate(theta_values):
        theta = float(theta_over_pi * np.pi)
        rho = physical_resource_density_matrix(theta, fidelity, coherence)
        estimate = estimate_flammia_liu_fidelity_fixed_budget(
            rho,
            theta,
            physical_copy_budget=copy_budget,
            seed=int(sweep_seeds[index]),
            readout_error_rate=readout_error_rate,
        )
        estimates.append(estimate)
        true_infidelities[index] = 1.0 - target_fidelity(rho, theta)
        estimated_infidelities[index] = estimate.infidelity_hat
        standard_errors[index] = estimate.infidelity_standard_error

    return FlammiaLiuSweepResult(
        fidelity=FidelitySweepResult(
            theta_over_pi=theta_values,
            true_infidelities=true_infidelities,
            estimated_infidelities=estimated_infidelities,
            infidelity_standard_errors=standard_errors,
        ),
        estimates=tuple(estimates),
    )


def _timestamped_physical_output_dir(output_root: str | Path = OUTPUT_ROOT) -> Path:
    """Create and return the output directory for one physical simulation run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / f"physical_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_physical_fidelity_sweep_main(output_path: str | Path) -> None:
    """Run the proposed protocol and DFE and save both components and fidelity."""
    proposed_copies = (2 * BELL_SHOTS) + (3 * PAULI_SHOTS_PER_BASIS)
    protocol = run_physical_protocol_sweep(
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
    proposed = protocol.fidelity
    dfe = run_flammia_liu_sweep(
        THETA_OVER_PI_VALUES,
        resource_infidelity=RESOURCE_INFIDELITY,
        coherence_fraction=RESOURCE_COHERENCE_FRACTION,
        coherence_phase=RESOURCE_COHERENCE_PHASE,
        physical_copy_budget=proposed_copies,
        seed=RANDOM_SEED + 1,
        readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )

    print(f"proposed protocol copies per theta={proposed_copies}")
    print(f"Flammia-Liu copies per theta={proposed_copies}")
    for index, estimate in enumerate(dfe.estimates):
        theta_over_pi = dfe.fidelity.theta_over_pi[index]
        print(
            f"theta/pi={theta_over_pi:.4f}: "
            f"true infidelity={proposed.true_infidelities[index]:.6f}, "
            f"proposed infidelity={proposed.estimated_infidelities[index]:.6f}, "
            f"bell d={protocol.bell.estimated_values[index]:.6e} "
            f"(exact={protocol.bell.exact_values[index]:.6e}, "
            f"s.e.={protocol.bell.standard_errors[index]:.3e}), "
            f"coherence |c|^2={protocol.coherence.estimated_values[index]:.6e} "
            f"(exact={protocol.coherence.exact_values[index]:.6e}, "
            f"s.e.={protocol.coherence.standard_errors[index]:.3e}), "
            f"Flammia-Liu infidelity={estimate.infidelity_hat:.6f} "
            f"(s.e.={estimate.infidelity_standard_error:.3e}), "
            f"physical copies={estimate.copies_used} "
            f"(X={estimate.physical_copies_by_basis['X']}, "
            f"Y={estimate.physical_copies_by_basis['Y']}, "
            f"Z={estimate.physical_copies_by_basis['Z']}), "
            f"observable draws={estimate.observable_draws}"
        )

    output_path = Path(output_path)
    bell_path = save_component_sweep_plot(
        protocol.bell,
        output_path.with_name(OUTPUT_BELL_FILENAME),
        title="Physical Bell part",
        ylabel=r"$d$",
        estimate_label=r"Estimated $d$",
        exact_label=r"Exact $d$",
    )
    coherence_path = save_component_sweep_plot(
        protocol.coherence,
        output_path.with_name(OUTPUT_COHERENCE_FILENAME),
        title="Physical coherent part",
        ylabel=r"$|c|^2$",
        estimate_label=r"Estimated $|c|^2$",
        exact_label=r"Exact $|c|^2$",
    )
    fidelity_path = save_fidelity_sweep_plot(
        proposed,
        output_path,
        title="Physical infidelity estimation",
        estimate_label=f"Proposed protocol (N={proposed_copies:,})",
        comparison_result=dfe.fidelity,
        comparison_label=f"Flammia-Liu DFE (N={proposed_copies:,})",
    )
    print(f"saved Bell plot={bell_path}")
    print(f"saved coherence plot={coherence_path}")
    print(f"saved fidelity plot={fidelity_path}")


def main(output_dir: str | Path | None = None) -> Path:
    """Run the physical DFE comparison and save its three plots and log."""
    output_dir = _timestamped_physical_output_dir() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILENAME
    log_path = output_dir / "physical_ver2_run_log.txt"
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving physical outputs under {output_dir}")
        print(f"Saving physical log to {saved_log_path}")
        _run_physical_fidelity_sweep_main(output_path)
    return output_dir


if __name__ == "__main__":
    main()
