from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.logical import logical
from src.simulations.logical.logical_flammia_liu import (
    FLAMMIA_LIU_BACKEND,
    LogicalFlammiaLiuEstimate,
    comparison_raw_copy_budget,
    estimate_logical_flammia_liu_fidelity,
    resolve_flammia_liu_raw_copy_budget,
)
from src.simulations.physical.physical import (
    estimate_bell_d_standard_error,
    estimate_coherence_squared_standard_error,
    estimate_infidelity_standard_error,
)


# ==========================================
# Logical Flammia-Liu comparison configuration
# ==========================================
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
RESOURCE_ERROR_RATE = logical.RESOURCE_ERROR_RATE
OPERATION_ERROR_RATES = list(logical.OPERATION_ERROR_RATES)
BELL_SHOTS = logical.BELL_SHOTS
PAULI_SHOTS_PER_BASIS = logical.PAULI_SHOTS_PER_BASIS
RANDOM_SEED = logical.RUST_RANDOM_SEED
BIAS_CORRECT_COHERENCE = True

# The Bell state has 20 qubits and benefits from Metal.  Coherence and DFE use
# one 10-qubit patch, for which CPU Rust avoids Metal dispatch overhead.
BELL_BACKEND = "metal"
COHERENCE_BACKEND = "rust"

OUTPUT_ROOT = Path("src/simulations/outputs")
LOG_FILENAME = "logical_flammia_liu_run_log.txt"


@dataclass(frozen=True)
class LogicalFlammiaLiuSweepResult:
    """Proposed-protocol and DFE estimates for one circuit-level error rate."""

    theta_over_pi: np.ndarray
    bell_d_hat: np.ndarray
    bell_d_standard_errors: np.ndarray
    bell_d_theory: np.ndarray
    coherence_c_squared_hat: np.ndarray
    coherence_c_squared_standard_errors: np.ndarray
    coherence_c_squared_theory: np.ndarray
    true_infidelities: np.ndarray
    estimated_infidelities: np.ndarray
    infidelity_standard_errors: np.ndarray
    flammia_liu_estimated_infidelities: np.ndarray
    flammia_liu_infidelity_standard_errors: np.ndarray
    flammia_liu_estimates: tuple[LogicalFlammiaLiuEstimate, ...]


def run_logical_flammia_liu_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    operation_error_rate: float = 0.0,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = BELL_BACKEND,
    coherence_backend: str = COHERENCE_BACKEND,
    flammia_liu_backend: str = FLAMMIA_LIU_BACKEND,
    seed: int | None = RANDOM_SEED,
) -> LogicalFlammiaLiuSweepResult:
    """Compare the proposed estimator with logical DFE at one operation-error rate."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")
    dfe_copies = resolve_flammia_liu_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
        flammia_liu_total_raw_copies,
    )

    bell_d_hat = np.empty(theta_values.size)
    bell_d_standard_errors = np.empty(theta_values.size)
    bell_d_theory = np.empty(theta_values.size)
    coherence_c_squared_hat = np.empty(theta_values.size)
    coherence_c_squared_standard_errors = np.empty(theta_values.size)
    coherence_c_squared_theory = np.empty(theta_values.size)
    true_infidelities = np.empty(theta_values.size)
    estimated_infidelities = np.empty(theta_values.size)
    infidelity_standard_errors = np.empty(theta_values.size)
    dfe_infidelities = np.empty(theta_values.size)
    dfe_standard_errors = np.empty(theta_values.size)
    dfe_estimates: list[LogicalFlammiaLiuEstimate] = []

    sweep_seeds = (
        None
        if seed is None
        else np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint64)
    )
    for index, theta_over_pi in enumerate(theta_values):
        point_start = time.perf_counter()
        theta = float(theta_over_pi * np.pi)
        point_seed = None if sweep_seeds is None else int(sweep_seeds[index])
        proposed = logical.estimate_logical_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            operation_error_rate=operation_error_rate,
            bell_backend=bell_backend,
            bell_seed=point_seed,
            coherence_backend=coherence_backend,
            coherence_seed=point_seed,
            bias_correct_coherence=BIAS_CORRECT_COHERENCE,
        )
        dfe_seed = (
            None
            if point_seed is None
            else int(np.random.SeedSequence([point_seed, 1]).generate_state(1, dtype=np.uint64)[0])
        )
        dfe = estimate_logical_flammia_liu_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            total_raw_copies=dfe_copies,
            operation_error_rate=operation_error_rate,
            backend=flammia_liu_backend,
            seed=dfe_seed,
        )
        dfe_estimates.append(dfe)

        bell_d_hat[index] = proposed.bell.d_hat
        bell_d_standard_errors[index] = estimate_bell_d_standard_error(proposed.bell.bell)
        bell_d_theory[index] = logical._theory_true_bell_d(
            theta,
            resource_error_rate,
            d=logical.DISTANCE,
        )
        coherence_c_squared_hat[index] = proposed.coherence.coherence.coherence_squared_unbiased
        coherence_c_squared_standard_errors[index] = estimate_coherence_squared_standard_error(
            proposed.coherence.coherence,
            theta,
            bias_correct_coherence=proposed.fidelity.used_bias_correction,
        )
        coherence_c_squared_theory[index] = logical._theory_true_coherence_squared(
            theta,
            resource_error_rate,
            d=logical.DISTANCE,
        )
        true_infidelities[index] = 1.0 - logical._theory_true_fidelity(
            theta,
            resource_error_rate,
            d=logical.DISTANCE,
        )
        estimated_infidelities[index] = proposed.fidelity.infidelity_hat
        infidelity_standard_errors[index] = estimate_infidelity_standard_error(
            proposed.fidelity,
            theta,
        )
        dfe_infidelities[index] = dfe.infidelity_hat
        dfe_standard_errors[index] = dfe.infidelity_standard_error

        elapsed = time.perf_counter() - point_start
        print(
            f"[bell_backend={bell_backend}, coherence_backend={coherence_backend}, "
            f"dfe_backend={flammia_liu_backend}] operation noise p={operation_error_rate}, "
            f"theta/pi={theta_over_pi:.4f}: "
            f"proposed infidelity={estimated_infidelities[index]:.6f} "
            f"(true={true_infidelities[index]:.6f}, "
            f"s.e.={infidelity_standard_errors[index]:.2e}), "
            f"Flammia-Liu infidelity={dfe_infidelities[index]:.6f} "
            f"(s.e.={dfe_standard_errors[index]:.2e}), "
            f"raw copies={dfe.raw_copies_used}, accepted={dfe.accepted_copies_used}, "
            f"raw allocation=(X={dfe.raw_attempts_by_basis['X']}, "
            f"Y={dfe.raw_attempts_by_basis['Y']}, Z={dfe.raw_attempts_by_basis['Z']}), "
            f"elapsed={elapsed:.2f}s"
        )

    return LogicalFlammiaLiuSweepResult(
        theta_over_pi=theta_values,
        bell_d_hat=bell_d_hat,
        bell_d_standard_errors=bell_d_standard_errors,
        bell_d_theory=bell_d_theory,
        coherence_c_squared_hat=coherence_c_squared_hat,
        coherence_c_squared_standard_errors=coherence_c_squared_standard_errors,
        coherence_c_squared_theory=coherence_c_squared_theory,
        true_infidelities=true_infidelities,
        estimated_infidelities=estimated_infidelities,
        infidelity_standard_errors=infidelity_standard_errors,
        flammia_liu_estimated_infidelities=dfe_infidelities,
        flammia_liu_infidelity_standard_errors=dfe_standard_errors,
        flammia_liu_estimates=tuple(dfe_estimates),
    )


def run_logical_flammia_liu_operation_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rates: Sequence[float] = OPERATION_ERROR_RATES,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = BELL_BACKEND,
    coherence_backend: str = COHERENCE_BACKEND,
    flammia_liu_backend: str = FLAMMIA_LIU_BACKEND,
    seed: int | None = RANDOM_SEED,
) -> dict[float, LogicalFlammiaLiuSweepResult]:
    """Run the proposed-protocol and DFE comparison for each operation-error rate."""
    results: dict[float, LogicalFlammiaLiuSweepResult] = {}
    for operation_error_rate in operation_error_rates:
        start = time.perf_counter()
        print(
            f"=== operation noise p={operation_error_rate}: starting "
            f"{len(theta_over_pi_values)} theta/pi points ==="
        )
        results[operation_error_rate] = run_logical_flammia_liu_sweep(
            theta_over_pi_values,
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            flammia_liu_total_raw_copies=flammia_liu_total_raw_copies,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            flammia_liu_backend=flammia_liu_backend,
            seed=seed,
        )
        elapsed = time.perf_counter() - start
        print(f"=== operation noise p={operation_error_rate}: done, elapsed={elapsed:.2f}s ===")
    return results


def _timestamped_logical_output_dir(output_root: str | Path = OUTPUT_ROOT) -> Path:
    """Create the timestamped output directory for one logical DFE comparison."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / f"logical_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_logical_flammia_liu_sweep_demo(
    theta_over_pi_values: Sequence[float] | np.ndarray = THETA_OVER_PI_VALUES,
    *,
    output_dir: str | Path | None = None,
) -> dict[float, LogicalFlammiaLiuSweepResult]:
    """Run the logical DFE comparison and save Bell, coherence, and fidelity plots."""
    theta_axis = np.asarray(theta_over_pi_values, dtype=float)
    proposed_copies = comparison_raw_copy_budget(BELL_SHOTS, PAULI_SHOTS_PER_BASIS)
    results = run_logical_flammia_liu_operation_sweep(
        theta_axis,
        operation_error_rates=OPERATION_ERROR_RATES,
        resource_error_rate=RESOURCE_ERROR_RATE,
        bell_raw_attempts=BELL_SHOTS,
        pauli_raw_attempts_per_basis=PAULI_SHOTS_PER_BASIS,
        flammia_liu_total_raw_copies=proposed_copies,
        bell_backend=BELL_BACKEND,
        coherence_backend=COHERENCE_BACKEND,
        flammia_liu_backend=FLAMMIA_LIU_BACKEND,
        seed=RANDOM_SEED,
    )
    theory_source = results.get(0.0)

    destination = _timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Saving logical Flammia-Liu outputs under {destination}")
    base_suffix = (
        f"d{logical.DISTANCE}_pos-{logical.PERTURBED_POSITION}_bell-{BELL_SHOTS}_"
        f"pauli-{PAULI_SHOTS_PER_BASIS}_dfe-backend-{FLAMMIA_LIU_BACKEND}"
    )

    for operation_error_rate in sorted(results):
        result = results[operation_error_rate]
        suffix = f"{base_suffix}_operation-{operation_error_rate}"
        bell_path = logical._save_multi_rate_sweep_plot(
            theta_axis,
            {operation_error_rate: (result.bell_d_hat, result.bell_d_standard_errors)},
            None if theory_source is None else theory_source.bell_d_theory,
            destination / f"logical_bell_d_{suffix}.pdf",
            title=(
                f"Logical Bell result ($d={logical.DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={RESOURCE_ERROR_RATE}$)"
            ),
            ylabel=r"$\hat{d} = F(1-F) - |c|^2$",
        )
        coherence_path = logical._save_multi_rate_sweep_plot(
            theta_axis,
            {
                operation_error_rate: (
                    result.coherence_c_squared_hat,
                    result.coherence_c_squared_standard_errors,
                )
            },
            None if theory_source is None else theory_source.coherence_c_squared_theory,
            destination / f"logical_coherence_c2_{suffix}.pdf",
            title=(
                f"Logical coherence ($d={logical.DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={RESOURCE_ERROR_RATE}$)"
            ),
            ylabel=r"$|\hat{c}|^2$",
        )
        fidelity_path = logical._save_multi_rate_sweep_plot(
            theta_axis,
            {
                operation_error_rate: (
                    result.estimated_infidelities,
                    result.infidelity_standard_errors,
                )
            },
            None if theory_source is None else theory_source.true_infidelities,
            destination / f"logical_fidelity_flammia_liu_{suffix}.pdf",
            title=(
                f"Logical fidelity ($d={logical.DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={RESOURCE_ERROR_RATE}$)"
            ),
            ylabel="Infidelity",
            comparison_series_by_operation_rate={
                operation_error_rate: (
                    result.flammia_liu_estimated_infidelities,
                    result.flammia_liu_infidelity_standard_errors,
                )
            },
            primary_series_name="Proposed protocol",
            comparison_series_name="Flammia-Liu DFE",
            copies_per_primary_point=proposed_copies,
            copies_per_comparison_point=proposed_copies,
        )
        print(f"[operation noise p={operation_error_rate}] saved Bell plot={bell_path}")
        print(f"[operation noise p={operation_error_rate}] saved coherence plot={coherence_path}")
        print(f"[operation noise p={operation_error_rate}] saved fidelity plot={fidelity_path}")

    return results


def main(output_dir: str | Path | None = None) -> Path:
    """Run the logical DFE comparison and save its plots and log together."""
    destination = _timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / LOG_FILENAME
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving logical Flammia-Liu log to {saved_log_path}")
        print(
            f"Backends: Bell={BELL_BACKEND}, coherence={COHERENCE_BACKEND}, "
            f"Flammia-Liu={FLAMMIA_LIU_BACKEND}"
        )
        total_start = time.perf_counter()
        run_logical_flammia_liu_sweep_demo(output_dir=destination)
        elapsed = time.perf_counter() - total_start
        print(f"Total runtime: {elapsed:.2f}s ({elapsed / 60.0:.2f} min)")
    return destination


if __name__ == "__main__":
    main()
