from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.logical import logical, logical_repeated_bell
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


THETA_OVER_PI_VALUES = list(logical_repeated_bell.THETA_OVER_PI_VALUES)
RESOURCE_ERROR_RATE = logical_repeated_bell.REPEATED_RESOURCE_ERROR_RATE
OPERATION_ERROR_RATES = list(logical_repeated_bell.REPEATED_OPERATION_ERROR_RATES)
BELL_SHOTS = logical_repeated_bell.REPEATED_BELL_SHOTS
PAULI_SHOTS_PER_BASIS = logical_repeated_bell.REPEATED_PAULI_SHOTS_PER_BASIS
PARITY_ROUNDS = logical_repeated_bell.REPEATED_BELL_PARITY_ROUNDS
QEC_CYCLES_PER_PARITY = logical_repeated_bell.REPEATED_BELL_QEC_CYCLES_PER_PARITY
RANDOM_SEED = logical.RUST_RANDOM_SEED
BIAS_CORRECT_COHERENCE = True

BELL_BACKEND = "metal"
COHERENCE_BACKEND = "rust"
DFE_BACKEND = FLAMMIA_LIU_BACKEND
RUST_WORKER_THREADS = logical_repeated_bell.REPEATED_RUST_WORKER_THREADS
METAL_BATCH_SIZE = logical_repeated_bell.REPEATED_METAL_BATCH_SIZE

LOG_FILENAME = "logical_repeated_bell_flammia_liu_run_log.txt"


@dataclass(frozen=True)
class RepeatedLogicalFlammiaLiuSweepResult:
    """Repeated-Bell and DFE estimates for one circuit-level error rate."""

    theta_over_pi: np.ndarray
    bell_d_hat: np.ndarray
    bell_d_standard_errors: np.ndarray
    bell_projection_pass_rates: np.ndarray
    repeated_bell_acceptance_rates: np.ndarray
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


@dataclass(frozen=True)
class OperationNoiseBiasSummary:
    """Mean fidelity-estimator bias and uncertainty at each operation-error rate."""

    operation_error_rates: np.ndarray
    repeated_bell_biases: np.ndarray
    repeated_bell_standard_errors: np.ndarray
    flammia_liu_biases: np.ndarray
    flammia_liu_standard_errors: np.ndarray


def summarize_operation_noise_bias(
    results: dict[float, RepeatedLogicalFlammiaLiuSweepResult],
) -> OperationNoiseBiasSummary:
    """Average each estimator's infidelity bias over the simulated target angles."""
    if not results:
        raise ValueError("results must contain at least one operation-error rate.")

    operation_error_rates = np.asarray(sorted(results), dtype=float)
    repeated_biases = np.empty(operation_error_rates.size)
    repeated_standard_errors = np.empty(operation_error_rates.size)
    dfe_biases = np.empty(operation_error_rates.size)
    dfe_standard_errors = np.empty(operation_error_rates.size)

    for index, operation_error_rate in enumerate(operation_error_rates):
        result = results[float(operation_error_rate)]
        sample_count = result.true_infidelities.size
        if sample_count == 0:
            raise ValueError("every operation-error result must contain at least one angle.")
        expected_shape = result.true_infidelities.shape
        arrays = (
            result.estimated_infidelities,
            result.infidelity_standard_errors,
            result.flammia_liu_estimated_infidelities,
            result.flammia_liu_infidelity_standard_errors,
        )
        if any(array.shape != expected_shape for array in arrays):
            raise ValueError("bias arrays must have the same shape at each operation-error rate.")

        repeated_biases[index] = float(
            np.mean(result.estimated_infidelities - result.true_infidelities)
        )
        repeated_standard_errors[index] = float(
            np.sqrt(np.sum(result.infidelity_standard_errors**2)) / sample_count
        )
        dfe_biases[index] = float(
            np.mean(result.flammia_liu_estimated_infidelities - result.true_infidelities)
        )
        dfe_standard_errors[index] = float(
            np.sqrt(np.sum(result.flammia_liu_infidelity_standard_errors**2)) / sample_count
        )

    return OperationNoiseBiasSummary(
        operation_error_rates=operation_error_rates,
        repeated_bell_biases=repeated_biases,
        repeated_bell_standard_errors=repeated_standard_errors,
        flammia_liu_biases=dfe_biases,
        flammia_liu_standard_errors=dfe_standard_errors,
    )


def _weighted_origin_slope(
    operation_error_rates: np.ndarray,
    biases: np.ndarray,
    standard_errors: np.ndarray,
) -> tuple[float, float] | None:
    """Fit a line through the origin to nonzero operation-error data."""
    selected = (operation_error_rates > 0.0) & (standard_errors > 0.0)
    if not np.any(selected):
        return None
    x_values = operation_error_rates[selected]
    y_values = biases[selected]
    weights = 1.0 / standard_errors[selected] ** 2
    denominator = float(np.sum(weights * x_values**2))
    if denominator <= 0.0:
        return None
    slope = float(np.sum(weights * x_values * y_values) / denominator)
    return slope, float(np.sqrt(1.0 / denominator))


def save_operation_noise_bias_scaling_plot(
    summary: OperationNoiseBiasSummary,
    path: str | Path,
    *,
    resource_error_rate: float,
) -> Path:
    """Plot mean infidelity bias against circuit-level operation noise."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.5, 4.8))

    repeated_fit = _weighted_origin_slope(
        summary.operation_error_rates,
        summary.repeated_bell_biases,
        summary.repeated_bell_standard_errors,
    )
    dfe_fit = _weighted_origin_slope(
        summary.operation_error_rates,
        summary.flammia_liu_biases,
        summary.flammia_liu_standard_errors,
    )
    repeated_label = "Repeated Bell protocol"
    dfe_label = "Flammia-Liu DFE"
    if repeated_fit is not None:
        repeated_label += rf" (slope $={repeated_fit[0]:.2f}\pm{repeated_fit[1]:.2f}$)"
    if dfe_fit is not None:
        dfe_label += rf" (slope $={dfe_fit[0]:.2f}\pm{dfe_fit[1]:.2f}$)"

    axis.errorbar(
        summary.operation_error_rates,
        summary.repeated_bell_biases,
        yerr=summary.repeated_bell_standard_errors,
        fmt="o-",
        color="tab:blue",
        capsize=4,
        label=repeated_label,
    )
    axis.errorbar(
        summary.operation_error_rates,
        summary.flammia_liu_biases,
        yerr=summary.flammia_liu_standard_errors,
        fmt="s--",
        color="tab:orange",
        capsize=4,
        label=dfe_label,
    )
    fit_axis = np.linspace(0.0, float(np.max(summary.operation_error_rates)), 200)
    if repeated_fit is not None:
        axis.plot(fit_axis, repeated_fit[0] * fit_axis, ":", color="tab:blue")
    if dfe_fit is not None:
        axis.plot(fit_axis, dfe_fit[0] * fit_axis, ":", color="tab:orange")

    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
    axis.set_xlabel(r"Operation error rate $p_{\mathrm{op}}$")
    axis.set_ylabel(r"Mean infidelity bias $\langle\hat r-r_{\mathrm{true}}\rangle_\theta$")
    axis.set_title(
        f"Operation-noise scaling ($d={logical.DISTANCE}$, "
        rf"resource prep. error $p_{{\mathrm{{prep.}}}}={resource_error_rate}$)"
    )
    axis.set_xticks(summary.operation_error_rates)
    axis.grid(alpha=0.3)
    logical._place_legend_inside_upper_right(axis)
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)
    return destination


def run_repeated_logical_flammia_liu_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rate: float,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    parity_rounds: int = PARITY_ROUNDS,
    qec_cycles_per_parity: int = QEC_CYCLES_PER_PARITY,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = BELL_BACKEND,
    coherence_backend: str = COHERENCE_BACKEND,
    flammia_liu_backend: str = DFE_BACKEND,
    bell_threads: int = RUST_WORKER_THREADS,
    metal_batch_size: int = METAL_BATCH_SIZE,
    seed: int | None = RANDOM_SEED,
) -> RepeatedLogicalFlammiaLiuSweepResult:
    """Compare repeated logical Bell estimation with DFE at one operation-error rate."""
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
    bell_projection_pass_rates = np.empty(theta_values.size)
    repeated_bell_acceptance_rates = np.empty(theta_values.size)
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
        if point_seed is None:
            bell_seed = None
            coherence_seed = None
            dfe_seed = None
        else:
            component_seeds = np.random.SeedSequence(point_seed).generate_state(
                3,
                dtype=np.uint64,
            )
            bell_seed, coherence_seed, dfe_seed = map(int, component_seeds)

        proposed = logical_repeated_bell.estimate_repeated_logical_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            operation_error_rate=operation_error_rate,
            parity_rounds=parity_rounds,
            qec_cycles_per_parity=qec_cycles_per_parity,
            bell_backend=bell_backend,
            bell_threads=bell_threads,
            metal_batch_size=metal_batch_size,
            coherence_backend=coherence_backend,
            bell_seed=bell_seed,
            coherence_seed=coherence_seed,
            bias_correct_coherence=BIAS_CORRECT_COHERENCE,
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
        bell_projection_pass_rates[index] = proposed.bell.projection_pass_rate
        repeated_bell_acceptance_rates[index] = (
            proposed.bell.bell_measurement_acceptance_rate_given_projection
        )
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
            f"[repeated_bell_backend={bell_backend}, "
            f"coherence_backend={coherence_backend}, dfe_backend={flammia_liu_backend}] "
            f"operation noise p={operation_error_rate}, theta/pi={theta_over_pi:.4f}: "
            f"repeated-Bell infidelity={estimated_infidelities[index]:.6f} "
            f"(true={true_infidelities[index]:.6f}, "
            f"s.e.={infidelity_standard_errors[index]:.2e}), "
            f"Flammia-Liu infidelity={dfe_infidelities[index]:.6f} "
            f"(s.e.={dfe_standard_errors[index]:.2e}), "
            f"projection-pass rate={bell_projection_pass_rates[index]:.3f}, "
            "repeated-Bell acceptance given projection="
            f"{repeated_bell_acceptance_rates[index]:.3f}, "
            f"DFE raw copies={dfe.raw_copies_used}, accepted={dfe.accepted_copies_used}, "
            f"raw allocation=(X={dfe.raw_attempts_by_basis['X']}, "
            f"Y={dfe.raw_attempts_by_basis['Y']}, Z={dfe.raw_attempts_by_basis['Z']}), "
            f"elapsed={elapsed:.2f}s"
        )

    return RepeatedLogicalFlammiaLiuSweepResult(
        theta_over_pi=theta_values,
        bell_d_hat=bell_d_hat,
        bell_d_standard_errors=bell_d_standard_errors,
        bell_projection_pass_rates=bell_projection_pass_rates,
        repeated_bell_acceptance_rates=repeated_bell_acceptance_rates,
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


def run_repeated_logical_flammia_liu_operation_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rates: Sequence[float] = OPERATION_ERROR_RATES,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    parity_rounds: int = PARITY_ROUNDS,
    qec_cycles_per_parity: int = QEC_CYCLES_PER_PARITY,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = BELL_BACKEND,
    coherence_backend: str = COHERENCE_BACKEND,
    flammia_liu_backend: str = DFE_BACKEND,
    bell_threads: int = RUST_WORKER_THREADS,
    metal_batch_size: int = METAL_BATCH_SIZE,
    seed: int | None = RANDOM_SEED,
) -> dict[float, RepeatedLogicalFlammiaLiuSweepResult]:
    """Run the repeated-Bell and DFE comparison for each operation-error rate."""
    results: dict[float, RepeatedLogicalFlammiaLiuSweepResult] = {}
    for operation_error_rate in operation_error_rates:
        start = time.perf_counter()
        print(
            f"=== repeated Bell versus DFE, operation noise p={operation_error_rate}: "
            f"starting {len(theta_over_pi_values)} theta/pi points ==="
        )
        results[operation_error_rate] = run_repeated_logical_flammia_liu_sweep(
            theta_over_pi_values,
            operation_error_rate=operation_error_rate,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            parity_rounds=parity_rounds,
            qec_cycles_per_parity=qec_cycles_per_parity,
            flammia_liu_total_raw_copies=flammia_liu_total_raw_copies,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            flammia_liu_backend=flammia_liu_backend,
            bell_threads=bell_threads,
            metal_batch_size=metal_batch_size,
            seed=seed,
        )
        elapsed = time.perf_counter() - start
        print(
            f"=== repeated Bell versus DFE, operation noise p={operation_error_rate}: "
            f"done, elapsed={elapsed:.2f}s ==="
        )
    return results


def run_repeated_logical_flammia_liu_sweep_demo(
    theta_over_pi_values: Sequence[float] | np.ndarray | None = None,
    *,
    operation_error_rates: Sequence[float] = OPERATION_ERROR_RATES,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    parity_rounds: int = PARITY_ROUNDS,
    qec_cycles_per_parity: int = QEC_CYCLES_PER_PARITY,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = BELL_BACKEND,
    coherence_backend: str = COHERENCE_BACKEND,
    flammia_liu_backend: str = DFE_BACKEND,
    bell_threads: int = RUST_WORKER_THREADS,
    metal_batch_size: int = METAL_BATCH_SIZE,
    seed: int | None = RANDOM_SEED,
    output_dir: str | Path | None = None,
) -> dict[float, RepeatedLogicalFlammiaLiuSweepResult]:
    """Run the repeated-Bell DFE comparison and save its three figures."""
    theta_axis = np.asarray(
        THETA_OVER_PI_VALUES if theta_over_pi_values is None else theta_over_pi_values,
        dtype=float,
    )
    dfe_copies = resolve_flammia_liu_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
        flammia_liu_total_raw_copies,
    )
    results = run_repeated_logical_flammia_liu_operation_sweep(
        theta_axis,
        operation_error_rates=operation_error_rates,
        resource_error_rate=resource_error_rate,
        bell_raw_attempts=bell_raw_attempts,
        pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
        parity_rounds=parity_rounds,
        qec_cycles_per_parity=qec_cycles_per_parity,
        flammia_liu_total_raw_copies=dfe_copies,
        bell_backend=bell_backend,
        coherence_backend=coherence_backend,
        flammia_liu_backend=flammia_liu_backend,
        bell_threads=bell_threads,
        metal_batch_size=metal_batch_size,
        seed=seed,
    )
    theory_source = results.get(0.0)
    destination = (
        logical._timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    )
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Saving repeated logical Bell versus DFE outputs under {destination}")

    proposed_copies = comparison_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
    )
    base_suffix = (
        f"d{logical.DISTANCE}_pos-{logical.PERTURBED_POSITION}_"
        f"repeated-bell-{bell_raw_attempts}_pauli-{pauli_raw_attempts_per_basis}_"
        f"rounds-{parity_rounds}_qec-per-parity-{qec_cycles_per_parity}_"
        f"bell-backend-{bell_backend}_"
        f"coherence-backend-{coherence_backend}_dfe-backend-{flammia_liu_backend}"
    )
    if bell_backend == "metal":
        base_suffix += f"_metal-batch-{metal_batch_size}"

    for operation_error_rate in sorted(results):
        result = results[operation_error_rate]
        suffix = f"{base_suffix}_operation-{operation_error_rate}"
        bell_path = logical._save_multi_rate_sweep_plot(
            theta_axis,
            {operation_error_rate: (result.bell_d_hat, result.bell_d_standard_errors)},
            None if theory_source is None else theory_source.bell_d_theory,
            destination / f"logical_repeated_bell_d_{suffix}.pdf",
            title=(
                f"Repeated logical Bell ($d={logical.DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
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
            destination / f"logical_repeated_coherence_c2_{suffix}.pdf",
            title=(
                f"Logical coherence ($d={logical.DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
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
            destination / f"logical_repeated_fidelity_flammia_liu_{suffix}.pdf",
            title=(
                f"Logical fidelity ($d={logical.DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
            ),
            ylabel="Infidelity",
            comparison_series_by_operation_rate={
                operation_error_rate: (
                    result.flammia_liu_estimated_infidelities,
                    result.flammia_liu_infidelity_standard_errors,
                )
            },
            primary_series_name="Repeated Bell protocol",
            comparison_series_name="Flammia-Liu DFE",
            copies_per_primary_point=proposed_copies,
            copies_per_comparison_point=dfe_copies,
        )
        print(f"[operation noise p={operation_error_rate}] saved repeated Bell plot={bell_path}")
        print(f"[operation noise p={operation_error_rate}] saved coherence plot={coherence_path}")
        print(f"[operation noise p={operation_error_rate}] saved fidelity plot={fidelity_path}")

    if len(results) > 1 and any(rate > 0.0 for rate in results):
        bias_summary = summarize_operation_noise_bias(results)
        scaling_path = save_operation_noise_bias_scaling_plot(
            bias_summary,
            destination / f"logical_repeated_operation_noise_bias_scaling_{base_suffix}.pdf",
            resource_error_rate=resource_error_rate,
        )
        print(f"Saved operation-noise bias scaling plot={scaling_path}")

    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the repeated-Bell DFE comparison."""
    parser = argparse.ArgumentParser(
        description="Compare repeated logical Bell fidelity estimation with Flammia-Liu DFE."
    )
    parser.add_argument("--theta-over-pi", type=float, nargs="+", default=None)
    parser.add_argument("--resource-p", type=float, default=RESOURCE_ERROR_RATE)
    parser.add_argument("--operation-p", type=float, nargs="+", default=OPERATION_ERROR_RATES)
    parser.add_argument("--bell-shots", type=int, default=BELL_SHOTS)
    parser.add_argument("--pauli-shots", type=int, default=PAULI_SHOTS_PER_BASIS)
    parser.add_argument("--parity-rounds", type=int, default=PARITY_ROUNDS)
    parser.add_argument(
        "--qec-cycles-per-parity",
        type=int,
        default=QEC_CYCLES_PER_PARITY,
    )
    parser.add_argument(
        "--bell-backend",
        choices=("python", "rust", "metal"),
        default=BELL_BACKEND,
    )
    parser.add_argument(
        "--coherence-backend",
        choices=("python", "rust", "metal"),
        default=COHERENCE_BACKEND,
    )
    parser.add_argument(
        "--dfe-backend",
        choices=("python", "rust", "metal"),
        default=DFE_BACKEND,
    )
    parser.add_argument("--dfe-copies", type=int, default=None)
    parser.add_argument("--threads", type=int, default=RUST_WORKER_THREADS)
    parser.add_argument("--metal-batch-size", type=int, default=METAL_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    """Run the repeated-Bell DFE comparison and save its plots and log together."""
    args = _parse_args(argv)
    output_dir = (
        logical._timestamped_logical_output_dir() if args.output_dir is None else args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / LOG_FILENAME
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving repeated logical Bell versus DFE log to {saved_log_path}")
        print(
            f"Backends: repeated Bell={args.bell_backend}, "
            f"coherence={args.coherence_backend}, Flammia-Liu={args.dfe_backend}"
        )
        print(
            f"Repeated Bell schedule: parity rounds={args.parity_rounds}, "
            f"QEC cycles before each parity={args.qec_cycles_per_parity}, "
            f"Metal batch size={args.metal_batch_size}"
        )
        total_start = time.perf_counter()
        run_repeated_logical_flammia_liu_sweep_demo(
            theta_over_pi_values=args.theta_over_pi,
            operation_error_rates=args.operation_p,
            resource_error_rate=args.resource_p,
            bell_raw_attempts=args.bell_shots,
            pauli_raw_attempts_per_basis=args.pauli_shots,
            parity_rounds=args.parity_rounds,
            qec_cycles_per_parity=args.qec_cycles_per_parity,
            flammia_liu_total_raw_copies=args.dfe_copies,
            bell_backend=args.bell_backend,
            coherence_backend=args.coherence_backend,
            flammia_liu_backend=args.dfe_backend,
            bell_threads=args.threads,
            metal_batch_size=args.metal_batch_size,
            seed=args.seed,
            output_dir=output_dir,
        )
        elapsed = time.perf_counter() - total_start
        print(f"Total runtime: {elapsed:.2f}s ({elapsed / 60.0:.2f} min)")
    return output_dir


if __name__ == "__main__":
    main()
