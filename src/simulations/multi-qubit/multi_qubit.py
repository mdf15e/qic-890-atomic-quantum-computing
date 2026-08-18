from __future__ import annotations

# ruff: noqa: E402

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


MODULE_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
for import_directory in (MODULE_DIRECTORY, REPOSITORY_ROOT):
    if str(import_directory) not in sys.path:
        sys.path.insert(0, str(import_directory))

from multi_qubit_bell import BellEstimate, estimate_antisymmetric_probability
from multi_qubit_classical_shadow import (
    GlobalCliffordEstimate,
    estimate_squared_distance_global_clifford,
)
from multi_qubit_flammia_liu import (
    FlammiaLiuEstimate,
    estimate_flammia_liu_fidelity_fixed_budget,
)
from multi_qubit_plot import (
    ComponentSweepResult,
    FidelitySweepResult,
    save_component_plot,
    save_fidelity_plot,
)
from multi_qubit_squared_distance import (
    SquaredDistanceEstimate,
    estimate_squared_distance,
)
from multi_qubit_state import (
    ExactProtocolQuantities,
    exact_protocol_quantities,
    prepare_noisy_resource_density_matrix,
    target_state_vector,
)
from src.simulations.logging_utils import tee_stdout_to_file


# ============================================
# Three-qubit physical simulation configuration
# ============================================
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
ROTATION_ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]

# Each rate is applied both after every H and RZ and after every CZ.
ERROR_RATES = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.008]

BELL_SHOTS_PER_BLOCK = 120_000
PAULI_SHOTS_PER_STRING = 12_000
INDEPENDENT_ESTIMATION_BLOCKS = 3

# The Pauli estimator above is always the main protocol. Set this flag to True
# to run the optional global Clifford shadow estimator as a separate comparison.
RUN_GLOBAL_CLIFFORD = False
GLOBAL_CLIFFORD_SNAPSHOTS_PER_BATCH = 100_000

RANDOM_SEEDS = list(range(271828, 271858))
OUTPUT_ROOT = REPOSITORY_ROOT / "src/simulations/outputs"


SquaredDistanceEstimateType = SquaredDistanceEstimate | GlobalCliffordEstimate


@dataclass(frozen=True)
class MultiQubitFidelityEstimate:
    """Combined estimate obtained from Bell and squared-distance data."""

    bell: BellEstimate
    squared_distance: SquaredDistanceEstimateType
    block_values: tuple[float, ...]
    block_standard_errors: tuple[float, ...]
    infidelity_hat_raw: float
    infidelity_hat: float
    infidelity_standard_error: float

    @property
    def fidelity_hat(self) -> float:
        """Return the fidelity corresponding to the clipped infidelity estimate."""
        return 1.0 - self.infidelity_hat

    @property
    def copies_used(self) -> int:
        """Return the total resource-state count for this estimate."""
        return self.bell.copies_used + self.squared_distance.copies_used


@dataclass(frozen=True)
class MultiQubitPointResult:
    """All exact and sampled estimates for one base rotation angle."""

    exact: ExactProtocolQuantities
    pauli: MultiQubitFidelityEstimate
    pauli_flammia_liu: FlammiaLiuEstimate
    global_clifford: MultiQubitFidelityEstimate | None
    global_clifford_flammia_liu: FlammiaLiuEstimate | None


@dataclass(frozen=True)
class MultiQubitSweepResult:
    """All exact and sampled outputs from a three-qubit theta sweep."""

    theta_over_pi: np.ndarray
    exact_quantities: tuple[ExactProtocolQuantities, ...]
    estimates: tuple[MultiQubitFidelityEstimate, ...]
    flammia_liu_estimates: tuple[FlammiaLiuEstimate, ...]
    global_clifford_estimates: tuple[MultiQubitFidelityEstimate, ...] | None
    global_clifford_flammia_liu_estimates: tuple[FlammiaLiuEstimate, ...] | None


def combine_bell_and_squared_distance(
    bell: BellEstimate,
    squared_distance: SquaredDistanceEstimateType,
) -> MultiQubitFidelityEstimate:
    """Add d-minus and h/2 inside each block before taking their median."""
    if len(bell.block_values) != squared_distance.blocks:
        raise ValueError("Bell and squared-distance estimates must use the same block count.")
    if len(squared_distance.block_standard_errors) != squared_distance.blocks:
        raise ValueError("Every squared-distance block must have a standard error.")

    block_values = tuple(
        float(bell_value + 0.5 * distance_value)
        for bell_value, distance_value in zip(
            bell.block_values,
            squared_distance.block_values,
            strict=True,
        )
    )
    block_standard_errors = tuple(
        float(
            np.sqrt(
                max(
                    0.0,
                    bell_value * (1.0 - bell_value) / bell.shots_per_block,
                )
                + 0.25 * distance_error**2
            )
        )
        for bell_value, distance_error in zip(
            bell.block_values,
            squared_distance.block_standard_errors,
            strict=True,
        )
    )
    infidelity_hat_raw = float(np.median(block_values))
    infidelity_hat = float(np.clip(infidelity_hat_raw, 0.0, 1.0))
    if len(block_values) == 1:
        standard_error = block_standard_errors[0]
    else:
        standard_error = float(
            np.sqrt(np.pi / (2.0 * len(block_values)))
            * np.sqrt(np.mean(np.square(block_standard_errors)))
        )
    return MultiQubitFidelityEstimate(
        bell=bell,
        squared_distance=squared_distance,
        block_values=block_values,
        block_standard_errors=block_standard_errors,
        infidelity_hat_raw=infidelity_hat_raw,
        infidelity_hat=infidelity_hat,
        infidelity_standard_error=standard_error,
    )


def estimate_three_qubit_fidelity(
    *,
    theta: float,
    angle_multipliers: Sequence[float],
    single_qubit_error_rate: float,
    cz_error_rate: float,
    bell_shots_per_block: int,
    pauli_shots_per_string: int,
    blocks: int,
    run_global_clifford: bool,
    global_clifford_snapshots_per_batch: int,
    seed: int,
) -> MultiQubitPointResult:
    """Prepare one noisy state and run all requested fidelity estimators."""
    target = target_state_vector(theta, angle_multipliers)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        angle_multipliers,
        single_qubit_error_rate=single_qubit_error_rate,
        cz_error_rate=cz_error_rate,
    )
    exact = exact_protocol_quantities(rho, target)
    component_seeds = np.random.SeedSequence(seed).generate_state(5, dtype=np.uint32)

    bell = estimate_antisymmetric_probability(
        rho,
        shots_per_block=bell_shots_per_block,
        blocks=blocks,
        seed=int(component_seeds[0]),
    )
    pauli_distance = estimate_squared_distance(
        rho,
        target,
        shots_per_pauli=pauli_shots_per_string,
        blocks=blocks,
        seed=int(component_seeds[1]),
    )
    pauli = combine_bell_and_squared_distance(bell, pauli_distance)
    pauli_flammia_liu = estimate_flammia_liu_fidelity_fixed_budget(
        rho,
        target,
        physical_copy_budget=pauli.copies_used,
        seed=int(component_seeds[2]),
    )

    global_clifford = None
    global_clifford_flammia_liu = None
    if run_global_clifford:
        global_distance = estimate_squared_distance_global_clifford(
            rho,
            target,
            snapshots_per_batch=global_clifford_snapshots_per_batch,
            blocks=blocks,
            seed=int(component_seeds[3]),
        )
        global_clifford = combine_bell_and_squared_distance(bell, global_distance)
        global_clifford_flammia_liu = estimate_flammia_liu_fidelity_fixed_budget(
            rho,
            target,
            physical_copy_budget=global_clifford.copies_used,
            seed=int(component_seeds[4]),
        )

    return MultiQubitPointResult(
        exact=exact,
        pauli=pauli,
        pauli_flammia_liu=pauli_flammia_liu,
        global_clifford=global_clifford,
        global_clifford_flammia_liu=global_clifford_flammia_liu,
    )


def run_multi_qubit_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    angle_multipliers: Sequence[float] = ROTATION_ANGLE_MULTIPLIERS,
    single_qubit_error_rate: float = ERROR_RATES[-1],
    cz_error_rate: float = ERROR_RATES[-1],
    bell_shots_per_block: int = BELL_SHOTS_PER_BLOCK,
    pauli_shots_per_string: int = PAULI_SHOTS_PER_STRING,
    blocks: int = INDEPENDENT_ESTIMATION_BLOCKS,
    run_global_clifford: bool = RUN_GLOBAL_CLIFFORD,
    global_clifford_snapshots_per_batch: int = GLOBAL_CLIFFORD_SNAPSHOTS_PER_BATCH,
    seed: int = RANDOM_SEEDS[0],
) -> MultiQubitSweepResult:
    """Run the three-qubit estimators for every configured base rotation angle."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")
    if not np.all(np.isfinite(theta_values)):
        raise ValueError("theta_over_pi_values must contain only finite values.")

    sweep_seeds = np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint32)
    exact_quantities = []
    estimates = []
    flammia_liu_estimates = []
    global_clifford_estimates: list[MultiQubitFidelityEstimate] | None = (
        [] if run_global_clifford else None
    )
    global_clifford_flammia_liu_estimates: list[FlammiaLiuEstimate] | None = (
        [] if run_global_clifford else None
    )
    for index, theta_over_pi in enumerate(theta_values):
        started = perf_counter()
        point = estimate_three_qubit_fidelity(
            theta=float(theta_over_pi * np.pi),
            angle_multipliers=angle_multipliers,
            single_qubit_error_rate=single_qubit_error_rate,
            cz_error_rate=cz_error_rate,
            bell_shots_per_block=bell_shots_per_block,
            pauli_shots_per_string=pauli_shots_per_string,
            blocks=blocks,
            run_global_clifford=run_global_clifford,
            global_clifford_snapshots_per_batch=global_clifford_snapshots_per_batch,
            seed=int(sweep_seeds[index]),
        )
        exact_quantities.append(point.exact)
        estimates.append(point.pauli)
        flammia_liu_estimates.append(point.pauli_flammia_liu)
        if run_global_clifford:
            assert global_clifford_estimates is not None
            assert global_clifford_flammia_liu_estimates is not None
            assert point.global_clifford is not None
            assert point.global_clifford_flammia_liu is not None
            global_clifford_estimates.append(point.global_clifford)
            global_clifford_flammia_liu_estimates.append(point.global_clifford_flammia_liu)

        message = (
            f"theta/pi={theta_over_pi:.4f}: "
            f"d_minus={point.pauli.bell.d_hat:.6e} "
            f"(exact={point.exact.d_minus:.6e}), "
            f"h_Pauli={point.pauli.squared_distance.h_hat:.6e} "
            f"(exact={point.exact.squared_distance:.6e}), "
            f"infidelity={point.pauli.infidelity_hat:.6e} "
            f"(exact={point.exact.infidelity:.6e}, "
            f"s.e.={point.pauli.infidelity_standard_error:.3e}), "
            f"Flammia-Liu={point.pauli_flammia_liu.infidelity_hat:.6e} "
            f"(s.e.={point.pauli_flammia_liu.infidelity_standard_error:.3e}), "
            f"copies/method={point.pauli.copies_used}"
        )
        if point.global_clifford is not None:
            assert point.global_clifford_flammia_liu is not None
            message += (
                f", h_GlobalClifford="
                f"{point.global_clifford.squared_distance.h_hat:.6e}, "
                f"global-infidelity={point.global_clifford.infidelity_hat:.6e} "
                f"(s.e.={point.global_clifford.infidelity_standard_error:.3e}), "
                f"global-matched Flammia-Liu="
                f"{point.global_clifford_flammia_liu.infidelity_hat:.6e}, "
                f"global copies/method={point.global_clifford.copies_used}"
            )
        print(f"{message}, elapsed={perf_counter() - started:.2f}s")

    return MultiQubitSweepResult(
        theta_over_pi=theta_values,
        exact_quantities=tuple(exact_quantities),
        estimates=tuple(estimates),
        flammia_liu_estimates=tuple(flammia_liu_estimates),
        global_clifford_estimates=(
            tuple(global_clifford_estimates) if global_clifford_estimates is not None else None
        ),
        global_clifford_flammia_liu_estimates=(
            tuple(global_clifford_flammia_liu_estimates)
            if global_clifford_flammia_liu_estimates is not None
            else None
        ),
    )


def _save_fidelity_comparison(
    result: MultiQubitSweepResult,
    estimates: tuple[MultiQubitFidelityEstimate, ...],
    comparison_estimates: tuple[FlammiaLiuEstimate, ...],
    output_path: Path,
    *,
    estimate_label: str,
) -> Path:
    """Save one protocol estimate and its separately budget-matched DFE result."""
    exact_infidelities = np.array([item.infidelity for item in result.exact_quantities])
    return save_fidelity_plot(
        FidelitySweepResult(
            result.theta_over_pi,
            exact_infidelities,
            np.array([item.infidelity_hat for item in estimates]),
            np.array([item.infidelity_standard_error for item in estimates]),
        ),
        output_path,
        title="Three-qubit fidelity estimation",
        estimate_label=f"{estimate_label} (N={estimates[0].copies_used:,})",
        comparison_result=FidelitySweepResult(
            result.theta_over_pi,
            exact_infidelities,
            np.array([item.infidelity_hat for item in comparison_estimates]),
            np.array([item.infidelity_standard_error for item in comparison_estimates]),
        ),
        comparison_label=(f"Flammia-Liu DFE (N={comparison_estimates[0].copies_used:,})"),
    )


def save_sweep_plots(
    result: MultiQubitSweepResult,
    output_directory: str | Path,
) -> tuple[Path, ...]:
    """Save the main three plots and any enabled global Clifford plots."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    exact = result.exact_quantities
    estimates = result.estimates

    paths = [
        save_component_plot(
            ComponentSweepResult(
                result.theta_over_pi,
                np.array([item.d_minus for item in exact]),
                np.array([item.bell.d_hat for item in estimates]),
                np.array([item.bell.standard_error for item in estimates]),
            ),
            output / "multi_qubit_bell_d_minus.pdf",
            ylabel=r"Antisymmetric probability $d_-$",
            title="Three-qubit Bell part",
        ),
        save_component_plot(
            ComponentSweepResult(
                result.theta_over_pi,
                np.array([item.squared_distance for item in exact]),
                np.array([item.squared_distance.h_hat for item in estimates]),
                np.array([item.squared_distance.standard_error for item in estimates]),
            ),
            output / "multi_qubit_squared_distance.pdf",
            ylabel=r"$h=\operatorname{tr}[(\rho-P)^2]$",
            title="Three-qubit Pauli estimate of the squared distance",
        ),
        _save_fidelity_comparison(
            result,
            estimates,
            result.flammia_liu_estimates,
            output / "multi_qubit_fidelity.pdf",
            estimate_label="Our protocol",
        ),
    ]

    if result.global_clifford_estimates is not None:
        if result.global_clifford_flammia_liu_estimates is None:
            raise ValueError("Global Clifford estimates require matched DFE estimates.")
        global_estimates = result.global_clifford_estimates
        paths.append(
            save_component_plot(
                ComponentSweepResult(
                    result.theta_over_pi,
                    np.array([item.squared_distance for item in exact]),
                    np.array([item.squared_distance.h_hat for item in global_estimates]),
                    np.array([item.squared_distance.standard_error for item in global_estimates]),
                ),
                output / "multi_qubit_global_clifford_squared_distance.pdf",
                ylabel=r"$h=\operatorname{tr}[(\rho-P)^2]$",
                title="Three-qubit Global Clifford estimate",
            )
        )
        paths.append(
            _save_fidelity_comparison(
                result,
                global_estimates,
                result.global_clifford_flammia_liu_estimates,
                output / "multi_qubit_global_clifford_fidelity.pdf",
                estimate_label="Our protocol with Global Clifford measurements",
            )
        )
    return tuple(paths)


def main() -> None:
    """Run every configured error rate and seed with one shared text log."""
    error_rates = np.asarray(ERROR_RATES, dtype=float)
    if error_rates.ndim != 1 or error_rates.size == 0:
        raise ValueError("ERROR_RATES must be a nonempty one-dimensional sequence.")
    if not np.all(np.isfinite(error_rates)):
        raise ValueError("ERROR_RATES must contain only finite values.")
    if np.any((error_rates < 0.0) | (error_rates > 1.0)):
        raise ValueError("Every entry in ERROR_RATES must lie in [0, 1].")
    if np.unique(error_rates).size != error_rates.size:
        raise ValueError("ERROR_RATES must not contain duplicate values.")
    if not RANDOM_SEEDS:
        raise ValueError("RANDOM_SEEDS must contain at least one seed.")
    if len(set(RANDOM_SEEDS)) != len(RANDOM_SEEDS):
        raise ValueError("RANDOM_SEEDS must not contain duplicate seeds.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_directory = OUTPUT_ROOT / f"multi-qubit_{timestamp}"
    log_path = output_directory / "multi_qubit_run_log.txt"
    with tee_stdout_to_file(log_path) as saved_log_path:
        started = perf_counter()
        print("=== three-qubit physical fidelity simulation ===")
        print(f"theta/pi values={THETA_OVER_PI_VALUES}")
        print(f"rotation-angle multipliers={ROTATION_ANGLE_MULTIPLIERS}")
        print(
            "preparation error rates applied to both the single-qubit and "
            f"post-CZ depolarizing channels={ERROR_RATES}"
        )
        print("Bell-measurement gates and Bell readout are ideal.")
        print(
            f"shots/block: Bell={BELL_SHOTS_PER_BLOCK}, "
            f"Pauli/string={PAULI_SHOTS_PER_STRING}; blocks={INDEPENDENT_ESTIMATION_BLOCKS}"
        )
        print(f"random seeds={RANDOM_SEEDS}")
        print(f"run Global Clifford shadow estimator={RUN_GLOBAL_CLIFFORD}")
        if RUN_GLOBAL_CLIFFORD:
            print(f"Global Clifford snapshots/batch={GLOBAL_CLIFFORD_SNAPSHOTS_PER_BATCH}")
        print("Each Flammia-Liu DFE run receives its comparison protocol's copy count.")
        print("Error bars show one estimated standard error.")
        for error_rate in error_rates:
            error_rate_value = float(error_rate)
            print(f"=== depolarizing error rate={error_rate_value:g}: starting ===")
            for seed in RANDOM_SEEDS:
                print(f"=== random seed={seed}: starting ===")
                result = run_multi_qubit_sweep(
                    THETA_OVER_PI_VALUES,
                    angle_multipliers=ROTATION_ANGLE_MULTIPLIERS,
                    single_qubit_error_rate=error_rate_value,
                    cz_error_rate=error_rate_value,
                    bell_shots_per_block=BELL_SHOTS_PER_BLOCK,
                    pauli_shots_per_string=PAULI_SHOTS_PER_STRING,
                    blocks=INDEPENDENT_ESTIMATION_BLOCKS,
                    run_global_clifford=RUN_GLOBAL_CLIFFORD,
                    global_clifford_snapshots_per_batch=(GLOBAL_CLIFFORD_SNAPSHOTS_PER_BATCH),
                    seed=seed,
                )
                seed_directory = output_directory / f"error-{error_rate_value:g}" / f"seed-{seed}"
                paths = save_sweep_plots(result, seed_directory)
                for path in paths:
                    print(f"Saved plot: {path}")
                print(f"=== random seed={seed}: done ===")
            print(f"=== depolarizing error rate={error_rate_value:g}: done ===")
        print(f"Saved log: {saved_log_path}")
        print(f"Total runtime: {perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
