from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from src.models.surface_code_native_ver2 import NativeGateErrorRates
from src.simulations.logical import logical_rust

# ==========================================
# グローバル設定
# ==========================================
DISTANCE: int = 3
ITERATION: int = 1000
THETA_MIN_OVER_PI: float = 0.0
THETA_MAX_OVER_PI: float = 0.5
THETA_POINTS: int = 30
NOISE_LEVELS: list[float] = [0.0, 0.001, 0.005, 0.01]
CASES: list[str] = ["Projected", "Corrected"]
PERTURBED_POSITION: str = "logical_path"
STATE_PREPARATION_TYPE: str = "native-ver2-circuit"
BASE_SEED: int = 13579
OUTPUT_DIR: str = "src/simulations/outputs"


@dataclass(frozen=True)
class SimulationPoint:
    """Store one native-ver2 noisy d=3 simulation result."""

    theta_over_pi: float
    probability: float
    valid_samples: int
    logical_errors: int


def _validate_configuration() -> None:
    """Validate settings supported by the Rust CPU native-ver2 d=3 kernel."""
    if DISTANCE != 3:
        raise ValueError("noisy_d3_native_ver2 supports only DISTANCE=3.")
    if PERTURBED_POSITION != "logical_path":
        raise ValueError("Rust native-ver2 currently supports only logical_path perturbations.")
    if STATE_PREPARATION_TYPE != "native-ver2-circuit":
        raise ValueError("STATE_PREPARATION_TYPE must be 'native-ver2-circuit'.")
    if ITERATION < 0:
        raise ValueError("ITERATION must be non-negative.")
    if THETA_POINTS < 1:
        raise ValueError("THETA_POINTS must be positive.")


def _case_is_corrected(case_type: str) -> bool:
    """Return whether the case name selects MWPM correction instead of postselection."""
    if case_type == "Corrected":
        return True
    if case_type == "Projected":
        return False
    raise ValueError("case_type must be 'Projected' or 'Corrected'.")


def _native_error_rates(p: float) -> NativeGateErrorRates:
    """Return uniform native-gate error rates for one plotted noise level."""
    return NativeGateErrorRates(global_xy=p, local_z=p, local_cz=p)


def _seed_for(noise_index: int, case_index: int, theta_index: int) -> int:
    """Return a deterministic per-point seed independent of Python hash randomization."""
    return BASE_SEED + 1_000_003 * noise_index + 10_007 * case_index + theta_index


def calculate_pL(
    theta_over_pi: float,
    p: float,
    n_iterations: int,
    case_type: str,
    seed: int,
) -> SimulationPoint:
    """Calculate logical error probability using the Rust CPU native-ver2 d=3 shot loop."""
    error_rates = _native_error_rates(p)
    valid_samples, logical_errors = logical_rust.run_native_ver2_d3_chunk(
        theta=theta_over_pi * np.pi,
        global_xy_error_rate=error_rates.global_xy,
        local_z_error_rate=error_rates.local_z,
        local_cz_error_rate=error_rates.local_cz,
        shots=n_iterations,
        seed=seed,
        corrected=_case_is_corrected(case_type),
    )
    probability = logical_errors / valid_samples if valid_samples > 0 else 0.0
    return SimulationPoint(
        theta_over_pi=theta_over_pi,
        probability=probability,
        valid_samples=valid_samples,
        logical_errors=logical_errors,
    )


def simulation_manager(
    theta_axis: np.ndarray,
    p_val: float,
    case_type: str,
    noise_index: int,
    case_index: int,
) -> list[SimulationPoint]:
    """Run one full p/case sweep with Rust CPU native-ver2 simulations."""
    results = []
    for theta_index, theta_over_pi in enumerate(theta_axis):
        point = calculate_pL(
            theta_over_pi=float(theta_over_pi),
            p=p_val,
            n_iterations=ITERATION,
            case_type=case_type,
            seed=_seed_for(noise_index, case_index, theta_index),
        )
        print(
            f"native-ver2 d={DISTANCE}, p={p_val}, case={case_type}, "
            f"theta/pi={theta_over_pi:.4f}: pL={point.probability:.4e}, "
            f"valid={point.valid_samples}/{ITERATION}, errors={point.logical_errors}"
        )
        results.append(point)
    return results


def _save_plot(theta_axis: np.ndarray, all_results: dict[tuple[float, str], list[SimulationPoint]]) -> str:
    """Save the noisy d=3 native-ver2 simulation plot and return its path."""
    plt.figure(figsize=(10, 7))
    for p in NOISE_LEVELS:
        for case in CASES:
            pL_results = [point.probability for point in all_results[(p, case)]]
            label_str = f"p={p}, {case}"
            linestyle = "-" if case == "Projected" else "--"
            marker = "o" if case == "Projected" else "s"
            plt.plot(
                theta_axis,
                pL_results,
                linestyle=linestyle,
                marker=marker,
                markersize=4,
                label=label_str,
            )

    plt.xlabel(r"$\theta / \pi$")
    plt.ylabel(r"$p_L$")
    plt.title(f"Native-ver2 Surface Code {STATE_PREPARATION_TYPE} (d={DISTANCE}, iter={ITERATION})")
    plt.grid(True)
    axis = plt.gca()
    _, labels = axis.get_legend_handles_labels()
    lower, upper = axis.get_ylim()
    span = upper - lower if upper > lower else 1.0
    reserved_fraction = min(0.40, 0.12 + 0.055 * len(labels))
    axis.set_ylim(lower, lower + span / (1.0 - reserved_fraction))
    plt.legend(loc="upper right", borderaxespad=0.8)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_filename = (
        f"noisy_d{DISTANCE}_native_ver2_"
        f"pos-{PERTURBED_POSITION}_"
        f"prep-{STATE_PREPARATION_TYPE}_"
        f"iter-{ITERATION}.png"
    )
    save_path = os.path.join(OUTPUT_DIR, save_filename)
    plt.savefig(save_path)
    plt.close()
    return save_path


def main() -> None:
    """Run the native-ver2 noisy d=3 simulation configured by module-level constants."""
    _validate_configuration()
    theta_axis = np.linspace(THETA_MIN_OVER_PI, THETA_MAX_OVER_PI, THETA_POINTS)
    all_results: dict[tuple[float, str], list[SimulationPoint]] = {}

    for noise_index, p in enumerate(NOISE_LEVELS):
        for case_index, case in enumerate(CASES):
            print(f"Simulating native-ver2: p={p}, Case={case}, Prep={STATE_PREPARATION_TYPE}...")
            all_results[(p, case)] = simulation_manager(
                theta_axis=theta_axis,
                p_val=p,
                case_type=case,
                noise_index=noise_index,
                case_index=case_index,
            )

    save_path = _save_plot(theta_axis, all_results)
    print(f"\nSimulation complete. Plot saved at: {save_path}")


if __name__ == "__main__":
    main()
