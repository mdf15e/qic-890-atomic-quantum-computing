from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.physical.physical_depolarizing import (
    apply_depolarizing_channel,
    run_depolarizing_protocol_sweep,
)
from src.simulations.physical.physical_plot import (
    FidelitySweepResult,
    save_component_sweep_plot,
    save_fidelity_sweep_plot,
)
from src.simulations.physical.physical_state import (
    physical_resource_density_matrix,
    target_fidelity,
)
from src.simulations.physical.physical_ver2 import (
    FlammiaLiuEstimate,
    FlammiaLiuSweepResult,
    estimate_flammia_liu_fidelity_fixed_budget,
)


# ==========================================
# Depolarizing-channel simulation configuration
# ==========================================
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
DEPOLARIZING_ERROR_PROBABILITY = 0.0015
BELL_SHOTS = 40_000
PAULI_SHOTS_PER_BASIS = 10_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEED = 24680
BIAS_CORRECT_COHERENCE = True

OUTPUT_ROOT = Path("src/simulations/outputs")
OUTPUT_BELL_FILENAME = "physical_depolarizing_bell_d.pdf"
OUTPUT_COHERENCE_FILENAME = "physical_depolarizing_coherence_c2.pdf"
OUTPUT_FILENAME = "physical_depolarizing_fidelity_flammia_liu.pdf"


def run_depolarizing_flammia_liu_sweep(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    *,
    error_probability: float = DEPOLARIZING_ERROR_PROBABILITY,
    physical_copy_budget: int | None = None,
    seed: int = RANDOM_SEED,
    readout_error_rate: float = PAULI_READOUT_ERROR_RATE,
) -> FlammiaLiuSweepResult:
    """Estimate depolarized target fidelity with the Flammia-Liu protocol."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")
    if not 0.0 <= error_probability <= 1.0:
        raise ValueError("error_probability must satisfy 0 <= p <= 1.")
    copy_budget = (
        (2 * BELL_SHOTS) + (3 * PAULI_SHOTS_PER_BASIS)
        if physical_copy_budget is None
        else physical_copy_budget
    )

    sweep_seeds = np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint32)
    true_infidelities = np.empty(theta_values.size)
    estimated_infidelities = np.empty(theta_values.size)
    standard_errors = np.empty(theta_values.size)
    estimates: list[FlammiaLiuEstimate] = []

    for index, theta_over_pi in enumerate(theta_values):
        theta = float(theta_over_pi * np.pi)
        ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)
        noisy_rho = apply_depolarizing_channel(ideal_rho, error_probability)
        estimate = estimate_flammia_liu_fidelity_fixed_budget(
            noisy_rho,
            theta,
            physical_copy_budget=copy_budget,
            seed=int(sweep_seeds[index]),
            readout_error_rate=readout_error_rate,
        )
        estimates.append(estimate)
        true_infidelities[index] = 1.0 - target_fidelity(noisy_rho, theta)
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
    """Create and return the output directory for one depolarizing simulation run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / f"physical_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_depolarizing_fidelity_sweep_main(output_path: str | Path) -> None:
    """Run the proposed protocol and DFE and save both components and fidelity."""
    proposed_copies = (2 * BELL_SHOTS) + (3 * PAULI_SHOTS_PER_BASIS)
    protocol = run_depolarizing_protocol_sweep(
        THETA_OVER_PI_VALUES,
        error_probability=DEPOLARIZING_ERROR_PROBABILITY,
        bell_shots=BELL_SHOTS,
        pauli_shots_per_basis=PAULI_SHOTS_PER_BASIS,
        seed=RANDOM_SEED,
        bias_correct_coherence=BIAS_CORRECT_COHERENCE,
        pauli_readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )
    proposed = protocol.fidelity
    dfe = run_depolarizing_flammia_liu_sweep(
        THETA_OVER_PI_VALUES,
        error_probability=DEPOLARIZING_ERROR_PROBABILITY,
        physical_copy_budget=proposed_copies,
        seed=RANDOM_SEED + 1,
        readout_error_rate=PAULI_READOUT_ERROR_RATE,
    )

    print(f"depolarizing error probability={DEPOLARIZING_ERROR_PROBABILITY:.6f}")
    print(f"paper per-Pauli error rate={DEPOLARIZING_ERROR_PROBABILITY / 3.0:.6f}")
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
        title="Depolarizing channel: Bell part",
        ylabel=r"$d$",
        estimate_label=r"Estimated $d$",
        exact_label=r"Exact $d$",
    )
    coherence_path = save_component_sweep_plot(
        protocol.coherence,
        output_path.with_name(OUTPUT_COHERENCE_FILENAME),
        title="Depolarizing channel: coherent part",
        ylabel=r"$|c|^2$",
        estimate_label=r"Estimated $|c|^2$",
        exact_label=r"Exact $|c|^2$",
    )
    fidelity_path = save_fidelity_sweep_plot(
        proposed,
        output_path,
        title="Depolarizing-channel fidelity estimation",
        estimate_label=f"Proposed protocol (N={proposed_copies:,})",
        comparison_result=dfe.fidelity,
        comparison_label=f"Flammia-Liu DFE (N={proposed_copies:,})",
    )
    print(f"saved Bell plot={bell_path}")
    print(f"saved coherence plot={coherence_path}")
    print(f"saved fidelity plot={fidelity_path}")


def main(output_dir: str | Path | None = None) -> Path:
    """Run the depolarizing DFE comparison and save its three plots and log."""
    output_dir = _timestamped_physical_output_dir() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILENAME
    log_path = output_dir / "physical_depolarizing_ver2_run_log.txt"
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving physical outputs under {output_dir}")
        print(f"Saving depolarizing physical log to {saved_log_path}")
        _run_depolarizing_fidelity_sweep_main(output_path)
    return output_dir


if __name__ == "__main__":
    main()
