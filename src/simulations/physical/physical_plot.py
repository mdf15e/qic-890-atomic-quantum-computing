from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class FidelitySweepResult:
    """True and estimated infidelities over a theta/pi sweep."""

    theta_over_pi: np.ndarray
    true_infidelities: np.ndarray
    estimated_infidelities: np.ndarray
    infidelity_standard_errors: np.ndarray


@dataclass(frozen=True)
class ComponentSweepResult:
    """Exact and estimated values of one protocol component over a theta/pi sweep."""

    theta_over_pi: np.ndarray
    exact_values: np.ndarray
    estimated_values: np.ndarray
    standard_errors: np.ndarray


def _place_legend_inside_upper_right(axis) -> None:
    """Place the legend inside the upper-right corner without covering plotted data."""
    handles, labels = axis.get_legend_handles_labels()
    if not handles:
        return
    lower, upper = axis.get_ylim()
    span = upper - lower
    if not np.isfinite(span) or span <= 0:
        span = 1.0
    reserved_fraction = min(0.40, 0.12 + 0.055 * len(labels))
    axis.set_ylim(lower, lower + span / (1.0 - reserved_fraction))
    axis.legend(loc="upper right", borderaxespad=0.8)


def save_fidelity_sweep_plot(
    result: FidelitySweepResult,
    output_path: str | Path,
    *,
    title: str,
    estimate_label: str = "Estimated infidelity",
    comparison_result: FidelitySweepResult | None = None,
    comparison_label: str = "State tomography",
) -> Path:
    """Plot protocol infidelity estimates with an optional comparison estimator."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.errorbar(
        result.theta_over_pi,
        result.estimated_infidelities,
        yerr=result.infidelity_standard_errors,
        fmt="o-",
        color="tab:blue",
        capsize=4,
        label=f"{estimate_label} ($\\pm1$ s.e.)",
    )
    if comparison_result is not None:
        if not np.array_equal(result.theta_over_pi, comparison_result.theta_over_pi):
            raise ValueError("comparison_result must use the same theta/pi values.")
        axis.errorbar(
            comparison_result.theta_over_pi,
            comparison_result.estimated_infidelities,
            yerr=comparison_result.infidelity_standard_errors,
            fmt="s-",
            color="tab:orange",
            capsize=4,
            label=f"{comparison_label} ($\\pm1$ s.e.)",
        )
    axis.plot(
        result.theta_over_pi,
        result.true_infidelities,
        "--",
        color="tab:green",
        label="True infidelity",
    )
    axis.set_xlabel(r"$\theta/\pi$")
    axis.set_ylabel("Infidelity")
    axis.set_title(title)
    axis.set_xticks(result.theta_over_pi)
    axis.grid(alpha=0.3)
    _place_legend_inside_upper_right(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def save_component_sweep_plot(
    result: ComponentSweepResult,
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
    estimate_label: str,
    exact_label: str,
) -> Path:
    """Plot one estimated protocol component against its exact value."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.errorbar(
        result.theta_over_pi,
        result.estimated_values,
        yerr=result.standard_errors,
        fmt="o-",
        color="tab:blue",
        capsize=4,
        label=f"{estimate_label} ($\\pm1$ s.e.)",
    )
    axis.plot(
        result.theta_over_pi,
        result.exact_values,
        "--",
        color="tab:green",
        label=exact_label,
    )
    axis.set_xlabel(r"$\theta/\pi$")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.set_xticks(result.theta_over_pi)
    axis.grid(alpha=0.3)
    _place_legend_inside_upper_right(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path
