from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ComponentSweepResult:
    """Exact and sampled values for one term over a theta/pi sweep."""

    theta_over_pi: np.ndarray
    exact_values: np.ndarray
    estimated_values: np.ndarray
    standard_errors: np.ndarray


@dataclass(frozen=True)
class FidelitySweepResult:
    """Exact and sampled infidelities over a theta/pi sweep."""

    theta_over_pi: np.ndarray
    exact_infidelities: np.ndarray
    estimated_infidelities: np.ndarray
    infidelity_standard_errors: np.ndarray


def _place_legend_inside_upper_right(axis) -> None:
    """Reserve space above the data and keep the legend inside the axes."""
    handles, labels = axis.get_legend_handles_labels()
    if not handles:
        return
    lower, upper = axis.get_ylim()
    span = upper - lower
    if not np.isfinite(span) or span <= 0.0:
        span = 1.0
    reserved_fraction = min(0.38, 0.12 + 0.055 * len(labels))
    axis.set_ylim(lower, lower + span / (1.0 - reserved_fraction))
    axis.legend(loc="upper right", borderaxespad=0.8)


def save_component_plot(
    result: ComponentSweepResult,
    output_path: str | Path,
    *,
    ylabel: str,
    title: str,
) -> Path:
    """Save one component estimate together with its exact value."""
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
        label=r"Estimate ($\pm1$ s.e.)",
    )
    axis.plot(
        result.theta_over_pi,
        result.exact_values,
        "--",
        color="tab:green",
        label="Exact value",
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


def save_fidelity_plot(
    result: FidelitySweepResult,
    output_path: str | Path,
    *,
    title: str,
    estimate_label: str = "Our protocol",
    comparison_result: FidelitySweepResult | None = None,
    comparison_label: str = "Flammia-Liu DFE",
) -> Path:
    """Save the combined infidelity and an optional equal-copy comparison."""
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
        result.exact_infidelities,
        "--",
        color="tab:green",
        label="Exact infidelity",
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
