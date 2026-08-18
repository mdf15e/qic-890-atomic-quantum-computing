import numpy as np
import pytest

from src.simulations.physical.physical_plot import (
    ComponentSweepResult,
    FidelitySweepResult,
    save_component_sweep_plot,
    save_fidelity_sweep_plot,
)


def test_save_component_sweep_plot_creates_a_nonempty_pdf(tmp_path) -> None:
    """Plot an estimated protocol component against its exact value with error bars."""
    result = ComponentSweepResult(
        theta_over_pi=np.array([0.01, 0.02, 0.03]),
        exact_values=np.array([0.001, 0.002, 0.003]),
        estimated_values=np.array([0.0011, 0.0018, 0.0032]),
        standard_errors=np.array([0.0001, 0.0001, 0.0002]),
    )
    output_path = tmp_path / "component.pdf"

    returned_path = save_component_sweep_plot(
        result,
        output_path,
        title="Bell part",
        ylabel=r"$d$",
        estimate_label=r"Estimated $d$",
        exact_label=r"Exact $d$",
    )

    assert returned_path == output_path
    assert output_path.stat().st_size > 0


def test_save_fidelity_sweep_plot_creates_a_nonempty_png(tmp_path) -> None:
    """Save labeled true and estimated infidelity curves as a nonempty PNG file."""
    result = FidelitySweepResult(
        theta_over_pi=np.array([0.01, 0.02, 0.03]),
        true_infidelities=np.array([0.01, 0.01, 0.01]),
        estimated_infidelities=np.array([0.009, 0.011, 0.010]),
        infidelity_standard_errors=np.array([0.001, 0.001, 0.001]),
    )
    output_path = tmp_path / "sweep.png"

    returned_path = save_fidelity_sweep_plot(result, output_path, title="Test sweep")

    assert returned_path == output_path
    assert output_path.stat().st_size > 0


def test_save_fidelity_sweep_plot_overlays_a_matched_tomography_result(tmp_path) -> None:
    """Overlay protocol and tomography error bars on the same theta sweep."""
    protocol = FidelitySweepResult(
        theta_over_pi=np.array([0.01, 0.02]),
        true_infidelities=np.array([0.01, 0.01]),
        estimated_infidelities=np.array([0.009, 0.011]),
        infidelity_standard_errors=np.array([0.001, 0.001]),
    )
    tomography = FidelitySweepResult(
        theta_over_pi=np.array([0.01, 0.02]),
        true_infidelities=np.array([0.01, 0.01]),
        estimated_infidelities=np.array([0.007, 0.014]),
        infidelity_standard_errors=np.array([0.004, 0.004]),
    )
    output_path = tmp_path / "comparison.pdf"

    save_fidelity_sweep_plot(
        protocol,
        output_path,
        title="Method comparison",
        comparison_result=tomography,
    )

    assert output_path.stat().st_size > 0


def test_save_fidelity_sweep_plot_rejects_mismatched_comparison_angles(tmp_path) -> None:
    """Reject comparison curves that do not share the protocol angle grid."""
    result = FidelitySweepResult(
        theta_over_pi=np.array([0.01]),
        true_infidelities=np.array([0.01]),
        estimated_infidelities=np.array([0.01]),
        infidelity_standard_errors=np.array([0.001]),
    )
    comparison = FidelitySweepResult(
        theta_over_pi=np.array([0.02]),
        true_infidelities=np.array([0.01]),
        estimated_infidelities=np.array([0.01]),
        infidelity_standard_errors=np.array([0.001]),
    )

    with pytest.raises(ValueError, match="same theta/pi"):
        save_fidelity_sweep_plot(
            result,
            tmp_path / "invalid.pdf",
            title="Invalid comparison",
            comparison_result=comparison,
        )
