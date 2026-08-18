from __future__ import annotations

import numpy as np

from multi_qubit_plot import (
    ComponentSweepResult,
    FidelitySweepResult,
    save_component_plot,
    save_fidelity_plot,
)


def test_component_and_fidelity_plotters_create_nonempty_files(tmp_path) -> None:
    """Write both plot types to temporary files without leaving repository artifacts."""
    theta = np.array([0.01, 0.02])
    component_path = tmp_path / "component.pdf"
    fidelity_path = tmp_path / "fidelity.pdf"

    save_component_plot(
        ComponentSweepResult(
            theta,
            np.array([0.01, 0.02]),
            np.array([0.011, 0.019]),
            np.array([0.001, 0.001]),
        ),
        component_path,
        ylabel="Component",
        title="Component test",
    )
    save_fidelity_plot(
        FidelitySweepResult(
            theta,
            np.array([0.01, 0.02]),
            np.array([0.012, 0.018]),
            np.array([0.001, 0.001]),
        ),
        fidelity_path,
        title="Fidelity test",
    )

    assert component_path.stat().st_size > 0
    assert fidelity_path.stat().st_size > 0
