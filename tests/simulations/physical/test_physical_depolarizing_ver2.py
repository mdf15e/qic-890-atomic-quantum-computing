from typing import Any

import numpy as np
import pytest

from src.simulations.physical import physical_depolarizing_ver2
from src.simulations.physical.physical_depolarizing_ver2 import (
    main,
    run_depolarizing_flammia_liu_sweep,
)


def test_depolarizing_dfe_sweep_preserves_the_channel_infidelity() -> None:
    """Estimate the same depolarized target state at every requested angle."""
    arguments: dict[str, Any] = {
        "theta_over_pi_values": [0.01, 0.03],
        "error_probability": 0.075,
        "physical_copy_budget": 101,
        "seed": 13579,
    }

    first = run_depolarizing_flammia_liu_sweep(**arguments)
    second = run_depolarizing_flammia_liu_sweep(**arguments)

    np.testing.assert_allclose(first.fidelity.theta_over_pi, [0.01, 0.03])
    np.testing.assert_allclose(first.fidelity.true_infidelities, 0.05, atol=1.0e-12)
    np.testing.assert_allclose(
        first.fidelity.estimated_infidelities,
        second.fidelity.estimated_infidelities,
    )
    np.testing.assert_allclose(
        first.fidelity.infidelity_standard_errors,
        second.fidelity.infidelity_standard_errors,
    )
    assert all(estimate.copies_used > 0 for estimate in first.estimates)
    assert all(estimate.physical_copies_by_basis["Z"] == 0 for estimate in first.estimates)


def test_depolarizing_dfe_sweep_rejects_an_empty_angle_list() -> None:
    """Reject a depolarizing DFE sweep without a target angle."""
    with pytest.raises(ValueError, match="nonempty"):
        run_depolarizing_flammia_liu_sweep([])


def test_depolarizing_dfe_sweep_uses_the_exact_comparison_budget() -> None:
    """Consume the requested number of depolarized resource states at every angle."""
    result = run_depolarizing_flammia_liu_sweep(
        [0.01, 0.03],
        error_probability=0.075,
        physical_copy_budget=83,
        seed=75319,
    )

    assert [estimate.copies_used for estimate in result.estimates] == [83, 83]


def test_depolarizing_dfe_sweep_derives_its_budget_from_protocol_shots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow changes to the depolarizing protocol's Bell and Pauli shot counts."""
    monkeypatch.setattr(physical_depolarizing_ver2, "BELL_SHOTS", 20)
    monkeypatch.setattr(physical_depolarizing_ver2, "PAULI_SHOTS_PER_BASIS", 10)

    result = run_depolarizing_flammia_liu_sweep([0.01, 0.03], seed=53197)

    assert [estimate.copies_used for estimate in result.estimates] == [70, 70]


@pytest.mark.parametrize("error_probability", [-0.01, 1.01])
def test_depolarizing_dfe_sweep_rejects_invalid_channel_probabilities(
    error_probability: float,
) -> None:
    """Reject depolarizing probabilities outside the unit interval."""
    with pytest.raises(ValueError, match="0 <= p <= 1"):
        run_depolarizing_flammia_liu_sweep(
            [0.01],
            error_probability=error_probability,
            physical_copy_budget=10,
        )


def test_timestamped_depolarizing_output_directory_uses_the_physical_layout(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create the depolarizing run beneath one physical timestamp directory."""

    class FixedDatetime:
        """Return a fixed timestamp for output-path verification."""

        @classmethod
        def now(cls):
            """Return an object with one deterministic timestamp string."""

            class FixedTime:
                """Provide the timestamp expected by the path assertion."""

                def strftime(self, pattern: str) -> str:
                    """Validate the format and return the fixed timestamp."""
                    assert pattern == "%Y%m%d_%H%M%S"
                    return "20260720_170000"

            return FixedTime()

    monkeypatch.setattr(physical_depolarizing_ver2, "datetime", FixedDatetime)

    output_dir = physical_depolarizing_ver2._timestamped_physical_output_dir(tmp_path)

    assert output_dir == tmp_path / "physical_20260720_170000"
    assert output_dir.is_dir()


def test_depolarizing_ver2_main_prints_and_saves_both_estimators(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save both protocol components and the depolarizing DFE comparison with one log."""
    monkeypatch.setattr(physical_depolarizing_ver2, "THETA_OVER_PI_VALUES", [0.01, 0.03])
    monkeypatch.setattr(physical_depolarizing_ver2, "BELL_SHOTS", 20)
    monkeypatch.setattr(physical_depolarizing_ver2, "PAULI_SHOTS_PER_BASIS", 10)

    returned_output_dir = main(tmp_path)

    output = capsys.readouterr().out
    assert "depolarizing error probability=" in output
    assert "proposed protocol copies per theta=70" in output
    assert "Flammia-Liu copies per theta=70" in output
    assert output.count("physical copies=70") == 2
    assert returned_output_dir == tmp_path
    assert (tmp_path / physical_depolarizing_ver2.OUTPUT_BELL_FILENAME).is_file()
    assert (tmp_path / physical_depolarizing_ver2.OUTPUT_COHERENCE_FILENAME).is_file()
    assert (tmp_path / physical_depolarizing_ver2.OUTPUT_FILENAME).is_file()
    assert (tmp_path / "physical_depolarizing_ver2_run_log.txt").is_file()
    assert "saved Bell plot=" in output
    assert "saved coherence plot=" in output
    assert "saved fidelity plot=" in output
