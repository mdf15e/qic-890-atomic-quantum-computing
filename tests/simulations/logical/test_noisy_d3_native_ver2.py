import pytest

from src.models.surface_code_native_ver2 import NativeGateErrorRates
from src.simulations.logical import logical_rust, noisy_d3_native_ver2


def test_native_error_rates_are_uniform() -> None:
    """Verify plotted scalar p is applied to every native gate error rate."""
    error_rates = noisy_d3_native_ver2._native_error_rates(0.001)

    assert error_rates == NativeGateErrorRates(
        global_xy=0.001,
        local_z=0.001,
        local_cz=0.001,
    )


def test_calculate_pl_passes_native_ver2_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify noisy_d3_native_ver2 delegates one point to the Rust native-ver2 chunk."""
    calls = []

    def fake_run_native_ver2_d3_chunk(
        theta: float,
        global_xy_error_rate: float,
        local_z_error_rate: float,
        local_cz_error_rate: float,
        shots: int,
        seed: int,
        corrected: bool,
    ) -> tuple[int, int]:
        """Record the Rust-wrapper arguments and return fixed counts."""
        calls.append(
            (
                theta,
                global_xy_error_rate,
                local_z_error_rate,
                local_cz_error_rate,
                shots,
                seed,
                corrected,
            )
        )
        return 8, 2

    monkeypatch.setattr(
        noisy_d3_native_ver2.logical_rust,
        "run_native_ver2_d3_chunk",
        fake_run_native_ver2_d3_chunk,
    )

    point = noisy_d3_native_ver2.calculate_pL(
        theta_over_pi=0.25,
        p=0.003,
        n_iterations=11,
        case_type="Corrected",
        seed=2468,
    )

    assert point.probability == pytest.approx(0.25)
    assert point.valid_samples == 8
    assert point.logical_errors == 2
    assert calls == [
        (
            pytest.approx(0.25 * noisy_d3_native_ver2.np.pi),
            0.003,
            0.003,
            0.003,
            11,
            2468,
            True,
        )
    ]


@pytest.mark.skipif(
    not logical_rust.rust_backend_available(),
    reason="Rust logical PoC extension is not built.",
)
def test_calculate_pl_noiseless_corrected_has_no_logical_error() -> None:
    """Verify a noiseless corrected native-ver2 d=3 point runs through Rust CPU."""
    point = noisy_d3_native_ver2.calculate_pL(
        theta_over_pi=0.0,
        p=0.0,
        n_iterations=10,
        case_type="Corrected",
        seed=1234,
    )

    assert point.valid_samples == 10
    assert point.logical_errors == 0
    assert point.probability == 0.0
