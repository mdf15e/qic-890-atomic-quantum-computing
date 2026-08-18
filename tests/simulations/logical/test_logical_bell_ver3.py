import numpy as np
import pytest
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logical import logical_bell_ver3
from src.simulations.logical.logical_bell_ver3 import (
    apply_transversal_cnot_and_measure_logical_bell_ver3,
    decode_logical_x_readout,
    decode_logical_z_readout,
    measure_logical_bell_ver3_after_cnot,
    measure_logical_x_destructive_decoded,
    measure_logical_z_destructive_decoded,
)


def _prepare_two_logical_plus_patches() -> tuple[MultiPatchSurfaceCode, QuantumState]:
    """Prepare two noiseless logical plus states for terminal-readout tests."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()
    for patch_idx in (0, 1):
        multi.patch(patch_idx).prepare_logical_plus_by_circuit(
            state,
            p=0.0,
            qubit_offset=multi.patch_offset(patch_idx),
            circuit_n_qubit=multi.n_qubit(),
        )
    return multi, state


@pytest.mark.parametrize("flipped_qubit", range(9))
def test_destructive_z_decoder_corrects_every_single_readout_flip(flipped_qubit: int) -> None:
    """Preserve logical Z after any one physical Z-readout bit is flipped."""
    multi, _ = _prepare_two_logical_plus_patches()
    outcomes = [0] * 9
    outcomes[flipped_qubit] = 1

    assert decode_logical_z_readout(multi.patch(1), outcomes) == 0


@pytest.mark.parametrize("flipped_qubit", range(9))
def test_destructive_x_decoder_corrects_every_single_readout_flip(flipped_qubit: int) -> None:
    """Preserve logical X after any one physical X-readout bit is flipped."""
    multi, _ = _prepare_two_logical_plus_patches()
    outcomes = [0] * 9
    outcomes[flipped_qubit] = 1

    assert decode_logical_x_readout(multi.patch(0), outcomes) == 0


def test_destructive_measurements_draw_one_error_bit_per_physical_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply readout noise independently to all nine physical measurement results."""
    multi, state = _prepare_two_logical_plus_patches()
    requested_sizes: list[int] = []

    def record_random_size(size: int) -> np.ndarray:
        """Record the requested number of random readout-error samples."""
        requested_sizes.append(size)
        return np.ones(size)

    monkeypatch.setattr(logical_bell_ver3.np.random, "random", record_random_size)

    measure_logical_z_destructive_decoded(multi, state, 1, readout_error_rate=0.1)

    assert requested_sizes == [9]


def test_bell_readout_stops_after_decoded_plus_target_z(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip destructive control X readout when decoded target Z is plus."""
    multi, state = _prepare_two_logical_plus_patches()
    monkeypatch.setattr(
        logical_bell_ver3,
        "measure_logical_z_destructive_decoded",
        lambda *args, **kwargs: 0,
    )

    def fail_if_called(*args: object, **kwargs: object) -> int:
        """Fail if control X is measured after target Z rejects the shot."""
        raise AssertionError("control X readout must not be executed")

    monkeypatch.setattr(
        logical_bell_ver3,
        "measure_logical_x_destructive_decoded",
        fail_if_called,
    )

    outcome = measure_logical_bell_ver3_after_cnot(multi, state, readout_error_rate=0.0)

    assert not outcome.target_z_postselected
    assert outcome.control_x_minus_bit is None
    assert not outcome.singlet_detected


def test_bell_readout_uses_decoded_results_on_the_selected_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identify a singlet only from decoded minus results in both measurements."""
    multi, state = _prepare_two_logical_plus_patches()
    monkeypatch.setattr(
        logical_bell_ver3,
        "measure_logical_z_destructive_decoded",
        lambda *args, **kwargs: 1,
    )
    monkeypatch.setattr(
        logical_bell_ver3,
        "measure_logical_x_destructive_decoded",
        lambda *args, **kwargs: 1,
    )

    outcome = measure_logical_bell_ver3_after_cnot(multi, state, readout_error_rate=0.0)

    assert outcome.target_z_postselected
    assert outcome.control_x_minus_bit == 1
    assert outcome.singlet_detected


def test_transversal_cnot_protocol_has_no_false_singlet_without_noise() -> None:
    """Reject the singlet outcome for two identical noiseless logical plus states."""
    for _ in range(20):
        multi, state = _prepare_two_logical_plus_patches()

        outcome = apply_transversal_cnot_and_measure_logical_bell_ver3(
            multi,
            state,
            operation_error_rate=0.0,
            readout_error_rate=0.0,
        )

        assert not outcome.singlet_detected


def test_operation_and_readout_error_rates_are_validated_separately() -> None:
    """Reject invalid circuit and readout error rates through their own interfaces."""
    multi, state = _prepare_two_logical_plus_patches()
    with pytest.raises(ValueError, match="operation_error_rate"):
        apply_transversal_cnot_and_measure_logical_bell_ver3(
            multi,
            state,
            operation_error_rate=-0.1,
            readout_error_rate=0.0,
        )

    multi, state = _prepare_two_logical_plus_patches()
    with pytest.raises(ValueError, match="readout_error_rate"):
        measure_logical_x_destructive_decoded(
            multi,
            state,
            patch_idx=0,
            readout_error_rate=1.1,
        )
