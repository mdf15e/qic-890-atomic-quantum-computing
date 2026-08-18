import numpy as np
import pytest
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logical import logical_destructive_bell
from src.simulations.logical import logical_rust
from src.simulations.logical.logical_destructive_bell import (
    destructive_logical_bell_estimate_from_counts,
    estimate_destructive_logical_bell,
    measure_destructive_logical_bell,
    measure_logical_x_destructive_decoded,
)


def _apply_logical_pauli(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    basis: str,
) -> None:
    """Apply one logical Pauli representative to the selected patch."""
    circuit = QuantumCircuit(multi.n_qubit())
    offset = multi.patch_offset(patch_idx)
    support = range(0, multi.d**2, multi.d) if basis == "X" else range(multi.d)
    for local_qubit in support:
        if basis == "X":
            circuit.add_X_gate(offset + local_qubit)
        else:
            circuit.add_Z_gate(offset + local_qubit)
    circuit.update_quantum_state(state)


def _prepare_logical_bell_pair(
    *,
    singlet: bool,
) -> tuple[MultiPatchSurfaceCode, QuantumState]:
    """Prepare a noiseless logical Phi-plus or Psi-minus Bell pair."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()
    for patch_idx in (0, 1):
        multi.patch(patch_idx).prepare_logical_zero_by_circuit(
            state,
            p=0.0,
            qubit_offset=multi.patch_offset(patch_idx),
            circuit_n_qubit=multi.n_qubit(),
        )
    if singlet:
        _apply_logical_pauli(multi, state, patch_idx=1, basis="X")
    multi.patch(0).apply_logical_hadamard(
        state,
        p=0.0,
        qubit_offset=multi.patch_offset(0),
        circuit_n_qubit=multi.n_qubit(),
        rotation_direction="clockwise",
    )
    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)
    if singlet:
        _apply_logical_pauli(multi, state, patch_idx=0, basis="Z")
    return multi, state


def _prepare_two_logical_plus_patches() -> tuple[MultiPatchSurfaceCode, QuantumState]:
    """Prepare two independent noiseless logical plus states."""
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


def test_destructive_bell_identifies_noiseless_phi_plus() -> None:
    """Return plus ZZ and XX parities for a noiseless logical Phi-plus state."""
    multi, state = _prepare_logical_bell_pair(singlet=False)

    outcome = measure_destructive_logical_bell(
        multi,
        state,
        operation_error_rate=0.0,
    )

    assert outcome.zz_minus_bit == 0
    assert outcome.xx_minus_bit is None
    assert not outcome.singlet_detected


def test_destructive_bell_skips_x_readout_after_plus_zz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip both destructive logical X measurements when the recorded ZZ parity is plus."""
    multi, state = _prepare_two_logical_plus_patches()
    monkeypatch.setattr(
        logical_destructive_bell,
        "measure_logical_two_patch_parity_once",
        lambda *args, **kwargs: 0,
    )

    def fail_if_called(*args: object, **kwargs: object) -> int:
        """Fail if the destructive logical X readout is reached."""
        raise AssertionError("destructive X readout must be skipped after ZZ=+1")

    monkeypatch.setattr(
        logical_destructive_bell,
        "measure_logical_x_destructive_decoded",
        fail_if_called,
    )

    outcome = measure_destructive_logical_bell(
        multi,
        state,
        operation_error_rate=0.0,
    )

    assert outcome.zz_minus_bit == 0
    assert outcome.xx_minus_bit is None
    assert not outcome.singlet_detected


def test_destructive_bell_identifies_noiseless_psi_minus() -> None:
    """Return minus ZZ and XX parities for a noiseless logical singlet state."""
    for _ in range(20):
        multi, state = _prepare_logical_bell_pair(singlet=True)

        outcome = measure_destructive_logical_bell(
            multi,
            state,
            operation_error_rate=0.0,
        )

        assert outcome.zz_minus_bit == 1
        assert outcome.xx_minus_bit == 1
        assert outcome.singlet_detected


def test_destructive_x_decoder_corrects_one_readout_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Correct one physical X-readout flip before reporting logical X."""
    multi, state = _prepare_two_logical_plus_patches()
    random_values = iter([0.0] + [1.0] * 8)
    monkeypatch.setattr(
        logical_destructive_bell.np.random,
        "random",
        lambda: next(random_values),
    )

    decoded_bit = measure_logical_x_destructive_decoded(
        multi,
        state,
        patch_idx=0,
        readout_error_rate=0.5,
    )

    assert decoded_bit == 0


def test_noiseless_identical_rotation_resources_never_report_singlet() -> None:
    """Return zero singlet counts for identical noiseless rotation resources."""
    estimate = estimate_destructive_logical_bell(
        theta=0.03,
        resource_error_rate=0.0,
        raw_attempts=30,
        operation_error_rate=0.0,
        seed=12345,
        backend="python",
    )

    assert estimate.projection_accepted_count > 0
    assert estimate.bell.singlet_count == 0
    assert estimate.d_hat == pytest.approx(0.0)


@pytest.mark.parametrize("backend", ["rust", "metal"])
def test_fast_destructive_bell_backends_reject_noiseless_singlets(backend: str) -> None:
    """Return no false singlets for noiseless identical resources in each fast backend."""
    available = (
        logical_rust.rust_backend_available()
        if backend == "rust"
        else logical_rust.metal_backend_available()
    )
    if not available:
        pytest.skip(f"{backend} backend is unavailable")

    estimate = estimate_destructive_logical_bell(
        theta=0.03,
        resource_error_rate=0.0,
        raw_attempts=30,
        operation_error_rate=0.0,
        seed=12345,
        backend=backend,
        metal_batch_size=2,
    )

    assert estimate.projection_accepted_count > 0
    assert estimate.bell.singlet_count == 0


def test_destructive_bell_count_builder_rejects_inconsistent_counts() -> None:
    """Reject a singlet count larger than the projection-accepted sample count."""
    with pytest.raises(ValueError, match="inconsistent"):
        destructive_logical_bell_estimate_from_counts(
            raw_attempts=10,
            projection_accepted_count=5,
            singlet_count=6,
        )


def test_destructive_bell_rejects_an_unknown_backend() -> None:
    """Reject an execution backend that the destructive Bell module does not support."""
    with pytest.raises(ValueError, match="backend"):
        estimate_destructive_logical_bell(
            theta=0.03,
            raw_attempts=1,
            backend="unknown",
        )


def test_destructive_bell_count_builder_reports_copy_usage() -> None:
    """Report two resource-state copies for every raw Bell attempt."""
    estimate = destructive_logical_bell_estimate_from_counts(
        raw_attempts=10,
        projection_accepted_count=6,
        singlet_count=1,
    )

    assert estimate.raw_copies_used == 20
    assert estimate.projection_pass_rate == pytest.approx(0.6)
    assert estimate.d_hat == pytest.approx(1.0 / 6.0)


def test_destructive_x_decoder_validates_patch_index() -> None:
    """Reject destructive logical X measurement outside the available patch range."""
    multi, state = _prepare_two_logical_plus_patches()

    with pytest.raises(ValueError, match="patch_idx"):
        measure_logical_x_destructive_decoded(multi, state, patch_idx=2)


def test_destructive_x_decoder_uses_all_nine_readout_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Request one independent readout-noise draw for every data qubit."""
    multi, state = _prepare_two_logical_plus_patches()
    draws = 0

    def record_draw() -> float:
        """Count one simulated physical readout-noise draw."""
        nonlocal draws
        draws += 1
        return 1.0

    monkeypatch.setattr(logical_destructive_bell.np.random, "random", record_draw)

    measure_logical_x_destructive_decoded(
        multi,
        state,
        patch_idx=0,
        readout_error_rate=np.nextafter(1.0, 0.0),
    )

    assert draws == 9
