import numpy as np
import pytest
from qulacs import QuantumCircuit
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, X, Z

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logical import logical_repeated_bell
from src.simulations.logical.logical_pauli_frame import PauliFrame
from src.simulations.logical.logical_repeated_bell import (
    _consistent_repeated_bit,
    estimate_repeated_logical_bell,
    measure_logical_two_patch_parity_once,
    measure_repeated_logical_bell_parities,
    repeated_logical_bell_estimate_from_counts,
    update_pauli_frame_from_spacetime_qec,
)


def _prepare_logical_phi_plus_pair() -> tuple[MultiPatchSurfaceCode, QuantumState]:
    """Prepare a noiseless logical Phi-plus pair for repeated Bell-parity tests."""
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
    multi.patch(0).apply_logical_hadamard(
        state,
        p=0.0,
        qubit_offset=multi.patch_offset(0),
        circuit_n_qubit=multi.n_qubit(),
        rotation_direction="clockwise",
    )
    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)
    return multi, state


def _apply_logical_x_string(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
) -> None:
    """Apply one logical X representative on the selected patch."""
    circuit = QuantumCircuit(multi.n_qubit())
    offset = multi.patch_offset(patch_idx)
    for local_qubit in range(0, multi.d**2, multi.d):
        circuit.add_X_gate(offset + local_qubit)
    circuit.update_quantum_state(state)


def _apply_logical_z_string(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
) -> None:
    """Apply one logical Z representative on the selected patch."""
    circuit = QuantumCircuit(multi.n_qubit())
    offset = multi.patch_offset(patch_idx)
    for local_qubit in range(multi.d):
        circuit.add_Z_gate(offset + local_qubit)
    circuit.update_quantum_state(state)


def _prepare_logical_psi_minus_pair() -> tuple[MultiPatchSurfaceCode, QuantumState]:
    """Prepare a noiseless logical Psi-minus pair for repeated Bell-parity tests."""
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

    _apply_logical_x_string(multi, state, patch_idx=1)
    multi.patch(0).apply_logical_hadamard(
        state,
        p=0.0,
        qubit_offset=multi.patch_offset(0),
        circuit_n_qubit=multi.n_qubit(),
        rotation_direction="clockwise",
    )
    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)
    _apply_logical_z_string(multi, state, patch_idx=0)
    return multi, state


def test_consistent_repeated_bit_accepts_only_identical_histories() -> None:
    """Accept a repeated parity history only when every round returns the same bit."""
    assert _consistent_repeated_bit([1, 1, 1]) == 1
    assert _consistent_repeated_bit([0, 0]) == 0
    assert _consistent_repeated_bit([1, 0, 1]) is None


def test_consistent_repeated_bit_rejects_an_empty_history() -> None:
    """Reject repeated parity validation when no measurement round was supplied."""
    with pytest.raises(ValueError, match="at least one"):
        _consistent_repeated_bit([])


def test_repeated_bell_rejects_a_negative_qec_cycle_count() -> None:
    """Reject a repeated Bell schedule with a negative number of QEC cycles."""
    multi, state = _prepare_logical_phi_plus_pair()

    with pytest.raises(ValueError, match="qec_cycles_per_parity"):
        measure_repeated_logical_bell_parities(
            multi,
            state,
            qec_cycles_per_parity=-1,
        )


def test_repeated_bell_rejects_a_nonpositive_metal_batch_size() -> None:
    """Reject a Metal batch size that cannot contain any independent shot."""
    with pytest.raises(ValueError, match="metal_batch_size"):
        estimate_repeated_logical_bell(
            theta=0.03,
            raw_attempts=1,
            backend="python",
            metal_batch_size=0,
        )


def test_repeated_bell_parity_measurement_accepts_noiseless_phi_plus() -> None:
    """Measure stable plus logical XX and ZZ parities on a noiseless Phi-plus pair."""
    multi, state = _prepare_logical_phi_plus_pair()

    outcome = measure_repeated_logical_bell_parities(
        multi,
        state,
        parity_rounds=2,
        operation_error_rate=0.0,
    )

    assert outcome.accepted
    assert outcome.xx_minus_bit == 0
    assert outcome.zz_minus_bit == 0
    assert not outcome.singlet_detected


def test_repeated_bell_parity_measurement_accepts_noiseless_psi_minus_every_time() -> None:
    """Measure stable minus logical XX and ZZ parities on a noiseless Psi-minus pair."""
    for _ in range(20):
        multi, state = _prepare_logical_psi_minus_pair()

        outcome = measure_repeated_logical_bell_parities(
            multi,
            state,
            parity_rounds=2,
            qec_cycles_per_parity=0,
            operation_error_rate=0.0,
        )

        assert outcome.accepted
        assert outcome.xx_minus_bit == 1
        assert outcome.zz_minus_bit == 1
        assert outcome.singlet_detected


def test_noiseless_rotation_resource_never_reports_the_singlet_branch() -> None:
    """Sample noiseless identical rotation-resource copies and never see the singlet branch."""
    estimate = estimate_repeated_logical_bell(
        theta=0.03,
        resource_error_rate=0.0,
        raw_attempts=30,
        operation_error_rate=0.0,
        parity_rounds=2,
        qec_cycles_per_parity=0,
        seed=12345,
        backend="python",
    )

    assert estimate.projection_accepted_count > 0
    assert estimate.bell_measurement_accepted_count == estimate.projection_accepted_count
    assert estimate.bell.singlet_count == 0
    assert estimate.d_hat == pytest.approx(0.0)


def test_qec_updates_the_pauli_frame_without_applying_an_x_recovery() -> None:
    """Correct a raw ZZ parity through the frame while leaving the X error in the state."""
    multi, state = _prepare_logical_phi_plus_pair()
    X(multi.patch_offset(0)).update_quantum_state(state)
    frame = PauliFrame.zero(n_patches=multi.n_patches, data_qubits_per_patch=multi.d**2)

    update_pauli_frame_from_spacetime_qec(
        multi,
        state,
        frame,
        qec_cycles=3,
        operation_error_rate=0.0,
    )
    raw_state = QuantumState(multi.n_qubit())
    raw_state.load(state)
    corrected_state = QuantumState(multi.n_qubit())
    corrected_state.load(state)

    raw_bit = measure_logical_two_patch_parity_once(multi, raw_state, "Z")
    corrected_bit = measure_logical_two_patch_parity_once(
        multi,
        corrected_state,
        "Z",
        pauli_frame=frame,
    )

    assert raw_bit == 1
    assert corrected_bit == 0
    assert np.count_nonzero(frame.x) > 0


def test_qec_updates_the_pauli_frame_without_applying_a_z_recovery() -> None:
    """Correct a raw XX parity through the frame while leaving the Z error in the state."""
    multi, state = _prepare_logical_phi_plus_pair()
    Z(multi.patch_offset(0)).update_quantum_state(state)
    frame = PauliFrame.zero(n_patches=multi.n_patches, data_qubits_per_patch=multi.d**2)

    update_pauli_frame_from_spacetime_qec(
        multi,
        state,
        frame,
        qec_cycles=3,
        operation_error_rate=0.0,
    )
    raw_state = QuantumState(multi.n_qubit())
    raw_state.load(state)
    corrected_state = QuantumState(multi.n_qubit())
    corrected_state.load(state)

    raw_bit = measure_logical_two_patch_parity_once(multi, raw_state, "X")
    corrected_bit = measure_logical_two_patch_parity_once(
        multi,
        corrected_state,
        "X",
        pauli_frame=frame,
    )

    assert raw_bit == 1
    assert corrected_bit == 0
    assert np.count_nonzero(frame.z) > 0


def test_spacetime_qec_does_not_add_a_recovery_for_one_syndrome_readout_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Match a transient syndrome flip along time instead of changing the Pauli frame."""
    multi, state = _prepare_logical_phi_plus_pair()
    frame = PauliFrame.zero(n_patches=multi.n_patches, data_qubits_per_patch=multi.d**2)
    original = logical_repeated_bell._apply_syndrome_readout_errors
    as_supports = {tuple(support) for support in multi.patch(0)._get_As_position()}
    as_call_count = 0

    def inject_one_readout_fault(measured_syndrome, readout_error_rate):
        """Flip one As result in the middle QEC round on the first patch."""
        nonlocal as_call_count
        result = original(measured_syndrome, readout_error_rate)
        if set(result) == as_supports:
            if as_call_count == 2:
                first_support = next(iter(result))
                result = dict(result)
                result[first_support] ^= 1
            as_call_count += 1
        return result

    monkeypatch.setattr(
        logical_repeated_bell,
        "_apply_syndrome_readout_errors",
        inject_one_readout_fault,
    )

    update_pauli_frame_from_spacetime_qec(
        multi,
        state,
        frame,
        qec_cycles=3,
        operation_error_rate=0.0,
    )

    assert np.count_nonzero(frame.x) == 0
    assert np.count_nonzero(frame.z) == 0


def test_each_repeated_parity_is_preceded_by_the_requested_qec_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run QEC before every XX and ZZ observation in the repeated Bell sequence."""
    multi, state = _prepare_logical_phi_plus_pair()
    events: list[str] = []

    def fake_qec_cycle(*_args, **kwargs) -> None:
        """Record one decoded syndrome-history block without changing the test state."""
        events.append(f"QEC({kwargs['qec_cycles']})")

    def fake_parity_measurement(_multi, _state, basis, **_kwargs) -> int:
        """Record one logical parity observation and return the plus branch."""
        events.append(basis)
        return 0

    monkeypatch.setattr(
        logical_repeated_bell,
        "update_pauli_frame_from_spacetime_qec",
        fake_qec_cycle,
    )
    monkeypatch.setattr(
        logical_repeated_bell,
        "measure_logical_two_patch_parity_once",
        fake_parity_measurement,
    )

    outcome = measure_repeated_logical_bell_parities(
        multi,
        state,
        parity_rounds=2,
        qec_cycles_per_parity=2,
    )

    assert outcome.accepted
    assert events == [
        "QEC(2)",
        "X",
        "QEC(2)",
        "X",
        "QEC(2)",
        "Z",
        "QEC(2)",
        "Z",
    ]


def test_zero_qec_cycles_runs_only_the_repeated_parity_measurements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip syndrome extraction while retaining every requested parity round."""
    multi, state = _prepare_logical_phi_plus_pair()
    measured_bases: list[str] = []

    def unexpected_qec(*_args, **_kwargs) -> None:
        """Fail if the QEC-disabled schedule attempts syndrome extraction."""
        raise AssertionError("QEC must not run when qec_cycles_per_parity is zero")

    def fake_parity_measurement(_multi, _state, basis, **_kwargs) -> int:
        """Record each parity basis and return a consistent plus outcome."""
        measured_bases.append(basis)
        return 0

    monkeypatch.setattr(
        logical_repeated_bell,
        "update_pauli_frame_from_spacetime_qec",
        unexpected_qec,
    )
    monkeypatch.setattr(
        logical_repeated_bell,
        "measure_logical_two_patch_parity_once",
        fake_parity_measurement,
    )

    outcome = measure_repeated_logical_bell_parities(
        multi,
        state,
        parity_rounds=3,
        qec_cycles_per_parity=0,
    )

    assert outcome.accepted
    assert measured_bases == ["X", "X", "X", "Z", "Z", "Z"]


def test_repeated_logical_bell_estimate_normalizes_by_bell_accepted_shots() -> None:
    """Normalize repeated Bell singlet counts by parity-history accepted measurements."""
    estimate = repeated_logical_bell_estimate_from_counts(
        raw_attempts=100,
        projection_accepted_count=50,
        bell_measurement_accepted_count=40,
        singlet_count=4,
    )

    assert estimate.d_hat == pytest.approx(0.1)
    assert estimate.raw_copies_used == 200
    assert estimate.projection_pass_rate == pytest.approx(0.5)
    assert estimate.bell_measurement_acceptance_rate_given_projection == pytest.approx(0.8)


def test_repeated_logical_bell_estimate_rejects_inconsistent_counts() -> None:
    """Reject repeated Bell aggregate counts that violate the nested postselection order."""
    with pytest.raises(ValueError, match="inconsistent"):
        repeated_logical_bell_estimate_from_counts(
            raw_attempts=100,
            projection_accepted_count=50,
            bell_measurement_accepted_count=40,
            singlet_count=41,
        )


def test_rust_backend_path_uses_accepted_repeated_bell_counts(monkeypatch) -> None:
    """Build a Rust-backed repeated Bell estimate from the kernel's accepted counts."""

    def fake_run_rust_repeated_bell_chunk(**kwargs: object) -> tuple[int, int, int]:
        """Return deterministic nested counts while preserving the wrapper signature."""
        assert kwargs["shots"] == 100
        assert kwargs["parity_rounds"] == 3
        assert kwargs["qec_cycles_per_parity"] == 3
        return 50, 40, 4

    monkeypatch.setattr(
        logical_repeated_bell,
        "run_rust_repeated_bell_chunk",
        fake_run_rust_repeated_bell_chunk,
    )

    estimate = estimate_repeated_logical_bell(
        theta=0.03,
        resource_error_rate=0.005,
        raw_attempts=100,
        operation_error_rate=0.001,
        parity_rounds=3,
        qec_cycles_per_parity=3,
        seed=123,
        backend="rust",
    )

    assert estimate.projection_accepted_count == 50
    assert estimate.bell_measurement_accepted_count == 40
    assert estimate.d_hat == pytest.approx(0.1)


def test_metal_backend_path_uses_accepted_repeated_bell_counts(monkeypatch) -> None:
    """Build a Metal-backed repeated Bell estimate from the kernel's accepted counts."""

    def fake_run_metal_repeated_bell_chunk(**kwargs: object) -> tuple[int, int, int]:
        """Return deterministic nested counts while preserving the wrapper signature."""
        assert kwargs["shots"] == 100
        assert kwargs["parity_rounds"] == 3
        assert kwargs["qec_cycles_per_parity"] == 3
        assert kwargs["batch_size"] == 2
        return 60, 30, 6

    monkeypatch.setattr(
        logical_repeated_bell,
        "run_metal_repeated_bell_chunk",
        fake_run_metal_repeated_bell_chunk,
    )

    estimate = estimate_repeated_logical_bell(
        theta=0.03,
        resource_error_rate=0.005,
        raw_attempts=100,
        operation_error_rate=0.001,
        parity_rounds=3,
        qec_cycles_per_parity=3,
        metal_batch_size=2,
        seed=123,
        backend="metal",
    )

    assert estimate.projection_accepted_count == 60
    assert estimate.bell_measurement_accepted_count == 30
    assert estimate.d_hat == pytest.approx(0.2)
