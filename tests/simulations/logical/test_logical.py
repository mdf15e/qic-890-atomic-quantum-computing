from pathlib import Path
import sys

import numpy as np
import pytest
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise, X, Z

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logical import logical
from src.simulations.logical.logical_bell import logical_bell_estimate_from_counts
from src.simulations.logical.logical_coherence import (
    LogicalPauliEstimate,
    combine_logical_pauli_estimates,
)


class _DummyExecutor:
    def map(self, fn, iterable):
        """Run mapped tasks synchronously for deterministic tests."""
        return [fn(item) for item in iterable]


@pytest.mark.parametrize("theta,path_length", [(0.03, 3), (-0.04, 3), (0.07, 5), (-0.02, 7)])
def test_target_theta_to_physical_alpha_satisfies_tan_power_relation(
    theta: float, path_length: int
) -> None:
    """Verify theta-to-alpha mapping satisfies |tan(alpha)|^d = |tan(theta)|."""
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=path_length)
    lhs = abs(np.tan(alpha)) ** path_length
    rhs = abs(np.tan(theta))
    assert lhs == pytest.approx(rhs, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "theta,path_length,match",
    [
        (np.inf, 3, "finite"),
        (-np.inf, 3, "finite"),
        (np.nan, 3, "finite"),
        (np.pi / 2, 3, "pi/2"),
        (0.1, 0, "positive"),
    ],
)
def test_target_theta_to_physical_alpha_validation(
    theta: float, path_length: int, match: str
) -> None:
    """Verify invalid theta/path_length inputs raise ValueError with expected message."""
    with pytest.raises(ValueError, match=match):
        logical._target_theta_to_physical_alpha(theta, path_length=path_length)


def test_theta_k_preserves_d3_branch_phase_signs() -> None:
    """Verify simulated d=3 branch angles retain the fault-dependent phases."""
    alpha = 0.31
    distance = 3
    target_theta = np.arctan(np.tan(alpha) ** distance)

    actual = [logical._theta_k_from_alpha(alpha, d=distance, k=k) for k in range(4)]
    expected = [
        target_theta,
        -alpha,
        (np.pi / 2) - alpha,
        (-np.pi / 2) + target_theta,
    ]
    assert actual == pytest.approx(expected)


def test_scheduled_rotation_marks_only_data_qubits_active() -> None:
    """Verify scheduled rotations do not allocate or mark ancilla qubits active."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)

    _, active_patch0 = logical._build_logical_rotation_circuit(multi, patch_idx=0, alpha=0.1)
    _, active_patch1 = logical._build_logical_rotation_circuit(multi, patch_idx=1, alpha=0.1)
    all_data = logical._all_data_qubits(multi)

    assert multi.n_qubit() == 2 * (3**2 + 1)
    assert active_patch0 == {0, 1, 2}
    assert active_patch1 == {10, 11, 12}
    assert multi.ancilla_index(0) not in all_data
    assert multi.ancilla_index(1) not in all_data
    assert active_patch0 | active_patch1 <= set(all_data)


def test_finish_time_step_applies_idle_noise_and_qec_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify one coarse time step applies active/idle noise and triggers QEC on schedule."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    schedule = logical.TimeScheduleState()
    noise_calls = []
    qec_steps = []

    def fake_apply_noise(multi, state, active_qubits, active_error_rate, idle_error_rate):
        """Record requested time-step noise parameters without mutating the state."""
        noise_calls.append((set(active_qubits), active_error_rate, idle_error_rate))

    def fake_qec(multi, state, operation_error_rate):
        """Record the schedule tick and operation error used by scheduled QEC."""
        qec_steps.append((schedule.elapsed_steps, operation_error_rate))

    monkeypatch.setattr(logical, "QEC_CYCLE_PERIOD", 2)
    monkeypatch.setattr(logical, "IDLE_ERROR_RATE_FACTOR", 0.25)
    monkeypatch.setattr(logical, "_apply_data_noise_for_time_step", fake_apply_noise)
    monkeypatch.setattr(logical, "_error_correct_all_patches", fake_qec)

    logical._finish_time_step(
        multi=multi,
        state=state,
        schedule=schedule,
        active_qubits={0, 1, 2},
        active_error_rate=0.1,
        base_error_rate=0.2,
    )
    logical._finish_time_step(
        multi=multi,
        state=state,
        schedule=schedule,
        active_qubits={10, 11, 12},
        active_error_rate=0.1,
        base_error_rate=0.2,
    )

    assert schedule.elapsed_steps == 2
    assert noise_calls == [
        ({0, 1, 2}, 0.1, 0.05),
        ({10, 11, 12}, 0.1, 0.05),
    ]
    assert qec_steps == [(2, 0.2)]


def test_logical_path_rotation_step_uses_only_path_z_noise_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify logical-path preparation keeps only the path-Z branch before projection."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    schedule = logical.TimeScheduleState()
    path_qubits = {0, 1, 2, 10, 11, 12}
    z_noise_calls = []

    def fake_path_z_noise(multi, state, path_qubits, z_error_rate, noise_circuit=None):
        """Record path-only Z-noise parameters without mutating the state."""
        z_noise_calls.append((set(path_qubits), z_error_rate, noise_circuit))

    def fake_finish_time_step(*args, **kwargs):
        """Fail if logical-path preparation falls back to generic depolarizing noise."""
        raise AssertionError("logical_path preparation must not use generic time-step noise")

    def fake_qec(multi, state, operation_error_rate):
        """Fail if resource-state preparation runs QEC before code-space projection."""
        raise AssertionError("logical_path preparation must not run QEC before projection")

    monkeypatch.setattr(logical, "PERTURBED_POSITION", "logical_path")
    monkeypatch.setattr(logical, "QEC_CYCLE_PERIOD", 1)
    monkeypatch.setattr(logical, "_apply_logical_path_z_noise_for_time_step", fake_path_z_noise)
    monkeypatch.setattr(logical, "_finish_time_step", fake_finish_time_step)
    monkeypatch.setattr(logical, "_error_correct_all_patches", fake_qec)

    logical._apply_parallel_rotation_time_step(
        multi=multi,
        state=state,
        rotation_circuits=[QuantumCircuit(multi.n_qubit()), QuantumCircuit(multi.n_qubit())],
        active_qubits=path_qubits,
        schedule=schedule,
        resource_error_rate=0.02,
        operation_error_rate=0.0,
    )

    assert z_noise_calls == [(path_qubits, 0.02 / 3.0, None)]
    assert schedule.elapsed_steps == 1


def test_trial_measures_control_x_directly_after_cnot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the decoded ver3 Bell readout immediately after transversal CNOT."""
    received_rates = []

    class FakeBellOutcome:
        """Provide a deterministic decoded Bell result."""

        target_z_postselected = True
        control_x_minus_bit = 1

    def fake_parallel_rotation(*args, **kwargs):
        """Skip rotation dynamics for measurement-routing verification."""

    def fake_project(*args, **kwargs):
        """Accept every resource-state projection."""
        return True

    def fake_cnot(*args, **kwargs):
        """Skip CNOT dynamics for measurement-routing verification."""

    def fake_bell_readout(*args, **kwargs):
        """Record the terminal readout rate and return a decoded result."""
        received_rates.append(kwargs["readout_error_rate"])
        return FakeBellOutcome()

    monkeypatch.setattr(logical, "_apply_parallel_rotation_time_step", fake_parallel_rotation)
    monkeypatch.setattr(logical, "_project_patch_to_code_space", fake_project)
    monkeypatch.setattr(logical, "_apply_terminal_transversal_cnot", fake_cnot)
    monkeypatch.setattr(logical, "measure_logical_bell_ver3_after_cnot", fake_bell_readout)

    state = QuantumState(1)
    prepared_state = QuantumState(1)
    projection_accepted, target_postselected, control_x_minus_bit = (
        logical._run_single_trial_with_context(
            multi=object(),  # type: ignore[arg-type]
            state=state,
            prepared_state=prepared_state,
            rotation_circuit_control=QuantumCircuit(1),
            rotation_circuit_target=QuantumCircuit(1),
            rotation_active_qubits=set(),
            resource_error_rate=0.0,
            operation_error_rate=0.0,
            readout_error_rate=0.012,
        )
    )

    assert projection_accepted
    assert target_postselected
    assert control_x_minus_bit == 1
    assert received_rates == [0.012]


def test_trial_uses_independent_projection_and_readout_error_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep projection and terminal readout noise independent of other circuit noise."""
    received_readout_rates = []
    received_projection_rates = []

    class FakeBellOutcome:
        """Provide a deterministic accepted Bell-readout result."""

        target_z_postselected = True
        control_x_minus_bit = 0

    def fake_parallel_rotation(*args, **kwargs):
        """Skip rotation dynamics for readout-parameter verification."""

    def fake_project(*args, **kwargs):
        """Accept both code-space projections."""
        received_projection_rates.append(kwargs["projection_error_rate"])
        return True

    def fake_cnot(*args, **kwargs):
        """Skip CNOT dynamics for readout-parameter verification."""

    def fake_bell_readout(*args, **kwargs):
        """Record the readout rate passed by the trial implementation."""
        received_readout_rates.append(kwargs["readout_error_rate"])
        return FakeBellOutcome()

    monkeypatch.setattr(logical, "_apply_parallel_rotation_time_step", fake_parallel_rotation)
    monkeypatch.setattr(logical, "_project_patch_to_code_space", fake_project)
    monkeypatch.setattr(logical, "_apply_terminal_transversal_cnot", fake_cnot)
    monkeypatch.setattr(logical, "measure_logical_bell_ver3_after_cnot", fake_bell_readout)

    state = QuantumState(1)
    prepared_state = QuantumState(1)
    logical._run_single_trial_with_context(
        multi=object(),  # type: ignore[arg-type]
        state=state,
        prepared_state=prepared_state,
        rotation_circuit_control=QuantumCircuit(1),
        rotation_circuit_target=QuantumCircuit(1),
        rotation_active_qubits=set(),
        resource_error_rate=0.0,
        operation_error_rate=0.007,
        projection_error_rate=0.019,
        readout_error_rate=0.013,
    )

    assert received_readout_rates == [0.013]
    assert received_projection_rates == [0.019, 0.019]


def test_single_trial_reloads_prepared_state_for_each_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify each chunk trial starts from the cached prepared state, not the previous shot."""
    start_zero_probabilities = []

    def fake_parallel_rotation(*, state, **kwargs):
        """Record the trial start state, then deliberately corrupt it."""
        start_zero_probabilities.append(abs(state.get_vector()[0]) ** 2)
        X(0).update_quantum_state(state)

    def fake_project(*args, **kwargs):
        """Reject after rotation so the test only checks per-trial reset semantics."""
        return False

    monkeypatch.setattr(logical, "_apply_parallel_rotation_time_step", fake_parallel_rotation)
    monkeypatch.setattr(logical, "_project_patch_to_code_space", fake_project)

    state = QuantumState(1)
    state.set_zero_state()
    X(0).update_quantum_state(state)
    prepared_state = QuantumState(1)
    prepared_state.set_zero_state()

    for _ in range(2):
        logical._run_single_trial_with_context(
            multi=object(),  # type: ignore[arg-type]
            state=state,
            prepared_state=prepared_state,
            rotation_circuit_control=QuantumCircuit(1),
            rotation_circuit_target=QuantumCircuit(1),
            rotation_active_qubits=set(),
            resource_error_rate=0.0,
            operation_error_rate=0.0,
        )

    assert start_zero_probabilities == [pytest.approx(1.0), pytest.approx(1.0)]


def test_chunk_worker_reuses_logical_path_z_noise_circuit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a chunk reuses one logical-path Z-noise circuit across its trials."""
    build_calls = []
    received_noise_circuit_ids = []

    def fake_build_noise_circuit(multi, path_qubits, z_error_rate):
        """Record logical-path Z-noise circuit construction and return a reusable circuit."""
        build_calls.append((set(path_qubits), z_error_rate))
        return QuantumCircuit(multi.n_qubit())

    def fake_trial_with_context(**kwargs):
        """Record the cached noise circuit passed into each trial."""
        received_noise_circuit_ids.append(id(kwargs["logical_path_z_noise_circuit"]))
        return False, False, 0

    monkeypatch.setattr(logical, "PERTURBED_POSITION", "logical_path")
    monkeypatch.setattr(logical, "_build_logical_path_z_noise_circuit", fake_build_noise_circuit)
    monkeypatch.setattr(logical, "_run_single_trial_with_context", fake_trial_with_context)

    result = logical._run_chunk_worker((0.03, 0.003, 0.0, 0.0, 0.01, 3))

    assert result == (0, 0, 0)
    assert len(build_calls) == 1
    assert build_calls[0][1] == pytest.approx(0.001)
    assert len(set(received_noise_circuit_ids)) == 1
    assert len(received_noise_circuit_ids) == 3


def test_qec_round_recovers_single_qubit_errors_without_extra_qubits() -> None:
    """Verify a scheduled QEC round uses existing qubits and removes single-qubit syndromes."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()

    for patch_idx in (0, 1):
        patch = multi.patch(patch_idx)
        patch.prepare_logical_plus_by_circuit(
            state,
            p=0.0,
            qubit_offset=multi.patch_offset(patch_idx),
            circuit_n_qubit=multi.n_qubit(),
        )

    X(multi.patch_offset(0) + 4).update_quantum_state(state)
    Z(multi.patch_offset(1) + 4).update_quantum_state(state)

    logical._error_correct_all_patches(multi, state, operation_error_rate=0.0)

    assert multi.n_qubit() == 2 * (3**2 + 1)
    assert logical._project_patch_to_code_space(
        multi, state, patch_idx=0, projection_error_rate=0.0
    )
    assert logical._project_patch_to_code_space(
        multi, state, patch_idx=1, projection_error_rate=0.0
    )


def test_qec_round_skips_decoder_for_zero_syndromes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero-syndrome QEC skips MWPM decode and recovery without changing behavior."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()
    multi.patch(0).prepare_logical_plus_by_circuit(
        state,
        p=0.0,
        qubit_offset=multi.patch_offset(0),
        circuit_n_qubit=multi.n_qubit(),
    )

    def fake_get_matching(*args, **kwargs):
        """Fail if a zero syndrome reaches the decoder path."""
        raise AssertionError("zero syndrome should not invoke MWPM decode")

    def fake_apply_recovery(*args, **kwargs):
        """Fail if a zero syndrome applies a recovery chain."""
        raise AssertionError("zero syndrome should not apply recovery")

    monkeypatch.setattr(logical, "_get_recovery_matching", fake_get_matching)
    monkeypatch.setattr(logical, "_apply_x_recovery", fake_apply_recovery)
    monkeypatch.setattr(logical, "_apply_z_recovery", fake_apply_recovery)

    logical._error_correct_patch(multi, state, patch_idx=0, operation_error_rate=0.0)


def test_run_protocol_raises_if_postselect_target_is_not_z_minus_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the X=-1 benchmark guard enforces Z=-1 postselection setting."""
    monkeypatch.setattr(logical, "POSTSELECT_TARGET_Z_BIT", 0)
    with pytest.raises(ValueError, match="POSTSELECT_TARGET_Z_BIT = 1"):
        logical.run_protocol(theta=0.03, p=0.001, n_iter=100, executor=_DummyExecutor())


def test_run_protocol_returns_nan_probability_when_no_postselected_trials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify conditional X=-1 probability is NaN when no Z=-1 trials are observed."""
    monkeypatch.setattr(logical, "CHUNK_SIZE", 100)
    monkeypatch.setattr(logical, "_run_chunk_worker", lambda args: (6, 0, 0))

    p_x_minus, target_z_rate, projection_rate = logical.run_protocol(
        theta=0.03,
        p=0.001,
        n_iter=250,
        executor=_DummyExecutor(),
        backend="python",
    )

    assert np.isnan(p_x_minus)
    assert target_z_rate == 0.0
    assert projection_rate == pytest.approx(18 / 250)


def test_logical_bell_estimator_converts_existing_protocol_rates_to_joint_probability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Convert the existing conditional Bell benchmark into a projected singlet rate."""
    monkeypatch.setattr(logical, "run_protocol", lambda **kwargs: (0.2, 0.25, 0.5))

    estimate = logical.estimate_logical_bell(
        theta=0.03,
        resource_error_rate=0.01,
        raw_attempts=100,
        backend="python",
    )

    assert estimate.projection_accepted_count == 50
    assert estimate.target_z_postselected_count == 25
    assert estimate.bell.singlet_count == 5
    assert estimate.d_hat == pytest.approx(0.1)


def test_python_logical_pauli_basis_measurement_preserves_ideal_logical_x() -> None:
    """Prepare, project, and measure an ideal theta-zero logical resource state in X."""
    estimate = logical.estimate_logical_pauli_basis(
        theta=0.0,
        resource_error_rate=0.0,
        basis="X",
        raw_attempts=3,
        projection_error_rate=0.0,
        backend="python",
    )

    assert estimate.projection_accepted_count == 3
    assert estimate.minus_count == 0
    assert estimate.mean == pytest.approx(1.0)


def test_code_space_projection_applies_projection_noise_to_syndrome_cnot_gates() -> None:
    """Pass the configured projection error rate to every projection syndrome circuit."""
    requested_error_rates = []

    class FakePatch:
        """Record stabilizer-measurement noise without mutating a quantum state."""

        def measure_stabilizers(self, state, **kwargs):
            """Return an all-zero syndrome after recording its CNOT error rate."""
            requested_error_rates.append(kwargs["p"])
            return {(0,): 0}

    class FakeMulti:
        """Provide the patch addressing required by code-space projection."""

        def patch(self, patch_idx):
            """Return the single fake patch."""
            assert patch_idx == 0
            return FakePatch()

        def ancilla_index(self, patch_idx):
            """Return a valid fake ancilla index."""
            assert patch_idx == 0
            return 9

        def patch_offset(self, patch_idx):
            """Return the first patch offset."""
            assert patch_idx == 0
            return 0

        def n_qubit(self):
            """Return the d=3 patch qubit count."""
            return 10

    assert logical._project_patch_to_code_space(
        FakeMulti(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        patch_idx=0,
        projection_error_rate=0.07,
    )
    assert requested_error_rates == [0.07, 0.07]


def test_rust_pauli_estimator_forwards_operation_and_projection_error_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward distinct operation and projection error rates to the Rust kernel."""
    received_arguments = []

    def fake_chunk_runner(**kwargs):
        """Record the native call and return valid projected counts."""
        received_arguments.append(kwargs)
        return 4, 1

    monkeypatch.setattr(logical, "run_rust_pauli_chunk", fake_chunk_runner)
    estimate = logical.estimate_logical_pauli_basis(
        theta=0.03,
        resource_error_rate=0.05,
        operation_error_rate=0.07,
        projection_error_rate=0.011,
        basis="Y",
        raw_attempts=5,
        backend="rust",
        seed=1234,
    )

    assert received_arguments[0]["resource_error_rate"] == pytest.approx(0.05)
    assert received_arguments[0]["operation_error_rate"] == pytest.approx(0.07)
    assert received_arguments[0]["projection_error_rate"] == pytest.approx(0.011)
    assert received_arguments[0]["readout_error_rate"] == pytest.approx(logical.READOUT_ERROR_RATE)
    assert received_arguments[0]["basis"] == "Y"
    assert estimate.projection_accepted_count == 4
    assert estimate.minus_count == 1


def test_logical_coherence_estimator_collects_all_three_python_pauli_bases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect X, Y, and Z projected counts before reconstructing logical coherence."""
    requested_bases = []

    def fake_pauli_basis(**kwargs):
        """Return deterministic projected counts while recording the requested basis."""
        basis = kwargs["basis"]
        requested_bases.append(basis)
        return LogicalPauliEstimate(
            basis, raw_attempts=20, projection_accepted_count=10, minus_count=2
        )

    monkeypatch.setattr(logical, "estimate_logical_pauli_basis", fake_pauli_basis)

    estimate = logical.estimate_logical_coherence(
        theta=0.2,
        resource_error_rate=0.01,
        raw_attempts_per_basis=20,
    )

    assert requested_bases == ["X", "Y", "Z"]
    assert estimate.raw_copies_used == 60
    assert estimate.accepted_copies_used == 30


def test_logical_state_tomography_uses_one_patch_and_preserves_total_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distribute every tomography copy across one-patch X/Y/Z measurements."""
    calls = []

    def fake_pauli_basis(**kwargs):
        """Record each one-patch request and return deterministic accepted counts."""
        calls.append(kwargs)
        return LogicalPauliEstimate(
            kwargs["basis"],
            raw_attempts=kwargs["raw_attempts"],
            projection_accepted_count=kwargs["raw_attempts"],
            minus_count=0,
        )

    monkeypatch.setattr(logical, "estimate_logical_pauli_basis", fake_pauli_basis)

    estimate = logical.estimate_logical_state_tomography(
        theta=0.03,
        resource_error_rate=0.05,
        operation_error_rate=0.02,
        total_raw_copies=11,
        backend="rust",
        seed=1234,
    )

    assert [call["basis"] for call in calls] == ["X", "Y", "Z"]
    assert [call["raw_attempts"] for call in calls] == [4, 4, 3]
    assert all(call["operation_error_rate"] == 0.02 for call in calls)
    assert all(call["backend"] == "rust" for call in calls)
    assert estimate.raw_copies_used == 11


def test_logical_fidelity_estimator_combines_bell_and_python_pauli_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combine logical Bell statistics with Python logical-Pauli coherence data."""
    bell = logical_bell_estimate_from_counts(
        raw_attempts=100,
        projection_accepted_count=50,
        target_z_postselected_count=25,
        singlet_count=5,
    )
    x = LogicalPauliEstimate("X", 20, 10, 2)
    y = LogicalPauliEstimate("Y", 20, 10, 3)
    z = LogicalPauliEstimate("Z", 20, 10, 4)
    coherence = combine_logical_pauli_estimates(x, y, z, theta=0.2)
    monkeypatch.setattr(logical, "estimate_logical_bell", lambda **kwargs: bell)
    monkeypatch.setattr(logical, "estimate_logical_coherence", lambda **kwargs: coherence)

    estimate = logical.estimate_logical_fidelity(
        theta=0.2,
        resource_error_rate=0.01,
        bell_raw_attempts=100,
        pauli_raw_attempts_per_basis=20,
        bell_backend="python",
    )

    assert estimate.fidelity.s_hat_raw == pytest.approx(
        bell.d_hat + coherence.coherence.coherence_squared_unbiased
    )
    assert estimate.raw_copies_used == 260
    assert estimate.accepted_copies_used == 130


def test_run_protocol_benchmark_matches_aggregated_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_protocol computes Pr(X=-1 | Z=-1) from aggregated counts."""
    monkeypatch.setattr(logical, "CHUNK_SIZE", 100)
    monkeypatch.setattr(logical, "_run_chunk_worker", lambda args: (80, 40, 10))

    theta = 0.03
    p_x_minus, target_z_rate, projection_rate = logical.run_protocol(
        theta=theta,
        p=0.001,
        n_iter=200,
        executor=_DummyExecutor(),
        backend="python",
    )

    expected_p = 20 / 80

    assert p_x_minus == pytest.approx(expected_p)
    assert target_z_rate == pytest.approx(80 / 200)
    assert projection_rate == pytest.approx(160 / 200)


def test_run_protocol_passes_separate_operation_and_projection_error_rates_to_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep resource, operation, projection, and readout error rates separate in chunk tasks."""
    monkeypatch.setattr(logical, "CHUNK_SIZE", 100)
    seen_args = []

    def fake_chunk_worker(args):
        """Record chunk args and return no postselected trials."""
        seen_args.append(args)
        return 10, 0, 0

    monkeypatch.setattr(logical, "_run_chunk_worker", fake_chunk_worker)

    logical.run_protocol(
        theta=0.03,
        p=0.05,
        n_iter=250,
        executor=_DummyExecutor(),
        operation_error_rate=0.0,
        projection_error_rate=0.007,
        backend="python",
    )

    assert seen_args == [
        (0.03, 0.05, 0.0, 0.007, logical.READOUT_ERROR_RATE, 100),
        (0.03, 0.05, 0.0, 0.007, logical.READOUT_ERROR_RATE, 100),
        (0.03, 0.05, 0.0, 0.007, logical.READOUT_ERROR_RATE, 50),
    ]


def test_run_protocol_runs_the_real_noiseless_pipeline_end_to_end() -> None:
    """Verify the unmocked QEC pipeline (prep, CNOT, projection, Bell readout) is self-consistent.

    Unlike the tests above, this does not monkeypatch ``_run_chunk_worker``: every
    stage (logical-state preparation, code-space projection, transversal CNOT, and
    the destructive Bell readout) runs through a real qulacs statevector simulation.
    At theta=0 and with every error rate at 0, both patches stay in the noiseless
    logical |+> state, so the projection always succeeds and the control's
    destructive logical-X readout is deterministic, while the target's logical-Z
    postselection is a genuine 50/50 measurement outcome.
    """
    p_x_minus, target_z_rate, projection_rate = logical.run_protocol(
        theta=0.0,
        p=0.0,
        n_iter=40,
        executor=_DummyExecutor(),
        operation_error_rate=0.0,
        projection_error_rate=0.0,
        backend="python",
        seed=999,
    )

    assert p_x_minus == 0.0
    assert projection_rate == 1.0
    assert 0.25 < target_z_rate < 0.75


def test_logical_fidelity_plot_overlays_state_tomography_with_copy_counts(tmp_path) -> None:
    """Plot proposed and tomography estimates with explicit equal copy counts."""
    theta_values = np.array([0.01, 0.02])
    proposed = {0.0: (np.array([0.01, 0.011]), np.array([0.001, 0.001]))}
    tomography = {0.0: (np.array([0.012, 0.009]), np.array([0.003, 0.003]))}
    output_path = tmp_path / "logical-fidelity-comparison.pdf"

    returned_path = logical._save_multi_rate_sweep_plot(
        theta_values,
        proposed,
        np.array([0.01, 0.01]),
        output_path,
        title="Logical fidelity comparison",
        ylabel="Infidelity",
        comparison_series_by_operation_rate=tomography,
        primary_series_name="Proposed protocol",
        comparison_series_name="State tomography",
        copies_per_primary_point=10_000,
        copies_per_comparison_point=10_000,
    )

    assert returned_path == output_path
    assert output_path.stat().st_size > 0
