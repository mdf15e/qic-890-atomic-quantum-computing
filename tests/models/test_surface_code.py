import random

import pytest
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, X

from src.models.surface_code import MultiPatchSurfaceCode, SurfaceCode


DISTANCE = 3
RANDOM_SEED = 20260428
RANDOM_SINGLE_TRIALS = 24
RANDOM_DOUBLE_TRIALS = 24


@pytest.fixture
def surface_code() -> SurfaceCode:
    """Return a distance-3 SurfaceCode fixture."""
    return SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)


def _logical_z_parity_from_error_qubits(error_qubits: list[int], distance: int) -> int:
    """Return whether X errors cross the default logical-Z path."""
    top_row = set(range(distance))
    parity = 0
    for q in error_qubits:
        if q in top_row:
            parity ^= 1
    return parity


def _logical_x_parity_from_error_qubits(error_qubits: list[int], distance: int) -> int:
    """Return whether Z errors cross the default logical-X path."""
    left_column = set(range(0, distance**2, distance))
    parity = 0
    for q in error_qubits:
        if q in left_column:
            parity ^= 1
    return parity


def _make_state_with_x_errors(surface_code: SurfaceCode, error_qubits: list[int]) -> QuantumState:
    """Create a zero state with X errors applied to selected data qubits."""
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()
    for q in error_qubits:
        X(q).update_quantum_state(state)
    return state


def _run_prepare_logical_zero(
    surface_code: SurfaceCode, state: QuantumState, ancilla_idx: int
) -> None:
    """Prepare logical zero using whichever preparation method the implementation exposes."""
    if hasattr(surface_code, "prepare_logical_zero_by_syndrome_measurement"):
        surface_code.prepare_logical_zero_by_syndrome_measurement(state, ancilla_idx, p=0.0)
        return
    if hasattr(surface_code, "prepare_logical_zero_by_circuit"):
        surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
        return
    raise AttributeError("No logical-zero preparation method found on SurfaceCode")


def test_surface_code_basic_properties(surface_code: SurfaceCode) -> None:
    """Verify that distance-3 uses d^2+1 qubits with the time-shift trick."""
    assert surface_code.n_qubit() == DISTANCE**2 + 1
    assert len(surface_code._get_As_position()) == 4
    assert len(surface_code._get_Bp_position()) == 4


def test_as_positions_for_d3_match_expected_layout(surface_code: SurfaceCode) -> None:
    """Verify As stabilizer indices for distance-3 match the expected layout."""
    expected_as = [
        [1, 2, 4, 5],
        [0, 3],
        [3, 4, 6, 7],
        [5, 8],
    ]
    assert surface_code._get_As_position() == expected_as


def test_bp_positions_for_d3_match_expected_layout(surface_code: SurfaceCode) -> None:
    """Verify Bp stabilizer indices for distance-3 match the expected layout."""
    expected_bp = [
        [0, 1, 3, 4],
        [4, 5, 7, 8],
        [6, 7],
        [1, 2],
    ]
    assert surface_code._get_Bp_position() == expected_bp


def test_d5_qubit_reduction_is_26() -> None:
    """Verify distance-5 reduces qubit count from 49 to 26."""
    sc5 = SurfaceCode(d=5, noise_model=DepolarizingNoise)
    assert sc5.n_qubit() == 26


def test_stabilizer_position_counts_and_sizes_for_d5() -> None:
    """Verify As/Bp counts and stabilizer sizes are valid for distance-5."""
    distance = 5
    sc5 = SurfaceCode(d=distance, noise_model=DepolarizingNoise)
    as_positions = sc5._get_As_position()
    bp_positions = sc5._get_Bp_position()

    expected_count = (distance**2 - 1) // 2
    assert len(as_positions) == expected_count
    assert len(bp_positions) == expected_count
    assert all(len(pos) in (2, 4) for pos in as_positions)
    assert all(len(pos) in (2, 4) for pos in bp_positions)


def test_circuit_representative_qubits_match_s5_pattern_for_d5() -> None:
    """Verify representative qubit placement for distance-5 matches the S5 pattern."""
    sc5 = SurfaceCode(d=5, noise_model=DepolarizingNoise)
    reps = sc5._choose_circuit_representative_qubits()
    rep_coords = {(q // 5, q % 5) for q in reps}
    expected_coords = {
        (0, 0),
        (0, 1),
        (0, 3),
        (0, 4),
        (1, 1),
        (1, 4),
        (2, 0),
        (2, 3),
        (3, 1),
        (3, 4),
        (4, 0),
        (4, 3),
    }
    assert rep_coords == expected_coords


def test_circuit_representative_qubits_are_unique_for_odd_distances() -> None:
    """Verify representative qubits are unique and match Bp count for odd distances."""
    for d in (3, 5, 7):
        sc = SurfaceCode(d=d, noise_model=DepolarizingNoise)
        reps = sc._choose_circuit_representative_qubits()
        assert len(reps) == len(sc._get_Bp_position())
        assert len(set(reps)) == len(reps)


def test_measure_stabilizers_as_matches_expected_parity(surface_code: SurfaceCode) -> None:
    """Verify As syndrome parity for a single X error matches expectation."""
    state = _make_state_with_x_errors(surface_code, [1])
    as_positions = surface_code._get_As_position()

    expected = {}
    for pos in as_positions:
        expected[tuple(pos)] = 1 if 1 in pos else 0

    measured = surface_code.measure_stabilizers(
        state, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0
    )
    assert measured == expected


def test_measure_stabilizers_reuses_cached_circuits_without_changing_syndrome() -> None:
    """Verify cached stabilizer measurement circuits preserve deterministic syndrome results."""
    cached_sc = SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)
    fresh_sc = SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)
    expected_state = _make_state_with_x_errors(fresh_sc, [1])
    cached_state_first = _make_state_with_x_errors(cached_sc, [1])
    cached_state_second = _make_state_with_x_errors(cached_sc, [1])

    expected = fresh_sc.measure_stabilizers(
        expected_state, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0
    )
    first = cached_sc.measure_stabilizers(
        cached_state_first, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0
    )
    cache_size_after_first = len(cached_sc._stabilizer_measurement_circuit_cache)
    second = cached_sc.measure_stabilizers(
        cached_state_second, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0
    )

    assert first == expected
    assert second == expected
    assert cache_size_after_first == 1
    assert len(cached_sc._stabilizer_measurement_circuit_cache) == cache_size_after_first


def test_destructive_logical_measurement_reuses_cached_circuit_without_changing_result() -> None:
    """Verify cached all-data destructive measurement circuits preserve deterministic results."""
    surface_code = SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)
    first_state = QuantumState(surface_code.n_qubit())
    second_state = QuantumState(surface_code.n_qubit())
    first_state.set_zero_state()
    second_state.set_zero_state()

    first_parity, first_syndrome = surface_code.measure_logical_z_destructive(
        first_state, reg_offset=32
    )
    cache_size_after_first = len(surface_code._destructive_measurement_circuit_cache)
    second_parity, second_syndrome = surface_code.measure_logical_z_destructive(
        second_state, reg_offset=32
    )

    assert first_parity == 0
    assert second_parity == first_parity
    assert second_syndrome == first_syndrome
    assert cache_size_after_first == 1
    assert len(surface_code._destructive_measurement_circuit_cache) == cache_size_after_first


def test_parity_only_destructive_measurements_match_full_measurements() -> None:
    """Verify parity-only destructive measurements preserve the raw logical parity."""
    surface_code = SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)
    z_full_state = QuantumState(surface_code.n_qubit())
    z_fast_state = QuantumState(surface_code.n_qubit())
    x_full_state = QuantumState(surface_code.n_qubit())
    x_fast_state = QuantumState(surface_code.n_qubit())
    for state in (z_full_state, z_fast_state, x_full_state, x_fast_state):
        state.set_zero_state()

    z_full_parity, _ = surface_code.measure_logical_z_destructive(z_full_state, reg_offset=16)
    z_fast_parity = surface_code.measure_logical_z_parity_destructive(z_fast_state, reg_offset=16)
    surface_code.prepare_logical_plus_by_circuit(x_full_state, p=0.0)
    surface_code.prepare_logical_plus_by_circuit(x_fast_state, p=0.0)
    x_full_parity, _ = surface_code.measure_logical_x_destructive(x_full_state, reg_offset=32)
    x_fast_parity = surface_code.measure_logical_x_parity_destructive(x_fast_state, reg_offset=32)

    assert z_fast_parity == z_full_parity
    assert x_fast_parity == x_full_parity


def test_prepare_logical_zero_resets_reused_ancilla(surface_code: SurfaceCode) -> None:
    """Verify reused ancilla is reset to |0> after logical-zero preparation."""
    ancilla_idx = DISTANCE**2
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    _run_prepare_logical_zero(surface_code, state, ancilla_idx)

    ancilla_ones = 0
    n_samples = 200
    for _ in range(n_samples):
        ancilla_ones += (state.sampling(1)[0] >> ancilla_idx) & 1
    assert ancilla_ones == 0


def test_prepare_logical_zero_by_circuit_runs_and_returns_zero_prep_syndrome(
    surface_code: SurfaceCode,
) -> None:
    """Verify logical-zero circuit preparation returns zero prep syndrome and deterministic logical-Z +1."""
    n_trials = 32
    expected_keys = {tuple(bp) for bp in surface_code._get_Bp_position()}

    for _ in range(n_trials):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        prep_bp = surface_code.prepare_logical_zero_by_circuit(state, p=0.0)

        assert set(prep_bp.keys()) == expected_keys
        assert all(val == 0 for val in prep_bp.values())

        # Parity bit 0 corresponds to logical-Z eigenvalue +1.
        logical_z_parity, _ = surface_code.measure_logical_z_destructive(state, reg_offset=32)
        assert logical_z_parity == 0


def test_prepare_logical_plus_by_circuit_has_deterministic_logical_x_plus(
    surface_code: SurfaceCode,
) -> None:
    """Verify circuit-based logical-plus preparation gives deterministic logical-X eigenvalue +1."""
    n_trials = 32
    for _ in range(n_trials):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        surface_code.prepare_logical_plus_by_circuit(state, p=0.0)

        logical_x_parity, _ = surface_code.measure_logical_x_destructive(state, reg_offset=64)
        assert logical_x_parity == 0


def test_prepare_logical_zero_by_circuit_rejects_even_distance() -> None:
    """Verify circuit-based preparation raises ValueError for even code distance."""
    sc4 = SurfaceCode(d=4, noise_model=DepolarizingNoise)
    state = QuantumState(sc4.n_qubit())
    state.set_zero_state()
    with pytest.raises(ValueError, match="odd code distance"):
        sc4.prepare_logical_zero_by_circuit(state, p=0.0)


def test_prepare_logical_plus_by_circuit_rejects_even_distance() -> None:
    """Verify circuit-based logical-plus preparation raises ValueError for even code distance."""
    sc4 = SurfaceCode(d=4, noise_model=DepolarizingNoise)
    state = QuantumState(sc4.n_qubit())
    state.set_zero_state()
    with pytest.raises(ValueError, match="odd code distance"):
        sc4.prepare_logical_plus_by_circuit(state, p=0.0)


def test_apply_logical_hadamard_clockwise_maps_zero_to_plus(surface_code: SurfaceCode) -> None:
    """Verify clockwise logical H maps |0_L> to |+_L>: logical-X eigenvalue is deterministically +1."""
    n_trials = 32
    for _ in range(n_trials):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
        surface_code.apply_logical_hadamard(state, p=0.0, rotation_direction="clockwise")

        logical_x_parity, _ = surface_code.measure_logical_x_destructive(state, reg_offset=32)
        assert logical_x_parity == 0


def test_apply_logical_hadamard_counterclockwise_maps_zero_to_plus(
    surface_code: SurfaceCode,
) -> None:
    """Verify counterclockwise logical H maps |0_L> to |+_L>: logical-X eigenvalue is deterministically +1."""
    n_trials = 32
    for _ in range(n_trials):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
        surface_code.apply_logical_hadamard(state, p=0.0, rotation_direction="counterclockwise")

        logical_x_parity, _ = surface_code.measure_logical_x_destructive(state, reg_offset=32)
        assert logical_x_parity == 0


def test_decode_x_error_no_error(surface_code: SurfaceCode) -> None:
    """Verify MWPM predicts no logical flip when As syndrome is all zeros."""
    as_syndrome = {tuple(pos): 0 for pos in surface_code._get_As_position()}
    assert surface_code.decode_x_error(as_syndrome) == 0


def test_decode_random_single_x_errors_match_logical_parity(surface_code: SurfaceCode) -> None:
    """Verify MWPM prediction matches logical-Z parity for random single X errors."""
    rng = random.Random(RANDOM_SEED)
    for _ in range(RANDOM_SINGLE_TRIALS):
        error_qubit = rng.randrange(DISTANCE**2)
        state = _make_state_with_x_errors(surface_code, [error_qubit])
        as_syndrome = surface_code.measure_stabilizers(
            state, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0
        )

        actual_flip = _logical_z_parity_from_error_qubits([error_qubit], DISTANCE)
        predicted_flip = surface_code.decode_x_error(as_syndrome)
        assert predicted_flip == actual_flip


def test_decode_random_double_x_errors_returns_binary(surface_code: SurfaceCode) -> None:
    """Verify MWPM decode result is binary for random double X errors."""
    rng = random.Random(RANDOM_SEED + 1)
    for _ in range(RANDOM_DOUBLE_TRIALS):
        error_qubits = rng.sample(range(DISTANCE**2), 2)
        state = _make_state_with_x_errors(surface_code, error_qubits)
        as_syndrome = surface_code.measure_stabilizers(
            state, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0
        )

        predicted_flip = surface_code.decode_x_error(as_syndrome)
        assert predicted_flip in (0, 1)


def test_decode_random_single_z_errors_match_logical_parity(surface_code: SurfaceCode) -> None:
    """Verify MWPM prediction matches logical-X parity for random single Z errors."""
    rng = random.Random(RANDOM_SEED + 2)
    bp_positions = surface_code._get_Bp_position()
    for _ in range(RANDOM_SINGLE_TRIALS):
        error_qubit = rng.randrange(DISTANCE**2)
        # 単一Z誤りが反転させるXスタビライザー集合を理論的に構成
        bp_syndrome = {tuple(pos): (1 if error_qubit in pos else 0) for pos in bp_positions}

        actual_flip = _logical_x_parity_from_error_qubits([error_qubit], DISTANCE)
        predicted_flip = surface_code.decode_z_error(bp_syndrome)
        assert predicted_flip == actual_flip


def test_long_x_error_chain_can_cause_logical_error_after_mwpm() -> None:
    """Verify a long physical X-error chain can leave a logical error after MWPM."""
    distance = 5
    sc = SurfaceCode(d=distance, noise_model=DepolarizingNoise)
    ancilla_idx = distance**2

    # d=5 で長さ3のチェーン（訂正可能限界 (d-1)/2=2 を超える）
    error_chain = [6, 15, 21]
    state = _make_state_with_x_errors(sc, error_chain)
    as_syndrome = sc.measure_stabilizers(state, "As", ancilla_idx=ancilla_idx, reg_offset=0, p=0.0)

    actual_flip = _logical_z_parity_from_error_qubits(error_chain, distance)
    predicted_flip = sc.decode_x_error(as_syndrome)

    assert len(error_chain) > (distance - 1) // 2
    assert (actual_flip ^ predicted_flip) == 1


def test_two_patch_surface_code_basic_properties() -> None:
    """Verify two-patch mode places two SurfaceCode patches in one shared state space."""
    d = 3
    two_patch = MultiPatchSurfaceCode(d=d, noise_model=DepolarizingNoise, n_patches=2)
    patch_n = d**2 + 1

    assert two_patch.n_qubit() == 2 * patch_n
    assert two_patch.patch_offset(0) == 0
    assert two_patch.patch_offset(1) == patch_n
    assert two_patch.ancilla_index(0) == d**2
    assert two_patch.ancilla_index(1) == patch_n + d**2


def test_single_patch_surface_code_supports_single_copy_protocols() -> None:
    """Provide one patch without allocating an unused second logical copy."""
    single_patch = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=1)

    assert single_patch.n_patches == 1
    assert single_patch.n_qubit() == 3**2 + 1
    assert single_patch.patch_offset(0) == 0


def test_two_patch_transversal_cnot_maps_control_x_to_target_x() -> None:
    """Verify transversal CNOT propagates control-side X to the corresponding target qubit."""
    d = 3
    two_patch = MultiPatchSurfaceCode(d=d, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(two_patch.n_qubit())
    state.set_zero_state()

    local_idx = 0
    control_idx = two_patch.patch_offset(0) + local_idx
    target_idx = two_patch.patch_offset(1) + local_idx
    X(control_idx).update_quantum_state(state)

    two_patch.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)

    sample = state.sampling(1)[0]
    control_bit = (sample >> control_idx) & 1
    target_bit = (sample >> target_idx) & 1
    assert control_bit == 1
    assert target_bit == 1


def test_transversal_cnot_reuses_cached_circuit_without_changing_noiseless_result() -> None:
    """Verify cached transversal-CNOT circuits preserve noiseless propagation."""
    d = 3
    two_patch = MultiPatchSurfaceCode(d=d, noise_model=DepolarizingNoise, n_patches=2)
    local_idx = 0
    control_idx = two_patch.patch_offset(0) + local_idx
    target_idx = two_patch.patch_offset(1) + local_idx
    observed_target_bits = []

    for _ in range(2):
        state = QuantumState(two_patch.n_qubit())
        state.set_zero_state()
        X(control_idx).update_quantum_state(state)
        two_patch.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)
        sample = state.sampling(1)[0]
        observed_target_bits.append((sample >> target_idx) & 1)

    assert observed_target_bits == [1, 1]
    assert len(two_patch._cnot_cache) == 1
    assert (0, 1, 0.0) in two_patch._cnot_cache


def test_surface_code_measure_logical_z_supports_qubit_offset() -> None:
    """Verify logical-Z measurement works with a patch offset in a shared state."""
    d = 3
    multi = MultiPatchSurfaceCode(d=d, noise_model=DepolarizingNoise, n_patches=3)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()

    middle_patch = 1
    offset = multi.patch_offset(middle_patch)
    X(offset).update_quantum_state(state)

    patch = multi.patch(middle_patch)
    measured = patch.measure_logical_z(state, qubit_offset=offset)
    assert measured == 1
