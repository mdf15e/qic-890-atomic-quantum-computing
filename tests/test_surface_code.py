import random

import pytest
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, X

from src.models.surface_code import SurfaceCode


DISTANCE = 3
RANDOM_SEED = 20260428
RANDOM_SINGLE_TRIALS = 24
RANDOM_DOUBLE_TRIALS = 24


@pytest.fixture
def surface_code() -> SurfaceCode:
    return SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)


def _logical_z_parity_from_error_qubits(error_qubits: list[int], distance: int) -> int:
    top_row = set(range(distance))
    parity = 0
    for q in error_qubits:
        if q in top_row:
            parity ^= 1
    return parity


def _logical_x_parity_from_error_qubits(error_qubits: list[int], distance: int) -> int:
    left_column = set(range(0, distance**2, distance))
    parity = 0
    for q in error_qubits:
        if q in left_column:
            parity ^= 1
    return parity


def _make_state_with_x_errors(surface_code: SurfaceCode, error_qubits: list[int]) -> QuantumState:
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()
    for q in error_qubits:
        X(q).update_quantum_state(state)
    return state


def _run_prepare_logical_zero(surface_code: SurfaceCode, state: QuantumState, ancilla_idx: int) -> None:
    if hasattr(surface_code, "prepare_logical_zero_by_syndrome_measurement"):
        surface_code.prepare_logical_zero_by_syndrome_measurement(state, ancilla_idx, p=0.0)
        return
    if hasattr(surface_code, "prepare_logical_zero_by_circuit"):
        surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
        return
    raise AttributeError("No logical-zero preparation method found on SurfaceCode")


def test_surface_code_basic_properties(surface_code: SurfaceCode) -> None:
    """コード距離3で time-shift trick により qubit 数が d^2+1 になっていることを確認する。"""
    assert surface_code.n_qubit() == DISTANCE**2 + 1
    assert len(surface_code._get_As_position()) == 4
    assert len(surface_code._get_Bp_position()) == 4


def test_as_positions_for_d3_match_expected_layout(surface_code: SurfaceCode) -> None:
    """コード距離3におけるAsスタビライザーの配置インデックスが期待値と一致することを確認する。"""
    expected_as = [
        [1, 2, 4, 5],
        [0, 3],
        [3, 4, 6, 7],
        [5, 8],
    ]
    assert surface_code._get_As_position() == expected_as


def test_bp_positions_for_d3_match_expected_layout(surface_code: SurfaceCode) -> None:
    """コード距離3におけるBpスタビライザーの配置インデックスが期待値と一致することを確認する。"""
    expected_bp = [
        [0, 1, 3, 4],
        [4, 5, 7, 8],
        [6, 7],
        [1, 2],
    ]
    assert surface_code._get_Bp_position() == expected_bp


def test_d5_qubit_reduction_is_26() -> None:
    """コード距離5で必要qubit数が49ではなく26に削減されることを確認する。"""
    sc5 = SurfaceCode(d=5, noise_model=DepolarizingNoise)
    assert sc5.n_qubit() == 26


def test_stabilizer_position_counts_and_sizes_for_d5() -> None:
    """コード距離5でAs/Bpの個数と各スタビライザーのサイズが妥当であることを確認する。"""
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
    """コード距離5の回路準備で代表qubitの配置が補助資料S5のパターンと一致することを確認する。"""
    sc5 = SurfaceCode(d=5, noise_model=DepolarizingNoise)
    reps = sc5._choose_circuit_representative_qubits()
    rep_coords = {(q // 5, q % 5) for q in reps}
    expected_coords = {
        (0, 0), (0, 1), (0, 3), (0, 4),
        (1, 1), (1, 4),
        (2, 0), (2, 3),
        (3, 1), (3, 4),
        (4, 0), (4, 3),
    }
    assert rep_coords == expected_coords


def test_circuit_representative_qubits_are_unique_for_odd_distances() -> None:
    """奇数コード距離では代表qubitが重複せずBp数と同数選ばれることを確認する。"""
    for d in (3, 5, 7):
        sc = SurfaceCode(d=d, noise_model=DepolarizingNoise)
        reps = sc._choose_circuit_representative_qubits()
        assert len(reps) == len(sc._get_Bp_position())
        assert len(set(reps)) == len(reps)


def test_measure_stabilizers_as_matches_expected_parity(surface_code: SurfaceCode) -> None:
    """単一Xエラーに対するAsシンドローム測定結果が期待パリティと一致することを確認する。"""
    state = _make_state_with_x_errors(surface_code, [1])
    as_positions = surface_code._get_As_position()

    expected = {}
    for pos in as_positions:
        expected[tuple(pos)] = 1 if 1 in pos else 0

    measured = surface_code.measure_stabilizers(state, "As", ancilla_idx=DISTANCE**2, reg_offset=0, p=0.0)
    assert measured == expected


def test_prepare_logical_zero_resets_reused_ancilla(surface_code: SurfaceCode) -> None:
    """準備時に使い回したancillaが最後に|0>へリセットされることを確認する。"""
    ancilla_idx = DISTANCE**2
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    _run_prepare_logical_zero(surface_code, state, ancilla_idx)

    ancilla_ones = 0
    n_samples = 200
    for _ in range(n_samples):
        ancilla_ones += (state.sampling(1)[0] >> ancilla_idx) & 1
    assert ancilla_ones == 0


def test_prepare_logical_zero_by_circuit_runs_and_returns_zero_prep_syndrome(surface_code: SurfaceCode) -> None:
    """回路型の論理0準備が実行でき、準備時シンドローム辞書を0埋めで返すことを確認する。"""
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()
    prep_bp = surface_code.prepare_logical_zero_by_circuit(state, p=0.0)

    expected_keys = {tuple(bp) for bp in surface_code._get_Bp_position()}
    assert set(prep_bp.keys()) == expected_keys
    assert all(val == 0 for val in prep_bp.values())


def test_prepare_logical_zero_by_circuit_rejects_even_distance() -> None:
    """回路型準備が偶数コード距離では未対応としてValueErrorを送出することを確認する。"""
    sc4 = SurfaceCode(d=4, noise_model=DepolarizingNoise)
    state = QuantumState(sc4.n_qubit())
    state.set_zero_state()
    with pytest.raises(ValueError, match="odd code distance"):
        sc4.prepare_logical_zero_by_circuit(state, p=0.0)


def test_decode_x_error_no_error(surface_code: SurfaceCode) -> None:
    """Asシンドロームが全0のときにMWPM予測が論理フリップなし（0）を返すことを確認する。"""
    as_syndrome = {tuple(pos): 0 for pos in surface_code._get_As_position()}
    assert surface_code.decode_x_error(as_syndrome) == 0


def test_decode_random_single_x_errors_match_logical_parity(surface_code: SurfaceCode) -> None:
    """乱数で選んだ単一物理XエラーでMWPM予測が実際の論理Zパリティと一致することを確認する。"""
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
    """乱数で選んだ2量子ビットXエラーでもMWPM復号結果が0/1で返ることを確認する。"""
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
    """乱数で選んだ単一物理ZエラーでMWPM予測が実際の論理Xパリティと一致することを確認する。"""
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
    """長い物理XエラーチェンではMWPM後に論理エラーが残り得ることを確認する。"""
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
