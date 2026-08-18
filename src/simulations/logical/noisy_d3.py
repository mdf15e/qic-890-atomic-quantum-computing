import matplotlib.pyplot as plt
import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, RX
from src.models.surface_code import SurfaceCode

# ==========================================
# グローバル設定
# ==========================================
DISTANCE: int = 5
ITERATION: int = 10
PERTURBED_POSITION: str = "logical_path"  # "logical_path" or "entire_system"
STATE_PREPARATION_TYPE: str = "circuit"  # "measurement" (syndrome-based) or "circuit"


def perturbations(state: QuantumState, theta: float, p: float = 0.0) -> None:
    """全データ量子ビットへ transversal な X 回転を適用"""
    # 論文の e^{i theta X} は Qulacs の RX(-2*theta) に相当
    targets = (
        range(DISTANCE**2)
        if PERTURBED_POSITION == "entire_system"
        else range(0, DISTANCE**2, DISTANCE)
    )
    for q_idx in targets:
        gate = RX(q_idx, -2 * theta)
        gate.update_quantum_state(state)
        if p > 0:
            DepolarizingNoise(q_idx, p).update_quantum_state(state)


def evaluate_logical_error(
    sc: SurfaceCode,
    state: QuantumState,
    case_type: str,
    p: float,
    ancilla_idx: int,
    prep_bp: dict[tuple[int, ...], int],
) -> tuple[bool, bool]:
    """サンプルの有効性（後選択）と論理エラーの有無を判定"""

    # 1. 摂動後の最終シンドローム測定を実行（1 ancillaを逐次再利用）
    final_bp = sc.measure_stabilizers(state, "Bp", ancilla_idx, 0, p)
    final_as = sc.measure_stabilizers(state, "As", ancilla_idx, 0, p)

    # 2. 実際の論理パリティを取得
    actual_flip = sc.measure_logical_z(state)

    if case_type == "Projected":
        # 全フェーズのスタビライザーが +1 (0) の場合のみ採用
        if (
            all(v == 0 for v in prep_bp.values())
            and all(v == 0 for v in final_bp.values())
            and all(v == 0 for v in final_as.values())
        ):
            return True, (actual_flip == 1)
        return False, False

    elif case_type == "Corrected":
        # Corrected では postselection を行わず、全サンプルをMWPMで訂正
        predicted_flip = sc.decode_x_error(final_as)
        return True, (actual_flip ^ predicted_flip) == 1

    return False, False


def calculate_pL(args: tuple[float, int, float, int, str]) -> float:
    """worker function for parallel processing"""
    theta, distance, p, n_iterations, case_type = args
    sc = SurfaceCode(d=distance, noise_model=DepolarizingNoise)
    ancilla_idx = distance**2

    valid_sample_count: int = 0
    logical_error_count: int = 0

    for _ in range(n_iterations):
        state = QuantumState(sc.n_qubit())
        state.set_zero_state()

        # (i) 状態準備実行（1 ancillaを使い回し、測定ごとにリセット）
        if STATE_PREPARATION_TYPE == "circuit":
            prep_bp = sc.prepare_logical_zero_by_circuit(state, p=p)
        else:
            prep_bp = sc.prepare_logical_zero_by_syndrome_measurement(state, ancilla_idx, p)

        # (ii) 摂動適用
        perturbations(state, theta, p)

        # (iii) & (iv) 最終測定とエラー評価
        is_valid, is_error = evaluate_logical_error(sc, state, case_type, p, ancilla_idx, prep_bp)

        if is_valid:
            valid_sample_count += 1
            if is_error:
                logical_error_count += 1

    return logical_error_count / valid_sample_count if valid_sample_count > 0 else 0.0


def simulation_manager(theta_axis: np.ndarray, p_val: float, case_type: str) -> list[float]:
    """manage parallel processing"""
    tasks = [(t * np.pi, DISTANCE, p_val, ITERATION, case_type) for t in theta_axis]
    with ProcessPoolExecutor() as executor:
        return list(executor.map(calculate_pL, tasks))


# ==========================================
# メイン実行ブロック
# ==========================================
if __name__ == "__main__":
    theta_axis = np.linspace(0, 0.5, 30)
    noise_levels = [0.0, 0.001, 0.005, 0.01]

    plt.figure(figsize=(10, 7))

    for p in noise_levels:
        for case in ["Projected", "Corrected"]:
            print(f"Simulating: p={p}, Case={case}, Prep={STATE_PREPARATION_TYPE}...")
            pL_results = simulation_manager(theta_axis, p, case)

            # プロットの設定
            label_str = f"p={p}, {case}"
            linestyle = "-" if case == "Projected" else "--"
            marker = "o" if case == "Projected" else "s"
            plt.plot(
                theta_axis,
                pL_results,
                linestyle=linestyle,
                marker=marker,
                markersize=4,
                label=label_str,
            )

    # グラフ装飾
    plt.xlabel(r"$\theta / \pi$")
    plt.ylabel(r"$p_L$")
    plt.title(f"Surface Code {STATE_PREPARATION_TYPE} (d={DISTANCE}, iter={ITERATION})")
    plt.grid(True)
    axis = plt.gca()
    handles, labels = axis.get_legend_handles_labels()
    lower, upper = axis.get_ylim()
    span = upper - lower if upper > lower else 1.0
    reserved_fraction = min(0.40, 0.12 + 0.055 * len(labels))
    axis.set_ylim(lower, lower + span / (1.0 - reserved_fraction))
    plt.legend(loc="upper right", borderaxespad=0.8)
    plt.tight_layout()

    # --- 保存画像ファイル名の詳細設定ロジック ---
    output_dir = "src/simulations/outputs"
    os.makedirs(output_dir, exist_ok=True)
    # 変数に基づいた詳細なファイル名生成
    save_filename = (
        f"noisy_d{DISTANCE}_"
        f"pos-{PERTURBED_POSITION}_"
        f"prep-{STATE_PREPARATION_TYPE}_"
        f"iter-{ITERATION}.png"
    )
    save_path = os.path.join(output_dir, save_filename)

    plt.savefig(save_path)
    print(f"\nSimulation complete. Plot saved at: {save_path}")
    plt.show()
