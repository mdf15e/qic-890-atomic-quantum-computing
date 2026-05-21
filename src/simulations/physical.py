import os
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise, Instrument, P0, P1, H
import numpy as np
import matplotlib.pyplot as plt

# --- Global Configurations & Hyperparameters ---
epsilon = 0.002
ratio = 0.05
shots_budget = int(1 / (epsilon * (ratio ** 2)))              # O(1/epsilon) -> 400,000
high_shots_tomo = int(1 / ((epsilon ** 2) * (ratio ** 2)))    # O(1/epsilon^2) -> 400,000,000

# FIXED: Shifted from 10 to 11 points to get perfectly clean 0.1 step intervals
theta_points = np.linspace(0, 1, 11)

# =====================================================================
# INTERNAL HELPER FUNCTIONS
# =====================================================================
def _build_protocol_circuit(theta_val):
    """Constructs the 3-qubit verification circuit infrastructure."""
    circuit = QuantumCircuit(3)
    for i in range(3): circuit.add_H_gate(i)
    circuit.add_RZ_gate(1, 2 * theta_val)
    circuit.add_gate(DepolarizingNoise(1, epsilon))
    circuit.add_RZ_gate(2, -2 * theta_val)

    # CZZ Gate decomposition
    circuit.add_H_gate(1)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_H_gate(1)
    circuit.add_H_gate(2)
    circuit.add_CNOT_gate(0, 2)
    circuit.add_H_gate(2)
    circuit.add_H_gate(0)
    return circuit

def _run_new_protocol(theta_val, total_shots):
    """Executes the verification circuit and returns physical error rate estimate."""
    circuit = _build_protocol_circuit(theta_val)
    success_count, minus_one_counts = 0, 0

    for _ in range(total_shots):
        state = QuantumState(3)
        circuit.update_quantum_state(state)
        Instrument([P0(0), P1(0)], 0).update_quantum_state(state)

        if state.get_classical_value(0) == 0:
            success_count += 1
            H(1).update_quantum_state(state)
            H(2).update_quantum_state(state)
            Instrument([P0(1), P1(1)], 1).update_quantum_state(state)
            Instrument([P0(2), P1(2)], 2).update_quantum_state(state)
            if state.get_classical_value(1) != state.get_classical_value(2):
                minus_one_counts += 1

    return (1.5 * minus_one_counts / success_count) if success_count > 0 else 0.0

def _run_state_tomography(theta_val, total_shots):
    """Simulates single-qubit state tomography via vectorized binomial projection."""
    shots_per_basis = total_shots // 3
    shrinkage = 1.0 - (4.0 / 3.0) * epsilon

    ideal = np.array([np.cos(2 * theta_val), -np.sin(2 * theta_val), 0.0])
    probs = 0.5 * (1.0 + shrinkage * ideal)
    exps = (2 * np.random.binomial(shots_per_basis, probs) / shots_per_basis) - 1

    return 1.5 * (1.0 - 0.5 * (1.0 + np.sum(exps * ideal)))

def _generate_and_save_plot(proto, tomo_low, tomo_high):
    """Generates the final multi-series evaluation chart and saves to output directory."""
    plt.figure(figsize=(11, 7))
    plt.axhline(y=epsilon, color='black', label=f'True Threshold ($\\epsilon = {epsilon}$)')

    series_configs = [
        (tomo_low, 's--', 'tab:blue', f'Standard Tomography ($N = {shots_budget:,}$)'),
        (tomo_high, 'D--', 'tab:green', f'Standard Tomography ($N = {high_shots_tomo:,}$)'),
        (proto, 'o-', 'tab:orange', f'Our New Protocol ($N = {2 * shots_budget:,}$)')
    ]
    for data, fmt, color, label in series_configs:
        plt.plot(theta_points, data, fmt, color=color, markeredgecolor='black', label=label, linewidth=2 if 'o-' in fmt else 1.5)

    plt.title("Unified Empirical Comparison: Quantum State Verification Performance", fontweight='bold')
    plt.xlabel("Continuous State Parameter $\\theta/\\pi$")
    plt.ylabel("Estimated Physical Error Rate $\\hat{\\epsilon}$")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right')
    plt.tight_layout()

    output_path = f"src/simulations/outputs/protocol_vs_tomography_comparison_epsilon_{epsilon}.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    print(f"\nSaved clean empirical verification plot to: {output_path}")
    plt.show()

# =====================================================================
# PUBLIC INTERFACE & MAIN EXECUTION
# =====================================================================
def main():
    proto, tomo_low, tomo_high = [], [], []

    print("Running comparative benchmarks...")
    print(f"{'Theta/pi':<10} | {'Protocol':<15} | {'Tomo Low':<15} | {'Tomo High':<15}")
    print("-" * 65)

    for theta in theta_points:
        theta_rad = theta * np.pi / 2
        proto.append(_run_new_protocol(theta_rad, 2 * shots_budget))
        tomo_low.append(_run_state_tomography(theta_rad, shots_budget))
        tomo_high.append(_run_state_tomography(theta_rad, high_shots_tomo))
        print(f"{theta:<10.2f} | {proto[-1]:<15.5f} | {tomo_low[-1]:<15.5f} | {tomo_high[-1]:<15.5f}")

    _generate_and_save_plot(proto, tomo_low, tomo_high)

if __name__ == "__main__":
    main()
