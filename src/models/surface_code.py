import pymatching
from qulacs import QuantumCircuit, QuantumGateBase, QuantumState
from qulacs.gate import DepolarizingNoise, TwoQubitDepolarizingNoise, Measurement, X

class SurfaceCode():
    def __init__(self, d: int, noise_model: QuantumGateBase) -> None:
        self.d = d
        # 2204.11404 の time-shift trick: data (d^2) + 使い回し ancilla (1)
        self.total_n_qubit = d**2 + 1
        self.noise_model = noise_model
        # MWPM復号用オブジェクトのキャッシュ
        self.matching_x: pymatching.Matching | None = None
        self.matching_z: pymatching.Matching | None = None

    def n_qubit(self) -> int:
        return self.total_n_qubit

    def _get_As_position(self) -> list[list[int]]:
        """get the set of locations of Z-basis (star) operators As"""
        d = self.d
        positions = []
        for r in range(d - 1):
            for c in range(d - 1):
                if (r + c) % 2 == 1:
                    positions.append([
                        r * d + c, r * d + c + 1,
                        (r + 1) * d + c, (r + 1) * d + c + 1
                    ])
            if r % 2 == 0:
                positions.append([r * d, (r + 1) * d])
            else:
                positions.append([r * d + (d - 1), (r + 1) * d + (d - 1)])
        return positions

    def _get_Bp_position(self) -> list[list[int]]:
        """get the set of locations of  X-basis (plaquette) operators Bp"""
        d = self.d
        positions = []
        for r in range(d - 1):
            for c in range(d - 1):
                if (r + c) % 2 == 0:
                    positions.append([
                        r * d + c, r * d + c + 1,
                        (r + 1) * d + c, (r + 1) * d + c + 1
                    ])
        for c in range(d - 1):
            if c % 2 == 1:
                positions.append([c, c + 1])
            if (d - 1 + c) % 2 == (d - 1) % 2:
                if c % 2 == 0:
                    positions.append([(d - 1) * d + c, (d - 1) * d + c + 1])
        return positions

    def _reset_ancilla_if_needed(self, state: QuantumState, register_idx: int, ancilla_idx: int) -> None:
        """reset ancilla to |0> by applying the logical X only when the measurement outcome is 1"""
        if state.get_classical_value(register_idx) == 1:
            X(ancilla_idx).update_quantum_state(state)

    def _row_col_to_qubit(self, row: int, col: int) -> int:
        return row * self.d + col

    def _choose_circuit_representative_qubits(self) -> list[int]:
        """
        choose a representative qubit for each B_p
        """
        d = self.d
        mid_col = d // 2
        representatives: list[int] = []

        for bp in self._get_Bp_position():
            coords = [(q // d, q % d, q) for q in bp]
            if len(bp) == 4:
                top_row = min(r for r, _, _ in coords)
                top_qubits = [(c, q) for r, c, q in coords if r == top_row]
                plaquette_center_col = sum(c for _, c, _ in coords) / 4.0
                # 左半分は top-left、右半分は top-right を代表にする
                rep_q = min(top_qubits)[1] if plaquette_center_col < mid_col else max(top_qubits)[1]
            elif len(bp) == 2:
                # mixed boundary の不完全plaquette（上端/下端）は outer 側を代表にする
                left_q = min(coords, key=lambda t: t[1])[2]
                right_q = max(coords, key=lambda t: t[1])[2]
                if max(c for _, c, _ in coords) <= mid_col:
                    rep_q = left_q
                else:
                    rep_q = right_q
            else:
                raise ValueError(f"Unexpected Bp size: {len(bp)}")
            representatives.append(rep_q)

        if len(set(representatives)) != len(representatives):
            raise ValueError("Representative qubits are duplicated. Check circuit-construction rule.")

        return representatives

    def prepare_logical_zero_by_syndrome_measurement(
        self,
        state: QuantumState,
        ancilla_idx: int,
        p: float = 0.0
    ) -> dict[tuple[int, ...], int]:
        """prepare the logical |0>  by syndrome measurement of B_p"""
        bp_positions = self._get_Bp_position()
        prep_bp: dict[tuple[int, ...], int] = {}

        for i, bp in enumerate(bp_positions):
            prep_circuit = QuantumCircuit(self.total_n_qubit)
            prep_circuit.add_H_gate(ancilla_idx)
            if p > 0:
                prep_circuit.add_gate(self.noise_model(ancilla_idx, p))
            for target in bp:
                prep_circuit.add_CNOT_gate(ancilla_idx, target)
                if p > 0:
                    prep_circuit.add_gate(TwoQubitDepolarizingNoise(ancilla_idx, target, p))
            prep_circuit.add_H_gate(ancilla_idx)
            if p > 0:
                prep_circuit.add_gate(self.noise_model(ancilla_idx, p))
            prep_circuit.add_gate(Measurement(ancilla_idx, i))
            prep_circuit.update_quantum_state(state)

            prep_bp[tuple(bp)] = state.get_classical_value(i)
            self._reset_ancilla_if_needed(state, i, ancilla_idx)

        return prep_bp

    def prepare_logical_zero_by_circuit(
        self,
        state: QuantumState,
        p: float = 0.0
    ) -> dict[tuple[int, ...], int]:
        """prepare the logical |0> without using ancilla"""
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("Circuit-based preparation supports odd code distance d >= 3.")

        def add_h(circuit: QuantumCircuit, qubit: int) -> None:
            circuit.add_H_gate(qubit)
            if p > 0:
                circuit.add_gate(self.noise_model(qubit, p))

        def add_cnot(circuit: QuantumCircuit, control: int, target: int) -> None:
            circuit.add_CNOT_gate(control, target)
            if p > 0:
                circuit.add_gate(TwoQubitDepolarizingNoise(control, target, p))

        d = self.d
        mid_col = d // 2
        prep_circuit = QuantumCircuit(self.total_n_qubit)

        # (1) Representative qubits へのHadamard
        for rep in self._choose_circuit_representative_qubits():
            add_h(prep_circuit, rep)

        # (2) 縦方向 CNOT 層
        for col in range(d):
            if col == mid_col:
                continue
            start_row = (col % 2) if col < mid_col else ((col + 1) % 2)
            for row in range(start_row, d - 1, 2):
                control = self._row_col_to_qubit(row, col)
                target = self._row_col_to_qubit(row + 1, col)
                add_cnot(prep_circuit, control, target)

        # (3)(4) 中央列への CNOT 2層（行パリティで制御側を交互に反転）
        for phase in (0, 1):
            for row in range(d):
                if (row + phase) % 2 == 0:
                    control_col = mid_col + 1
                else:
                    control_col = mid_col - 1
                control = self._row_col_to_qubit(row, control_col)
                target = self._row_col_to_qubit(row, mid_col)
                add_cnot(prep_circuit, control, target)

        # (5..): 外側列を内側へ畳み込む層（d=3 では空）
        for offset in range(2, mid_col + 1):
            left_control_col = mid_col - offset
            left_target_col = left_control_col + 1
            right_control_col = mid_col + offset
            right_target_col = right_control_col - 1
            for row in range(d):
                add_cnot(
                    prep_circuit,
                    self._row_col_to_qubit(row, left_control_col),
                    self._row_col_to_qubit(row, left_target_col),
                )
                add_cnot(
                    prep_circuit,
                    self._row_col_to_qubit(row, right_control_col),
                    self._row_col_to_qubit(row, right_target_col),
                )

        prep_circuit.update_quantum_state(state)

        # 回路準備では準備時シンドロームを測らないため、ゼロ固定で返す
        return {tuple(bp): 0 for bp in self._get_Bp_position()}

    def measure_stabilizers(
        self,
        state: QuantumState,
        stabs_type: str,
        ancilla_idx: int,
        reg_offset: int,
        p: float = 0.0
    ) -> dict[tuple[int, ...], int]:
        """
        QuantumState を受け取り、物理的な測定を行ってシンドロームを返す
        X型(Bp)測定時は自動的に基底変換ゲートを適用する
        """
        stabs = self._get_As_position() if stabs_type == 'As' else self._get_Bp_position()
        results = {}

        for i, qubits in enumerate(stabs):
            meas_circuit = QuantumCircuit(self.total_n_qubit)
            register_idx = reg_offset + i

            if stabs_type == 'Bp':
                meas_circuit.add_H_gate(ancilla_idx)

            for target in qubits:
                if stabs_type == 'Bp':
                    meas_circuit.add_CNOT_gate(ancilla_idx, target)
                else:
                    meas_circuit.add_CNOT_gate(target, ancilla_idx)
                if p > 0:
                    meas_circuit.add_gate(TwoQubitDepolarizingNoise(ancilla_idx, target, p))

            if stabs_type == 'Bp':
                meas_circuit.add_H_gate(ancilla_idx)

            # 測定結果を古典レジスタに記録し、次の測定のため ancilla をリセット
            meas_circuit.add_gate(Measurement(ancilla_idx, register_idx))
            meas_circuit.update_quantum_state(state)
            results[tuple(qubits)] = state.get_classical_value(register_idx)
            self._reset_ancilla_if_needed(state, register_idx, ancilla_idx)

        return results

    def measure_logical_z(self, state: QuantumState) -> int:
        """get the parity of logical Z by sampling"""
        sample_int = state.sampling(1)[0]
        parity = 0
        for i in range(self.d):
            if (sample_int >> i) & 1:
                parity ^= 1
        return parity

    def _build_matching_graph(
        self,
        stabilizer_positions: list[list[int]],
        logical_path: set[int]
    ) -> pymatching.Matching:
        """construct the MWPM graph for the designated stabilizer configuration and the logical path"""
        matching = pymatching.Matching()
        boundary_nodes: set[int] = set()
        next_node_id = len(stabilizer_positions)

        for q_id in range(self.d**2):
            nodes = [n_id for n_id, pos in enumerate(stabilizer_positions) if q_id in pos]
            logical_fault_id = 0 if q_id in logical_path else None

            if len(nodes) == 2:
                matching.add_edge(nodes[0], nodes[1], fault_ids=logical_fault_id)
            elif len(nodes) == 1:
                # 仮想境界への重複接続を避けるため、境界ノードを明示的に分離する
                boundary_node = next_node_id
                next_node_id += 1
                boundary_nodes.add(boundary_node)
                matching.add_edge(nodes[0], boundary_node, fault_ids=logical_fault_id)
            else:
                raise ValueError(
                    f"Unexpected detector degree for data qubit {q_id}: {len(nodes)}"
                )

        if boundary_nodes:
            matching.set_boundary_nodes(boundary_nodes)

        return matching

    def decode_x_error(self, as_syndrome: dict[tuple[int, ...], int]) -> int:
        """MWPM decoder for logical X flips"""
        if self.matching_x is None:
            # measure_logical_z は最上段 (0..d-1) の ZL パスを計測している
            zl_path = set(range(self.d))
            self.matching_x = self._build_matching_graph(self._get_As_position(), zl_path)

        prediction = self.matching_x.decode(list(as_syndrome.values()))
        return int(prediction[0]) if len(prediction) > 0 else 0

    def decode_z_error(self, bp_syndrome: dict[tuple[int, ...], int]) -> int:
        """MWPM decoder for logical Z flips"""
        if self.matching_z is None:
            # 論理Xパスは最左列 (0, d, 2d, ...)
            xl_path = set(range(0, self.d**2, self.d))
            self.matching_z = self._build_matching_graph(self._get_Bp_position(), xl_path)

        prediction = self.matching_z.decode(list(bp_syndrome.values()))
        return int(prediction[0]) if len(prediction) > 0 else 0
