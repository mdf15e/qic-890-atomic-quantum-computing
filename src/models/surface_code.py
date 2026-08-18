import pymatching
from typing import Callable, Sequence
from qulacs import QuantumCircuit, QuantumGateBase, QuantumState
from qulacs.gate import TwoQubitDepolarizingNoise, Measurement, X

SingleQubitNoise = Callable[[int, float], QuantumGateBase]


class SurfaceCode:
    def __init__(self, d: int, noise_model: SingleQubitNoise) -> None:
        """Initialize a distance-d rotated surface-code patch."""
        self.d = d
        # 2204.11404 の time-shift trick: data (d^2) + 使い回し ancilla (1)
        self.total_n_qubit = d**2 + 1
        self.noise_model = noise_model
        # MWPM decoding
        self.matching_x: pymatching.Matching | None = None
        self.matching_z: pymatching.Matching | None = None
        # Precomputed geometry (d is immutable after construction)
        self._as_positions: list[list[int]] = self._get_As_position()
        self._bp_positions: list[list[int]] = self._get_Bp_position()
        self._bp_representatives: list[int] = self._choose_circuit_representative_qubits()
        self._rotation_cycles: dict[str, list[list[int]]] = {}
        self._stabilizer_measurement_circuit_cache: dict[
            tuple[str, int, int, float, int, int],
            list[tuple[tuple[int, ...], int, QuantumCircuit]],
        ] = {}
        self._destructive_measurement_circuit_cache: dict[
            tuple[int, int, int, bool],
            QuantumCircuit,
        ] = {}

    def n_qubit(self) -> int:
        """Return the number of qubits used by this patch."""
        return self.total_n_qubit

    def _get_As_position(self) -> list[list[int]]:
        """get the set of locations of Z-basis (star) operators As"""
        d = self.d
        positions = []
        for r in range(d - 1):
            for c in range(d - 1):
                if (r + c) % 2 == 1:
                    positions.append(
                        [r * d + c, r * d + c + 1, (r + 1) * d + c, (r + 1) * d + c + 1]
                    )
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
                    positions.append(
                        [r * d + c, r * d + c + 1, (r + 1) * d + c, (r + 1) * d + c + 1]
                    )
        for c in range(d - 1):
            if c % 2 == 1:
                positions.append([c, c + 1])
            if (d - 1 + c) % 2 == (d - 1) % 2:
                if c % 2 == 0:
                    positions.append([(d - 1) * d + c, (d - 1) * d + c + 1])
        return positions

    def _reset_ancilla_if_needed(
        self, state: QuantumState, register_idx: int, ancilla_idx: int
    ) -> None:
        """reset ancilla to |0> by applying the logical X only when the measurement outcome is 1"""
        if state.get_classical_value(register_idx) == 1:
            X(ancilla_idx).update_quantum_state(state)

    def _row_col_to_qubit(self, row: int, col: int) -> int:
        """Convert a data-qubit lattice coordinate to a local data index."""
        return row * self.d + col

    def _local_to_global(self, local_idx: int, qubit_offset: int) -> int:
        """Convert a patch-local data index to a global state index."""
        return qubit_offset + local_idx

    def _build_rotation_permutation(self, direction: str) -> dict[int, int]:
        """Build local-index permutation for 90-degree lattice rotation."""
        if direction not in ("clockwise", "counterclockwise"):
            raise ValueError("direction must be 'clockwise' or 'counterclockwise'.")

        perm: dict[int, int] = {}
        for r in range(self.d):
            for c in range(self.d):
                local = self._row_col_to_qubit(r, c)
                if direction == "clockwise":
                    rr, cc = c, self.d - 1 - r
                else:
                    rr, cc = self.d - 1 - c, r
                perm[local] = self._row_col_to_qubit(rr, cc)
        return perm

    def _decompose_permutation_to_cycles(self, perm: dict[int, int]) -> list[list[int]]:
        """Decompose a local-index permutation into nontrivial cycles."""
        cycles: list[list[int]] = []
        visited: set[int] = set()
        for start in range(self.d**2):
            if start in visited:
                continue
            cycle: list[int] = []
            cur = start
            while cur not in visited:
                visited.add(cur)
                cycle.append(cur)
                cur = perm[cur]
            if len(cycle) > 1:
                cycles.append(cycle)
        return cycles

    def _choose_circuit_representative_qubits(self) -> list[int]:
        """
        choose a representative qubit for each B_p
        """
        d = self.d
        mid_col = d // 2
        representatives: list[int] = []

        for bp in self._bp_positions:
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
            raise ValueError(
                "Representative qubits are duplicated. Check circuit-construction rule."
            )

        return representatives

    def _map_local_to_as_dual(self, local_qubit: int) -> int:
        """Map local index to the As-dual index via 90-degree clockwise rotation."""
        row, col = divmod(local_qubit, self.d)
        return self._row_col_to_qubit(col, self.d - 1 - row)

    def _add_h_with_noise(
        self,
        circuit: QuantumCircuit,
        local_qubit: int,
        p: float,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None = None,
    ) -> None:
        """Add a local H gate and optional single-qubit depolarizing noise."""
        mapped_local = local_mapper(local_qubit) if local_mapper is not None else local_qubit
        qubit = self._local_to_global(mapped_local, qubit_offset)
        circuit.add_H_gate(qubit)
        if p > 0:
            circuit.add_gate(self.noise_model(qubit, p))

    def _add_cnot_with_noise(
        self,
        circuit: QuantumCircuit,
        control_local: int,
        target_local: int,
        p: float,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None = None,
    ) -> None:
        """Add a local CNOT gate and optional two-qubit depolarizing noise."""
        mapped_control = local_mapper(control_local) if local_mapper is not None else control_local
        mapped_target = local_mapper(target_local) if local_mapper is not None else target_local
        control = self._local_to_global(mapped_control, qubit_offset)
        target = self._local_to_global(mapped_target, qubit_offset)
        circuit.add_CNOT_gate(control, target)
        if p > 0:
            circuit.add_gate(TwoQubitDepolarizingNoise(control, target, p))

    def _apply_representative_h_layer(
        self,
        circuit: QuantumCircuit,
        p: float,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None,
    ) -> None:
        """Apply the representative-qubit H layer used in circuit preparation."""
        for rep in self._bp_representatives:
            self._add_h_with_noise(circuit, rep, p, qubit_offset, local_mapper)

    def _apply_vertical_cnot_layer(
        self,
        circuit: QuantumCircuit,
        p: float,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None,
        reverse_cnot: bool,
    ) -> None:
        """Apply the vertical CNOT layer used in circuit preparation."""
        d = self.d
        mid_col = d // 2
        for col in range(d):
            if col == mid_col:
                continue
            start_row = (col % 2) if col < mid_col else ((col + 1) % 2)
            for row in range(start_row, d - 1, 2):
                control = self._row_col_to_qubit(row, col)
                target = self._row_col_to_qubit(row + 1, col)
                if reverse_cnot:
                    control, target = target, control
                self._add_cnot_with_noise(circuit, control, target, p, qubit_offset, local_mapper)

    def _apply_center_cnot_layers(
        self,
        circuit: QuantumCircuit,
        p: float,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None,
        reverse_cnot: bool,
    ) -> None:
        """Apply the two center-column CNOT phases used in circuit preparation."""
        d = self.d
        mid_col = d // 2
        for phase in (0, 1):
            for row in range(d):
                control_col = mid_col + 1 if (row + phase) % 2 == 0 else mid_col - 1
                control = self._row_col_to_qubit(row, control_col)
                target = self._row_col_to_qubit(row, mid_col)
                if reverse_cnot:
                    control, target = target, control
                self._add_cnot_with_noise(circuit, control, target, p, qubit_offset, local_mapper)

    def _apply_outer_fold_layers(
        self,
        circuit: QuantumCircuit,
        p: float,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None,
        reverse_cnot: bool,
    ) -> None:
        """Apply the outer fold-in CNOT layers used in circuit preparation."""
        d = self.d
        mid_col = d // 2
        for offset in range(2, mid_col + 1):
            left_control_col = mid_col - offset
            left_target_col = left_control_col + 1
            right_control_col = mid_col + offset
            right_target_col = right_control_col - 1
            for row in range(d):
                left_control = self._row_col_to_qubit(row, left_control_col)
                left_target = self._row_col_to_qubit(row, left_target_col)
                if reverse_cnot:
                    left_control, left_target = left_target, left_control
                self._add_cnot_with_noise(
                    circuit, left_control, left_target, p, qubit_offset, local_mapper
                )

                right_control = self._row_col_to_qubit(row, right_control_col)
                right_target = self._row_col_to_qubit(row, right_target_col)
                if reverse_cnot:
                    right_control, right_target = right_target, right_control
                self._add_cnot_with_noise(
                    circuit, right_control, right_target, p, qubit_offset, local_mapper
                )

    def _prepare_logical_state_by_circuit_layers(
        self,
        state: QuantumState,
        p: float,
        qubit_offset: int,
        circuit_n_qubit: int | None,
        local_mapper: Callable[[int], int] | None = None,
        reverse_cnot: bool = False,
    ) -> None:
        """Apply the layered preparation circuit to the target state."""
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        prep_circuit = QuantumCircuit(n_qubit)

        self._apply_representative_h_layer(prep_circuit, p, qubit_offset, local_mapper)
        self._apply_vertical_cnot_layer(prep_circuit, p, qubit_offset, local_mapper, reverse_cnot)
        self._apply_center_cnot_layers(prep_circuit, p, qubit_offset, local_mapper, reverse_cnot)
        self._apply_outer_fold_layers(prep_circuit, p, qubit_offset, local_mapper, reverse_cnot)

        prep_circuit.update_quantum_state(state)

    def prepare_logical_zero_by_syndrome_measurement(
        self,
        state: QuantumState,
        ancilla_idx: int,
        p: float = 0.0,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """prepare the logical |0>  by syndrome measurement of B_p"""
        bp_positions = self._bp_positions
        prep_bp: dict[tuple[int, ...], int] = {}
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit

        for i, bp in enumerate(bp_positions):
            prep_circuit = QuantumCircuit(n_qubit)
            prep_circuit.add_H_gate(ancilla_idx)
            if p > 0:
                prep_circuit.add_gate(self.noise_model(ancilla_idx, p))
            for target_local in bp:
                target = self._local_to_global(target_local, qubit_offset)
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
        p: float = 0.0,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """prepare the logical |0> without using ancilla"""
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("Circuit-based preparation supports odd code distance d >= 3.")
        self._prepare_logical_state_by_circuit_layers(
            state=state,
            p=p,
            qubit_offset=qubit_offset,
            circuit_n_qubit=circuit_n_qubit,
            local_mapper=None,
        )

        # 回路準備では準備時シンドロームを測らないため、ゼロ固定で返す
        return {tuple(bp): 0 for bp in self._bp_positions}

    def prepare_logical_plus_by_circuit(
        self,
        state: QuantumState,
        p: float = 0.0,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """Prepare logical |+> without ancilla via |+>^n initialization + As-side circuit."""
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("Circuit-based preparation supports odd code distance d >= 3.")
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit

        # Start from |+>^{\otimes n} so Bp=+1 is satisfied by construction.
        init_circuit = QuantumCircuit(n_qubit)
        for local_idx in range(self.d**2):
            self._add_h_with_noise(init_circuit, local_idx, p, qubit_offset, local_mapper=None)
        init_circuit.update_quantum_state(state)

        # Realize the As-side projector structure with dual-mapped layers.
        self._prepare_logical_state_by_circuit_layers(
            state=state,
            p=p,
            qubit_offset=qubit_offset,
            circuit_n_qubit=circuit_n_qubit,
            local_mapper=self._map_local_to_as_dual,
            reverse_cnot=True,
        )

        # Circuit preparation does not measure stabilizers; return zero-initialized As syndrome.
        return {tuple(as_pos): 0 for as_pos in self._as_positions}

    def apply_logical_hadamard(
        self,
        state: QuantumState,
        p: float = 0.0,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
        rotation_direction: str = "clockwise",
    ) -> None:
        """
        Logical H by method (1): transversal H on all data qubits + 90-degree patch rotation.
        """
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        circuit = QuantumCircuit(n_qubit)

        # Transversal H on data qubits.
        for local_idx in range(self.d**2):
            global_idx = self._local_to_global(local_idx, qubit_offset)
            circuit.add_H_gate(global_idx)
            if p > 0:
                circuit.add_gate(self.noise_model(global_idx, p))

        # Physical in-patch qubit permutation that realizes lattice rotation.
        if rotation_direction not in self._rotation_cycles:
            perm = self._build_rotation_permutation(rotation_direction)
            self._rotation_cycles[rotation_direction] = self._decompose_permutation_to_cycles(perm)
        cycles = self._rotation_cycles[rotation_direction]
        for cycle in cycles:
            anchor = self._local_to_global(cycle[0], qubit_offset)
            for local_idx in cycle[1:]:
                target = self._local_to_global(local_idx, qubit_offset)
                circuit.add_SWAP_gate(anchor, target)
                if p > 0:
                    circuit.add_gate(TwoQubitDepolarizingNoise(anchor, target, p))

        circuit.update_quantum_state(state)

    def measure_stabilizers(
        self,
        state: QuantumState,
        stabs_type: str,
        ancilla_idx: int,
        reg_offset: int,
        p: float = 0.0,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """
        QuantumState を受け取り、物理的な測定を行ってシンドロームを返す
        X型(Bp)測定時は自動的に基底変換ゲートを適用する
        """
        results = {}
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        cache_key = (stabs_type, ancilla_idx, reg_offset, p, qubit_offset, n_qubit)
        if cache_key not in self._stabilizer_measurement_circuit_cache:
            self._stabilizer_measurement_circuit_cache[cache_key] = (
                self._build_stabilizer_measurement_circuits(
                    stabs_type=stabs_type,
                    ancilla_idx=ancilla_idx,
                    reg_offset=reg_offset,
                    p=p,
                    qubit_offset=qubit_offset,
                    n_qubit=n_qubit,
                )
            )

        for qubits, register_idx, meas_circuit in self._stabilizer_measurement_circuit_cache[
            cache_key
        ]:
            meas_circuit.update_quantum_state(state)
            results[qubits] = state.get_classical_value(register_idx)
            self._reset_ancilla_if_needed(state, register_idx, ancilla_idx)

        return results

    def _build_stabilizer_measurement_circuits(
        self,
        stabs_type: str,
        ancilla_idx: int,
        reg_offset: int,
        p: float,
        qubit_offset: int,
        n_qubit: int,
    ) -> list[tuple[tuple[int, ...], int, QuantumCircuit]]:
        """Build reusable stabilizer-measurement circuits for one measurement configuration."""
        stabs = self._as_positions if stabs_type == "As" else self._bp_positions
        circuits = []
        for i, qubits in enumerate(stabs):
            meas_circuit = QuantumCircuit(n_qubit)
            register_idx = reg_offset + i

            if stabs_type == "Bp":
                meas_circuit.add_H_gate(ancilla_idx)

            for target_local in qubits:
                target = self._local_to_global(target_local, qubit_offset)
                if stabs_type == "Bp":
                    meas_circuit.add_CNOT_gate(ancilla_idx, target)
                else:
                    meas_circuit.add_CNOT_gate(target, ancilla_idx)
                if p > 0:
                    meas_circuit.add_gate(TwoQubitDepolarizingNoise(ancilla_idx, target, p))

            if stabs_type == "Bp":
                meas_circuit.add_H_gate(ancilla_idx)

            # 測定結果を古典レジスタに記録し、次の測定のため ancilla をリセット
            meas_circuit.add_gate(Measurement(ancilla_idx, register_idx))
            circuits.append((tuple(qubits), register_idx, meas_circuit))

        return circuits

    def measure_logical_z(self, state: QuantumState, qubit_offset: int = 0) -> int:
        """get the parity of logical Z by sampling"""
        sample_int = state.sampling(1)[0]
        parity = 0
        for i in range(self.d):
            if (sample_int >> (qubit_offset + i)) & 1:
                parity ^= 1
        return parity

    def _logical_z_path_local(self) -> list[int]:
        """Local data-qubit indices for the default logical-Z path (top row)."""
        return list(range(self.d))

    def _logical_x_path_local(self) -> list[int]:
        """Local data-qubit indices for the default logical-X path (left column)."""
        return list(range(0, self.d**2, self.d))

    def _measure_all_data_destructive(
        self,
        state: QuantumState,
        reg_offset: int,
        qubit_offset: int,
        x_basis: bool,
    ) -> list[int]:
        """Measure all d² data qubits in Z or X (pre-H) basis; return outcomes indexed by local qubit."""
        n_qubit = state.get_qubit_count()
        cache_key = (n_qubit, reg_offset, qubit_offset, x_basis)
        if cache_key not in self._destructive_measurement_circuit_cache:
            self._destructive_measurement_circuit_cache[cache_key] = (
                self._build_all_data_destructive_measurement_circuit(
                    n_qubit=n_qubit,
                    reg_offset=reg_offset,
                    qubit_offset=qubit_offset,
                    x_basis=x_basis,
                )
            )
        self._destructive_measurement_circuit_cache[cache_key].update_quantum_state(state)
        return [state.get_classical_value(reg_offset + local_idx) for local_idx in range(self.d**2)]

    def _build_all_data_destructive_measurement_circuit(
        self,
        n_qubit: int,
        reg_offset: int,
        qubit_offset: int,
        x_basis: bool,
    ) -> QuantumCircuit:
        """Build a reusable all-data destructive measurement circuit."""
        circuit = QuantumCircuit(n_qubit)
        for local_idx in range(self.d**2):
            global_idx = self._local_to_global(local_idx, qubit_offset)
            if x_basis:
                circuit.add_H_gate(global_idx)
            circuit.add_gate(Measurement(global_idx, reg_offset + local_idx))
        return circuit

    def measure_logical_z_destructive(
        self,
        state: QuantumState,
        reg_offset: int = 0,
        qubit_offset: int = 0,
    ) -> tuple[int, dict[tuple[int, ...], int]]:
        """Destructively measure logical Z: measure all d² data qubits in Z basis.

        Returns (raw_parity, as_syndrome). For MWPM-corrected result:
            raw_parity ^ self.decode_x_error(as_syndrome)
        Requires d² consecutive classical registers starting at reg_offset.
        """
        outcomes = self._measure_all_data_destructive(
            state, reg_offset, qubit_offset, x_basis=False
        )
        as_syndrome = {tuple(s): sum(outcomes[q] for q in s) % 2 for s in self._as_positions}
        raw_parity = sum(outcomes[q] for q in self._logical_z_path_local()) % 2
        return raw_parity, as_syndrome

    def measure_logical_z_parity_destructive(
        self,
        state: QuantumState,
        reg_offset: int = 0,
        qubit_offset: int = 0,
    ) -> int:
        """Destructively measure only the raw logical-Z parity and skip syndrome post-processing."""
        outcomes = self._measure_all_data_destructive(
            state, reg_offset, qubit_offset, x_basis=False
        )
        return sum(outcomes[q] for q in self._logical_z_path_local()) % 2

    def measure_logical_x_destructive(
        self,
        state: QuantumState,
        reg_offset: int = 0,
        qubit_offset: int = 0,
    ) -> tuple[int, dict[tuple[int, ...], int]]:
        """Destructively measure logical X: measure all d² data qubits in X basis.

        Returns (raw_parity, bp_syndrome). For MWPM-corrected result:
            raw_parity ^ self.decode_z_error(bp_syndrome)
        Requires d² consecutive classical registers starting at reg_offset.
        """
        outcomes = self._measure_all_data_destructive(state, reg_offset, qubit_offset, x_basis=True)
        bp_syndrome = {tuple(bp): sum(outcomes[q] for q in bp) % 2 for bp in self._bp_positions}
        raw_parity = sum(outcomes[q] for q in self._logical_x_path_local()) % 2
        return raw_parity, bp_syndrome

    def measure_logical_x_parity_destructive(
        self,
        state: QuantumState,
        reg_offset: int = 0,
        qubit_offset: int = 0,
    ) -> int:
        """Destructively measure only the raw logical-X parity and skip syndrome post-processing."""
        outcomes = self._measure_all_data_destructive(state, reg_offset, qubit_offset, x_basis=True)
        return sum(outcomes[q] for q in self._logical_x_path_local()) % 2

    def _build_matching_graph(
        self, stabilizer_positions: list[list[int]], logical_path: set[int]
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
                raise ValueError(f"Unexpected detector degree for data qubit {q_id}: {len(nodes)}")

        if boundary_nodes:
            matching.set_boundary_nodes(boundary_nodes)

        return matching

    def decode_x_error(self, as_syndrome: dict[tuple[int, ...], int]) -> int:
        """MWPM decoder for logical X flips"""
        if self.matching_x is None:
            # measure_logical_z は最上段 (0..d-1) の ZL パスを計測している
            zl_path = set(range(self.d))
            self.matching_x = self._build_matching_graph(self._as_positions, zl_path)

        prediction = self.matching_x.decode(list(as_syndrome.values()))
        return int(prediction[0]) if len(prediction) > 0 else 0

    def decode_z_error(self, bp_syndrome: dict[tuple[int, ...], int]) -> int:
        """MWPM decoder for logical Z flips"""
        if self.matching_z is None:
            # 論理Xパスは最左列 (0, d, 2d, ...)
            xl_path = set(range(0, self.d**2, self.d))
            self.matching_z = self._build_matching_graph(self._bp_positions, xl_path)

        prediction = self.matching_z.decode(list(bp_syndrome.values()))
        return int(prediction[0]) if len(prediction) > 0 else 0


class MultiPatchSurfaceCode:
    """Container for multiple surface-code patches and transversal inter-patch CNOT."""

    def __init__(self, d: int, noise_model: SingleQubitNoise, n_patches: int) -> None:
        """Initialize a multi-patch state-space layout."""
        if n_patches < 1:
            raise ValueError("n_patches must be at least 1.")

        self.d = d
        self.noise_model = noise_model
        self.n_patches = n_patches
        self.patches: Sequence[SurfaceCode] = [
            SurfaceCode(d=d, noise_model=noise_model) for _ in range(n_patches)
        ]
        self.patch_n_qubit = self.patches[0].n_qubit()
        self.total_n_qubit = self.patch_n_qubit * n_patches
        self._cnot_cache: dict[tuple[int, int, float], QuantumCircuit] = {}

    def n_qubit(self) -> int:
        """Return the total number of qubits across all patches."""
        return self.total_n_qubit

    def patch(self, patch_idx: int) -> SurfaceCode:
        """Return the SurfaceCode instance for one patch."""
        self._validate_patch_index(patch_idx)
        return self.patches[patch_idx]

    def patch_offset(self, patch_idx: int) -> int:
        """Return the global qubit offset for one patch."""
        self._validate_patch_index(patch_idx)
        return patch_idx * self.patch_n_qubit

    def ancilla_index(self, patch_idx: int) -> int:
        """Return the reused ancilla index for one patch."""
        return self.patch_offset(patch_idx) + self.d**2

    def _validate_patch_index(self, patch_idx: int) -> None:
        """Raise if patch_idx does not select an existing patch."""
        if patch_idx < 0 or patch_idx >= self.n_patches:
            raise IndexError(f"patch index out of range: {patch_idx}")

    def _build_transversal_CNOT_circuit(
        self,
        control_patch: int,
        target_patch: int,
        p: float = 0.0,
    ) -> QuantumCircuit:
        """Build a reusable transversal CNOT circuit between two patches."""
        circuit = QuantumCircuit(self.total_n_qubit)
        control_offset = self.patch_offset(control_patch)
        target_offset = self.patch_offset(target_patch)
        for local_idx in range(self.d**2):
            control_idx = control_offset + local_idx
            target_idx = target_offset + local_idx
            circuit.add_CNOT_gate(control_idx, target_idx)
            if p > 0:
                circuit.add_gate(TwoQubitDepolarizingNoise(control_idx, target_idx, p))
        return circuit

    def apply_transversal_CNOT(
        self, state: QuantumState, control_patch: int, target_patch: int, p: float = 0.0
    ) -> None:
        """Apply transversal CNOT between two patches with optional depolarizing noise."""
        self._validate_patch_index(control_patch)
        self._validate_patch_index(target_patch)
        if control_patch == target_patch:
            raise ValueError("control_patch and target_patch must be different.")

        key = (control_patch, target_patch, p)
        if key not in self._cnot_cache:
            self._cnot_cache[key] = self._build_transversal_CNOT_circuit(
                control_patch=control_patch,
                target_patch=target_patch,
                p=p,
            )
        self._cnot_cache[key].update_quantum_state(state)
