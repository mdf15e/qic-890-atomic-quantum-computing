from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pymatching
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DenseMatrix, DepolarizingNoise, Measurement, TwoQubitDepolarizingNoise

from src.models.surface_code import MultiPatchSurfaceCode as _BaseMultiPatchSurfaceCode
from src.models.surface_code import SingleQubitNoise
from src.models.surface_code import SurfaceCode as _BaseSurfaceCode


@dataclass(frozen=True)
class NativeGateErrorRates:
    global_xy: float = 0.0
    local_z: float = 0.0
    local_cz: float = 0.0

    @classmethod
    def uniform(cls, p: float) -> "NativeGateErrorRates":
        """Return native gate error rates with the same value for every gate type."""
        return cls(global_xy=p, local_z=p, local_cz=p)


class SurfaceCode(_BaseSurfaceCode):
    """
    Surface-code implementation compiled to the native gates in native_gates.png.

    Native gates:
    - global XY rotation: GR(theta, phi)
    - local Z rotation: Rz_t(theta)
    - local CZ on any two qubits

    The public methods keep the same shape as src.models.surface_code.SurfaceCode.
    Passing p as a float uses the same error rate for all native gates; passing
    NativeGateErrorRates gives gate-dependent rates. If p is None, constructor
    error rates are used.
    """

    def __init__(
        self,
        d: int,
        noise_model: SingleQubitNoise | NativeGateErrorRates = DepolarizingNoise,
        error_rates: NativeGateErrorRates | None = None,
    ) -> None:
        """Initialize a native-gate compiled surface-code patch."""
        if isinstance(noise_model, NativeGateErrorRates):
            error_rates = noise_model
            noise_model = DepolarizingNoise
        super().__init__(d=d, noise_model=noise_model)
        self.native_error_rates = error_rates or NativeGateErrorRates()
        self.noise_model: SingleQubitNoise = noise_model
        self._hand_compiled_zero_circuit_cache: dict[
            tuple[int, int, NativeGateErrorRates],
            QuantumCircuit,
        ] = {}
        self._hand_compiled_global_h_circuit_cache: dict[
            tuple[int, NativeGateErrorRates],
            QuantumCircuit,
        ] = {}

    def _resolve_error_rates(self, p: float | NativeGateErrorRates | None) -> NativeGateErrorRates:
        """Resolve a per-call noise argument into native gate error rates."""
        if p is None:
            return self.native_error_rates
        if isinstance(p, NativeGateErrorRates):
            return p
        return NativeGateErrorRates.uniform(float(p))

    def _native_global_xy_matrix(self, theta: float, phi: float) -> list[list[complex]]:
        """Return the single-qubit unitary matrix for a global XY rotation."""
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return [
            [c, -1j * s * cmath.exp(-1j * phi)],
            [-1j * s * cmath.exp(1j * phi), c],
        ]

    def _native_local_z_matrix(self, theta: float) -> list[list[complex]]:
        """Return the single-qubit unitary matrix for a local Z rotation."""
        return [
            [cmath.exp(-0.5j * theta), 0.0],
            [0.0, cmath.exp(0.5j * theta)],
        ]

    def _add_native_global_xy(
        self,
        circuit: QuantumCircuit,
        theta: float,
        phi: float,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add a global XY rotation and its native gate noise."""
        matrix = np.array(self._native_global_xy_matrix(theta, phi))
        for qubit in range(circuit.get_qubit_count()):
            circuit.add_gate(DenseMatrix(qubit, matrix))
        if error_rates.global_xy > 0:
            for qubit in range(circuit.get_qubit_count()):
                circuit.add_gate(self.noise_model(qubit, error_rates.global_xy))

    def _add_native_local_z(
        self,
        circuit: QuantumCircuit,
        qubit: int,
        theta: float,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add a local Z rotation and its native gate noise."""
        circuit.add_gate(DenseMatrix(qubit, np.array(self._native_local_z_matrix(theta))))
        if error_rates.local_z > 0:
            circuit.add_gate(self.noise_model(qubit, error_rates.local_z))

    def _add_native_local_cz(
        self,
        circuit: QuantumCircuit,
        qubit0: int,
        qubit1: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add a local CZ gate and its native two-qubit noise."""
        circuit.add_CZ_gate(qubit0, qubit1)
        if error_rates.local_cz > 0:
            circuit.add_gate(TwoQubitDepolarizingNoise(qubit0, qubit1, error_rates.local_cz))

    def _add_native_local_xy(
        self,
        circuit: QuantumCircuit,
        qubit: int,
        theta: float,
        phi: float,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Compile a local XY rotation from global XY and local Z native gates."""
        self._add_native_global_xy(circuit, -math.pi / 2.0, phi + math.pi / 2.0, error_rates)
        self._add_native_local_z(circuit, qubit, theta, error_rates)
        self._add_native_global_xy(circuit, math.pi / 2.0, phi + math.pi / 2.0, error_rates)

    def _add_native_global_h(
        self,
        circuit: QuantumCircuit,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Compile the hand-derived global Hadamard using two global XY rotations."""
        self._add_native_global_xy(circuit, math.pi / 2.0, math.pi / 2.0, error_rates)
        self._add_native_global_xy(circuit, math.pi, 0.0, error_rates)

    def _add_native_h_layer(
        self,
        circuit: QuantumCircuit,
        qubits: list[int],
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Compile one layer of local H gates from native rotations."""
        if not qubits:
            return
        unique_qubits = list(dict.fromkeys(qubits))
        self._add_native_global_xy(circuit, -math.pi / 4.0, math.pi / 2.0, error_rates)
        for qubit in unique_qubits:
            self._add_native_local_z(circuit, qubit, math.pi, error_rates)
        self._add_native_global_xy(circuit, math.pi / 4.0, math.pi / 2.0, error_rates)

    def _add_native_cnot(
        self,
        circuit: QuantumCircuit,
        control: int,
        target: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Compile a CNOT from native H layers and CZ."""
        self._add_native_h_layer(circuit, [target], error_rates)
        self._add_native_local_cz(circuit, control, target, error_rates)
        self._add_native_h_layer(circuit, [target], error_rates)

    def _add_native_swap(
        self,
        circuit: QuantumCircuit,
        qubit0: int,
        qubit1: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Compile a SWAP from three native-compiled CNOTs."""
        self._add_native_cnot(circuit, qubit0, qubit1, error_rates)
        self._add_native_cnot(circuit, qubit1, qubit0, error_rates)
        self._add_native_cnot(circuit, qubit0, qubit1, error_rates)

    def _reset_ancilla_if_needed_native(
        self,
        state: QuantumState,
        register_idx: int,
        ancilla_idx: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Reset a measured ancilla to |0> using native gates when the outcome is 1."""
        if state.get_classical_value(register_idx) == 0:
            return
        reset_circuit = QuantumCircuit(state.get_qubit_count())
        self._add_native_local_xy(reset_circuit, ancilla_idx, math.pi, 0.0, error_rates)
        reset_circuit.update_quantum_state(state)

    def _reset_ancilla_if_needed(
        self, state: QuantumState, register_idx: int, ancilla_idx: int
    ) -> None:
        """Reset a measured ancilla using the patch default native error rates."""
        self._reset_ancilla_if_needed_native(
            state, register_idx, ancilla_idx, self.native_error_rates
        )

    def _add_h_with_noise(
        self,
        circuit: QuantumCircuit,
        local_qubit: int,
        p: float | NativeGateErrorRates | None,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None = None,
    ) -> None:
        """Add a native-compiled H gate for a local data qubit."""
        mapped_local = local_mapper(local_qubit) if local_mapper is not None else local_qubit
        qubit = self._local_to_global(mapped_local, qubit_offset)
        self._add_native_h_layer(circuit, [qubit], self._resolve_error_rates(p))

    def _add_cnot_with_noise(
        self,
        circuit: QuantumCircuit,
        control_local: int,
        target_local: int,
        p: float | NativeGateErrorRates | None,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None = None,
    ) -> None:
        """Add a native-compiled CNOT for local data qubits."""
        mapped_control = local_mapper(control_local) if local_mapper is not None else control_local
        mapped_target = local_mapper(target_local) if local_mapper is not None else target_local
        control = self._local_to_global(mapped_control, qubit_offset)
        target = self._local_to_global(mapped_target, qubit_offset)
        self._add_native_cnot(circuit, control, target, self._resolve_error_rates(p))

    def _apply_representative_h_layer(
        self,
        circuit: QuantumCircuit,
        p: float | NativeGateErrorRates | None,
        qubit_offset: int,
        local_mapper: Callable[[int], int] | None,
    ) -> None:
        """Apply the native-compiled representative H layer."""
        qubits = []
        for rep in self._bp_representatives:
            mapped_rep = local_mapper(rep) if local_mapper is not None else rep
            qubits.append(self._local_to_global(mapped_rep, qubit_offset))
        self._add_native_h_layer(circuit, qubits, self._resolve_error_rates(p))

    def _map_hand_compiled_local(
        self,
        local_idx: int,
        local_mapper: Callable[[int], int] | None,
    ) -> int:
        """Map a local data qubit through an optional hand-compiled schedule mapper."""
        return local_mapper(local_idx) if local_mapper is not None else local_idx

    def _hand_compiled_vertical_cz_pairs(
        self,
        local_mapper: Callable[[int], int] | None,
        reverse_cnot: bool,
    ) -> list[tuple[int, int]]:
        """Return the vertical CNOT layer as CZ pairs for the hand-compiled schedule."""
        pairs: list[tuple[int, int]] = []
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
                pairs.append(
                    (
                        self._map_hand_compiled_local(control, local_mapper),
                        self._map_hand_compiled_local(target, local_mapper),
                    )
                )
        return pairs

    def _hand_compiled_center_cz_pairs(
        self,
        local_mapper: Callable[[int], int] | None,
        reverse_cnot: bool,
    ) -> list[tuple[int, int]]:
        """Return the center-column CNOT phases as CZ pairs for the hand-compiled schedule."""
        pairs: list[tuple[int, int]] = []
        d = self.d
        mid_col = d // 2
        for phase in (0, 1):
            for row in range(d):
                control_col = mid_col + 1 if (row + phase) % 2 == 0 else mid_col - 1
                control = self._row_col_to_qubit(row, control_col)
                target = self._row_col_to_qubit(row, mid_col)
                if reverse_cnot:
                    control, target = target, control
                pairs.append(
                    (
                        self._map_hand_compiled_local(control, local_mapper),
                        self._map_hand_compiled_local(target, local_mapper),
                    )
                )
        return pairs

    def _hand_compiled_outer_cz_pairs(
        self,
        local_mapper: Callable[[int], int] | None,
        reverse_cnot: bool,
    ) -> list[tuple[int, int]]:
        """Return the outer fold CNOT layers as CZ pairs for the hand-compiled schedule."""
        pairs: list[tuple[int, int]] = []
        d = self.d
        mid_col = d // 2
        for offset in range(2, mid_col + 1):
            left_control_col = mid_col - offset
            left_target_col = left_control_col + 1
            right_control_col = mid_col + offset
            right_target_col = right_control_col - 1
            for row in range(d):
                for control, target in (
                    (
                        self._row_col_to_qubit(row, left_control_col),
                        self._row_col_to_qubit(row, left_target_col),
                    ),
                    (
                        self._row_col_to_qubit(row, right_control_col),
                        self._row_col_to_qubit(row, right_target_col),
                    ),
                ):
                    if reverse_cnot:
                        control, target = target, control
                    pairs.append(
                        (
                            self._map_hand_compiled_local(control, local_mapper),
                            self._map_hand_compiled_local(target, local_mapper),
                        )
                    )
        return pairs

    def _add_hand_compiled_cz_layer(
        self,
        circuit: QuantumCircuit,
        pairs: Sequence[tuple[int, int]],
        qubit_offset: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add one hand-compiled CZ layer."""
        for local0, local1 in pairs:
            self._add_native_local_cz(
                circuit,
                self._local_to_global(local0, qubit_offset),
                self._local_to_global(local1, qubit_offset),
                error_rates,
            )

    def _add_hand_compiled_h_layer(
        self,
        circuit: QuantumCircuit,
        local_qubits: Sequence[int],
        qubit_offset: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add one hand-compiled local-H layer on data qubits."""
        qubits = [
            self._local_to_global(local_idx, qubit_offset)
            for local_idx in dict.fromkeys(local_qubits)
        ]
        self._add_native_h_layer(circuit, qubits, error_rates)

    def _add_hand_compiled_global_h_layer(
        self,
        circuit: QuantumCircuit,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add the PDF global-H layer as an actual global native operation."""
        self._add_native_global_h(circuit, error_rates)

    def _add_hand_compiled_rx_layer(
        self,
        circuit: QuantumCircuit,
        local_qubits: Sequence[int],
        theta: float,
        qubit_offset: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add a hand-compiled local-Rx layer on data qubits."""
        for local_idx in dict.fromkeys(local_qubits):
            self._add_native_local_xy(
                circuit,
                self._local_to_global(local_idx, qubit_offset),
                theta,
                0.0,
                error_rates,
            )

    def _add_hand_compiled_rz_layer(
        self,
        circuit: QuantumCircuit,
        local_qubits: Sequence[int],
        theta: float,
        qubit_offset: int,
        error_rates: NativeGateErrorRates,
    ) -> None:
        """Add a hand-compiled local-Rz layer on data qubits."""
        for local_idx in dict.fromkeys(local_qubits):
            self._add_native_local_z(
                circuit,
                self._local_to_global(local_idx, qubit_offset),
                theta,
                error_rates,
            )

    def _prepare_logical_state_by_hand_compiled_layers(
        self,
        state: QuantumState,
        p: float | NativeGateErrorRates | None,
        qubit_offset: int,
        circuit_n_qubit: int | None,
        local_mapper: Callable[[int], int] | None = None,
        reverse_cnot: bool = False,
    ) -> None:
        """Apply the discussion260728 hand-compiled d=3/d=5 preparation schedule."""
        circuit = self._get_hand_compiled_logical_zero_circuit(
            p=p,
            qubit_offset=qubit_offset,
            circuit_n_qubit=circuit_n_qubit,
            local_mapper=local_mapper,
            reverse_cnot=reverse_cnot,
        )
        circuit.update_quantum_state(state)

    def _get_hand_compiled_logical_zero_circuit(
        self,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
        local_mapper: Callable[[int], int] | None = None,
        reverse_cnot: bool = False,
    ) -> QuantumCircuit:
        """Return a cached hand-compiled logical-zero circuit when safe."""
        if local_mapper is not None or reverse_cnot:
            return self.build_hand_compiled_logical_zero_circuit(
                p=p,
                qubit_offset=qubit_offset,
                circuit_n_qubit=circuit_n_qubit,
                local_mapper=local_mapper,
                reverse_cnot=reverse_cnot,
            )
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)
        cache_key = (n_qubit, qubit_offset, error_rates)
        if cache_key not in self._hand_compiled_zero_circuit_cache:
            self._hand_compiled_zero_circuit_cache[cache_key] = (
                self.build_hand_compiled_logical_zero_circuit(
                    p=p,
                    qubit_offset=qubit_offset,
                    circuit_n_qubit=circuit_n_qubit,
                    local_mapper=None,
                    reverse_cnot=False,
                )
            )
        return self._hand_compiled_zero_circuit_cache[cache_key]

    def _get_hand_compiled_global_h_circuit(
        self,
        p: float | NativeGateErrorRates | None = None,
        circuit_n_qubit: int | None = None,
    ) -> QuantumCircuit:
        """Return a cached global-H circuit for repeated logical-plus preparation."""
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)
        cache_key = (n_qubit, error_rates)
        if cache_key not in self._hand_compiled_global_h_circuit_cache:
            circuit = QuantumCircuit(n_qubit)
            self._add_hand_compiled_global_h_layer(circuit, error_rates)
            self._hand_compiled_global_h_circuit_cache[cache_key] = circuit
        return self._hand_compiled_global_h_circuit_cache[cache_key]

    def build_hand_compiled_logical_zero_circuit(
        self,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
        local_mapper: Callable[[int], int] | None = None,
        reverse_cnot: bool = False,
    ) -> QuantumCircuit:
        """Build the discussion260728 hand-compiled logical-zero native circuit."""
        if self.d not in (3, 5):
            raise NotImplementedError("Hand-compiled native schedule is currently defined for d=3 and d=5.")

        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        circuit = QuantumCircuit(n_qubit)
        error_rates = self._resolve_error_rates(p)

        self._add_hand_compiled_global_h_layer(circuit, error_rates)

        vertical_pairs = self._hand_compiled_vertical_cz_pairs(local_mapper, reverse_cnot)
        self._add_hand_compiled_cz_layer(circuit, vertical_pairs, qubit_offset, error_rates)
        self._add_hand_compiled_h_layer(
            circuit,
            [target for _, target in vertical_pairs],
            qubit_offset,
            error_rates,
        )

        center_pairs = self._hand_compiled_center_cz_pairs(local_mapper, reverse_cnot)
        self._add_hand_compiled_cz_layer(circuit, center_pairs, qubit_offset, error_rates)
        if self.d == 5:
            center_h_qubits = [
                self._row_col_to_qubit(row, col)
                for row in range(self.d)
                for col in (0, self.d - 1)
            ]
            self._add_hand_compiled_global_h_layer(circuit, error_rates)
        else:
            center_h_qubits = list({target for _, target in center_pairs})
        self._add_hand_compiled_h_layer(circuit, center_h_qubits, qubit_offset, error_rates)

        outer_pairs = self._hand_compiled_outer_cz_pairs(local_mapper, reverse_cnot)
        self._add_hand_compiled_cz_layer(circuit, outer_pairs, qubit_offset, error_rates)
        self._add_hand_compiled_h_layer(
            circuit,
            [target for _, target in outer_pairs],
            qubit_offset,
            error_rates,
        )

        return circuit

    def prepare_logical_zero_by_syndrome_measurement(
        self,
        state: QuantumState,
        ancilla_idx: int,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """Prepare logical |0> by native-compiled Bp syndrome measurements."""
        bp_positions = self._bp_positions
        prep_bp: dict[tuple[int, ...], int] = {}
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)

        for i, bp in enumerate(bp_positions):
            prep_circuit = QuantumCircuit(n_qubit)
            self._add_native_h_layer(prep_circuit, [ancilla_idx], error_rates)
            for target_local in bp:
                target = self._local_to_global(target_local, qubit_offset)
                self._add_native_cnot(prep_circuit, ancilla_idx, target, error_rates)
            self._add_native_h_layer(prep_circuit, [ancilla_idx], error_rates)
            prep_circuit.add_gate(Measurement(ancilla_idx, i))
            prep_circuit.update_quantum_state(state)

            prep_bp[tuple(bp)] = state.get_classical_value(i)
            self._reset_ancilla_if_needed_native(state, i, ancilla_idx, error_rates)

        return prep_bp

    @staticmethod
    def _resolve_legacy_layer_p(p: float | NativeGateErrorRates | None) -> float:
        """Reduce a native noise argument to the plain float used by the inherited legacy layers.

        Native gate noise is injected separately through ``NativeGateErrorRates``
        (see ``_resolve_error_rates``); a bare ``None`` or ``NativeGateErrorRates``
        here means no additional legacy-layer noise, i.e. 0.0.
        """
        return p if isinstance(p, (int, float)) else 0.0

    def prepare_logical_zero_by_circuit(
        self,
        state: QuantumState,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """Prepare logical |0> with native-compiled circuit layers."""
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("Circuit-based preparation supports odd code distance d >= 3.")
        self._prepare_logical_state_by_hand_compiled_layers(
            state=state,
            p=p,
            qubit_offset=qubit_offset,
            circuit_n_qubit=circuit_n_qubit,
            local_mapper=None,
        )
        return {tuple(bp): 0 for bp in self._bp_positions}

    def prepare_logical_plus_by_circuit(
        self,
        state: QuantumState,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """Prepare logical |+> as the hand-compiled |0_L> schedule followed by global H."""
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("Circuit-based preparation supports odd code distance d >= 3.")
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)

        self._prepare_logical_state_by_hand_compiled_layers(
            state=state,
            p=p,
            qubit_offset=qubit_offset,
            circuit_n_qubit=circuit_n_qubit,
            local_mapper=None,
        )
        global_h_circuit = self._get_hand_compiled_global_h_circuit(
            p=error_rates,
            circuit_n_qubit=n_qubit,
        )
        global_h_circuit.update_quantum_state(state)
        return {tuple(as_pos): 0 for as_pos in self._as_positions}

    def apply_logical_x_rotation(
        self,
        state: QuantumState,
        theta: float,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> None:
        """Apply the PDF logical-X rotation as local Rx gates on the X logical path."""
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        circuit = QuantumCircuit(n_qubit)
        self._add_hand_compiled_rx_layer(
            circuit,
            self._logical_x_path_local(),
            theta,
            qubit_offset,
            self._resolve_error_rates(p),
        )
        circuit.update_quantum_state(state)

    def apply_logical_z_rotation(
        self,
        state: QuantumState,
        theta: float,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> None:
        """Apply the PDF logical-Z rotation as local Rz gates on the Z logical path."""
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        circuit = QuantumCircuit(n_qubit)
        self._add_hand_compiled_rz_layer(
            circuit,
            self._logical_z_path_local(),
            theta,
            qubit_offset,
            self._resolve_error_rates(p),
        )
        circuit.update_quantum_state(state)

    def apply_logical_hadamard(
        self,
        state: QuantumState,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
        rotation_direction: str = "clockwise",
    ) -> None:
        """Apply logical H using native-compiled transversal H and patch rotation."""
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)
        circuit = QuantumCircuit(n_qubit)

        data_qubits = [
            self._local_to_global(local_idx, qubit_offset) for local_idx in range(self.d**2)
        ]
        self._add_native_h_layer(circuit, data_qubits, error_rates)

        if rotation_direction not in self._rotation_cycles:
            perm = self._build_rotation_permutation(rotation_direction)
            self._rotation_cycles[rotation_direction] = self._decompose_permutation_to_cycles(perm)
        for cycle in self._rotation_cycles[rotation_direction]:
            anchor = self._local_to_global(cycle[0], qubit_offset)
            for local_idx in cycle[1:]:
                target = self._local_to_global(local_idx, qubit_offset)
                self._add_native_swap(circuit, anchor, target, error_rates)

        circuit.update_quantum_state(state)

    def measure_stabilizers(
        self,
        state: QuantumState,
        stabs_type: str,
        ancilla_idx: int,
        reg_offset: int,
        p: float | NativeGateErrorRates | None = None,
        qubit_offset: int = 0,
        circuit_n_qubit: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """Measure As or Bp stabilizers with native-compiled circuits."""
        stabs = self._as_positions if stabs_type == "As" else self._bp_positions
        results: dict[tuple[int, ...], int] = {}
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)

        for i, qubits in enumerate(stabs):
            meas_circuit = QuantumCircuit(n_qubit)
            register_idx = reg_offset + i

            if stabs_type == "Bp":
                self._add_native_h_layer(meas_circuit, [ancilla_idx], error_rates)

            for target_local in qubits:
                target = self._local_to_global(target_local, qubit_offset)
                if stabs_type == "Bp":
                    self._add_native_cnot(meas_circuit, ancilla_idx, target, error_rates)
                else:
                    self._add_native_cnot(meas_circuit, target, ancilla_idx, error_rates)

            if stabs_type == "Bp":
                self._add_native_h_layer(meas_circuit, [ancilla_idx], error_rates)

            meas_circuit.add_gate(Measurement(ancilla_idx, register_idx))
            meas_circuit.update_quantum_state(state)
            results[tuple(qubits)] = state.get_classical_value(register_idx)
            self._reset_ancilla_if_needed_native(state, register_idx, ancilla_idx, error_rates)

        return results

    def _measure_all_data_destructive(
        self,
        state: QuantumState,
        reg_offset: int,
        qubit_offset: int,
        x_basis: bool,
    ) -> list[int]:
        """Destructively measure all data qubits using native-compiled basis changes."""
        n_qubit = state.get_qubit_count()
        circuit = QuantumCircuit(n_qubit)
        if x_basis:
            data_qubits = [
                self._local_to_global(local_idx, qubit_offset) for local_idx in range(self.d**2)
            ]
            self._add_native_h_layer(circuit, data_qubits, self.native_error_rates)
        for local_idx in range(self.d**2):
            global_idx = self._local_to_global(local_idx, qubit_offset)
            circuit.add_gate(Measurement(global_idx, reg_offset + local_idx))
        circuit.update_quantum_state(state)
        return [state.get_classical_value(reg_offset + local_idx) for local_idx in range(self.d**2)]


class MultiPatchSurfaceCode(_BaseMultiPatchSurfaceCode):
    """Multi-patch container whose Clifford operations are compiled to native gates."""

    def __init__(
        self,
        d: int,
        noise_model: SingleQubitNoise | NativeGateErrorRates = DepolarizingNoise,
        n_patches: int = 2,
        error_rates: NativeGateErrorRates | None = None,
    ) -> None:
        """Initialize a multi-patch native-gate compiled layout."""
        if n_patches < 2:
            raise ValueError("n_patches must be at least 2.")
        if isinstance(noise_model, NativeGateErrorRates):
            error_rates = noise_model
            noise_model = DepolarizingNoise

        self.d = d
        self.noise_model = noise_model
        self.native_error_rates = error_rates or NativeGateErrorRates()
        self.n_patches = n_patches
        self.patches: Sequence[SurfaceCode] = [
            SurfaceCode(d=d, noise_model=noise_model, error_rates=self.native_error_rates)
            for _ in range(n_patches)
        ]
        self.patch_n_qubit = self.patches[0].n_qubit()
        self.total_n_qubit = self.patch_n_qubit * n_patches
        self.matching_x: pymatching.Matching | None = None
        self.matching_z: pymatching.Matching | None = None

    def _resolve_error_rates(self, p: float | NativeGateErrorRates | None) -> NativeGateErrorRates:
        """Resolve a per-call noise argument into native gate error rates."""
        if p is None:
            return self.native_error_rates
        if isinstance(p, NativeGateErrorRates):
            return p
        return NativeGateErrorRates.uniform(float(p))

    def patch(self, patch_idx: int) -> SurfaceCode:
        """Return the native SurfaceCode instance for one patch."""
        self._validate_patch_index(patch_idx)
        return self.patches[patch_idx]

    def _build_transversal_CNOT_circuit(
        self, control_patch: int, target_patch: int, p: float = 0.0
    ) -> QuantumCircuit:
        """Build a noiseless native-compiled transversal CNOT circuit.

        ``p`` is accepted only to keep this override's signature compatible with
        the base class; native noise is injected through ``NativeGateErrorRates``
        via ``apply_transversal_CNOT`` instead, since this override is not
        currently called from anywhere in this class.
        """
        circuit = QuantumCircuit(self.total_n_qubit)
        control_offset = self.patch_offset(control_patch)
        target_offset = self.patch_offset(target_patch)
        native_patch = self.patches[control_patch]
        for local_idx in range(self.d**2):
            native_patch._add_native_cnot(
                circuit,
                control_offset + local_idx,
                target_offset + local_idx,
                NativeGateErrorRates(),
            )
        return circuit

    def apply_transversal_CNOT(
        self,
        state: QuantumState,
        control_patch: int,
        target_patch: int,
        p: float | NativeGateErrorRates | None = None,
    ) -> None:
        """Apply a native-compiled transversal CNOT between two patches."""
        self._validate_patch_index(control_patch)
        self._validate_patch_index(target_patch)
        if control_patch == target_patch:
            raise ValueError("control_patch and target_patch must be different.")

        error_rates = self._resolve_error_rates(p)
        circuit = QuantumCircuit(self.total_n_qubit)
        control_offset = self.patch_offset(control_patch)
        target_offset = self.patch_offset(target_patch)
        native_patch = self.patches[control_patch]
        for local_idx in range(self.d**2):
            control_idx = control_offset + local_idx
            target_idx = target_offset + local_idx
            native_patch._add_native_cnot(circuit, control_idx, target_idx, error_rates)
        circuit.update_quantum_state(state)
