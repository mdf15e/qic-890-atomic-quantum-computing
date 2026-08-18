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
        self._prepare_logical_state_by_circuit_layers(
            state=state,
            p=self._resolve_legacy_layer_p(p),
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
        """Prepare logical |+> with native-compiled circuit layers."""
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("Circuit-based preparation supports odd code distance d >= 3.")
        n_qubit = self.total_n_qubit if circuit_n_qubit is None else circuit_n_qubit
        error_rates = self._resolve_error_rates(p)

        init_circuit = QuantumCircuit(n_qubit)
        init_targets = [
            self._local_to_global(local_idx, qubit_offset) for local_idx in range(self.d**2)
        ]
        self._add_native_h_layer(init_circuit, init_targets, error_rates)
        init_circuit.update_quantum_state(state)

        self._prepare_logical_state_by_circuit_layers(
            state=state,
            p=self._resolve_legacy_layer_p(p),
            qubit_offset=qubit_offset,
            circuit_n_qubit=circuit_n_qubit,
            local_mapper=self._map_local_to_as_dual,
            reverse_cnot=True,
        )
        return {tuple(as_pos): 0 for as_pos in self._as_positions}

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
