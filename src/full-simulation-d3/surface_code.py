"""Evolve a distance-three rotated logical Z memory with eight syndrome ions."""

import numpy as np
import stim
from qulacs import QuantumState
from qulacs.gate import CNOT, H
from qulacs.state import drop_qubit, tensor_product

from .noise import Fault, apply_faulty_cnot


class SurfaceCode:
    """Keep the stabilizer schedule and measurement ordering of the Stim memory."""

    distance = 3
    rounds = 3

    def __init__(self) -> None:
        """Map sparse Stim indices to nine low data bits and eight high ancilla bits."""
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=self.distance, rounds=self.rounds
        ).flattened()
        self.converter = circuit.compile_m2d_converter()
        steps = [
            (op.name, [q.value for q in op.targets_copy()])
            for op in circuit
            if op.name not in ("QUBIT_COORDS", "TICK", "DETECTOR", "OBSERVABLE_INCLUDE")
        ]
        data = steps[-1][1]
        ancillas = next(ids for op, ids in steps if op == "MR")
        mapping = {q: i for i, q in enumerate(data + ancillas)}
        self.n_data = len(data)
        self.ancillas = [mapping[q] for q in ancillas]
        self.blank = QuantumState(len(ancillas))
        width = 7  # H, four CX layers, H, measure/reset
        first = steps[1 : 1 + width]
        if (
            [op for op, _ in first] != ["H", "CX", "CX", "CX", "CX", "H", "MR"]
            or first[0] != first[-2]
            or steps[1:-1] != first * self.rounds
            or steps[0][0] != "R"
            or steps[-1][0] != "M"
            or set(steps[0][1]) != set(mapping)
            or (len(data), len(ancillas), len(mapping)) != (9, 8, 17)
        ):
            raise ValueError("unexpected rotated memory schedule")
        self.hadamards = [H(mapping[q]) for q in first[0][1]]
        self.pairs = [
            (mapping[c], mapping[t])
            for _, ids in first[1:5]
            for c, t in zip(ids[::2], ids[1::2], strict=True)
        ]
        self.cnots = [CNOT(c, t) for c, t in self.pairs]
        self.num_gates = self.rounds * len(self.pairs)

    def n_qubit(self) -> int:
        """Count data and syndrome ions in the state vector."""
        return self.n_data + len(self.ancillas)

    def measure_stabilizers(
        self,
        state: QuantumState,
        offset: int,
        faults: dict[int, Fault],
        mode: str,
        rng: np.random.Generator,
    ) -> list[int]:
        """Execute one round and project only the syndrome register before reinitializing it."""
        for h in self.hadamards:
            h.update_quantum_state(state)
        for index, cnot in enumerate(self.cnots):
            fault = faults.get(offset + index)
            if fault is None:
                cnot.update_quantum_state(state)
            else:
                c, t = self.pairs[index]
                apply_faulty_cnot(state, c, t, fault, mode, rng)
        for h in self.hadamards:
            h.update_quantum_state(state)

        # Discard the data bits of the sample. Conditional data amplitudes remain coherent.
        sample = state.sampling(1, int(rng.integers(2**32)))[0]
        outcomes = [(sample >> q) & 1 for q in self.ancillas]
        data = drop_qubit(state, self.ancillas, outcomes)
        data.normalize(data.get_squared_norm())
        state.load(tensor_product(self.blank, data))
        return outcomes

    def measure_logical_z_destructive(
        self, state: QuantumState, rng: np.random.Generator
    ) -> list[int]:
        """Read out the nine physical Z bits for final parity comparisons and logical Z."""
        sample = state.sampling(1, int(rng.integers(2**32)))[0]
        return [(sample >> q) & 1 for q in range(self.n_data)]

    def shot(self, faults: dict[int, Fault], mode: str, seed: int) -> tuple[np.ndarray, bool]:
        """Prepare zero, sample three rounds and return detector bits and the raw logical flip."""
        if mode not in ("pauli", "interrupted"):
            raise ValueError("unknown leakage model")
        if any(i < 0 or i >= self.num_gates for i in faults):
            raise ValueError("invalid CNOT index")
        rng = np.random.default_rng(seed)
        state = QuantumState(self.n_qubit())
        record = []
        for r in range(self.rounds):
            record.extend(self.measure_stabilizers(state, r * len(self.pairs), faults, mode, rng))
        record.extend(self.measure_logical_z_destructive(state, rng))
        syndrome, logical = self.converter.convert(
            measurements=np.asarray([record], dtype=bool), separate_observables=True
        )
        return syndrome[0], bool(logical[0, 0])
