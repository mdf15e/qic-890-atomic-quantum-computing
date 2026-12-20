"""Verify circuit-fault columns by directly injecting Paulis in Stim."""

import numpy as np
import pytest
import stim

from ion_erasure.circuits.fault_matrix import fault_matrix
from ion_erasure.experiment import ideal_memory


def inject(c: stim.Circuit, gate: int, pair: str) -> stim.Circuit:
    """Apply the chosen Pauli pair immediately after a numbered CNOT."""
    out = stim.Circuit()
    for op in c:
        out.append(op)
        if op.name == "CX":
            targets = op.targets_copy()
            if 0 <= gate < len(targets) // 2:
                for j, p in enumerate(pair):
                    if p != "I":
                        out.append(p + "_ERROR", [targets[2 * gate + j]], 1.0)
            gate -= len(targets) // 2
    return out


@pytest.mark.parametrize(
    ("family", "name"), [("bb", "72_12_6"), ("mitten", "150_30_10"), ("surface", "9_1_3")]
)
def test_columns(family: str, name: str) -> None:
    """Compare single and joint flips in different rounds, including Y and Z."""
    c = ideal_memory(family, name, 2)
    f = fault_matrix(c)
    for i, pair in enumerate(["XI", "IX", "XX", "YZ", "ZZ", "YX", "ZY", "IX", "XI"]):
        gate = (len(f.columns) - 1) * i // 8
        det, obs = (
            inject(c, gate, pair)
            .compile_detector_sampler(seed=12)
            .sample(1, separate_observables=True)
        )
        index = int(pair[0] in "XY") + 2 * int(pair[1] in "XY")
        mask = f.masks[f.columns[gate, index - 1]] if index else 0
        actual = np.concatenate([obs[0], det[0, f.detector_ids]])
        assert mask == int.from_bytes(np.packbits(actual, bitorder="little").tobytes(), "little")
