"""Propagate CNOT output flips through a CSS Z memory, including all logical bits."""

from dataclasses import dataclass

import numpy as np
import stim
from scipy.sparse import csc_matrix


@dataclass
class FaultMatrix:
    """Each gate maps XI, IX, XX to column IDs. The last ID denotes no effect."""

    checks: csc_matrix
    logical: csc_matrix
    detector_ids: np.ndarray
    columns: np.ndarray
    masks: list[int]


def signature_matrix(masks: list[int], offset: int, rows: int) -> csc_matrix:
    """Expand packed binary signatures into one sparse column per mechanism."""
    indices = []
    offsets = [0]
    for value in masks:
        bits = (value >> offset) & ((1 << rows) - 1)
        while bits:
            indices.append((bits & -bits).bit_length() - 1)
            bits &= bits - 1
        offsets.append(len(indices))
    return csc_matrix(
        (np.ones(len(indices), dtype=np.uint8), indices, offsets), shape=(rows, len(masks))
    )


def fault_matrix(circuit: stim.Circuit) -> FaultMatrix:
    """Keep all comparisons sensitive to X faults and merge identical (H,L) columns."""
    tick = 0
    sites: dict[tuple[int, int], int] = {}
    for op in circuit.flattened():
        if op.name == "TICK":
            tick += 1
        if op.name == "CX":
            for q in op.targets_copy():
                key = tick, q.value
                if key in sites:
                    raise ValueError("expected disjoint CNOTs between ticks")
                sites[key] = len(sites)
    k = circuit.num_observables
    effects = [0] * len(sites)
    regions = circuit.detecting_regions(ticks={t for t, _ in sites})
    detectors: list[int] = []
    # A detector contributes to the bit-flip sector iff some output X anticommutes.
    for target, by_time in regions.items():
        touched = []
        for t, sensitivity in by_time.items():
            for q in sensitivity.pauli_indices("YZ"):
                index = sites.get((t, q))
                if index is not None:
                    touched.append(index)
        if target.is_logical_observable_id():
            mask = 1 << target.val
        elif touched:
            mask = 1 << (k + len(detectors))
            detectors.append(target.val)
        else:
            continue
        for index in touched:
            effects[index] |= mask
    pairs = list(zip(effects[::2], effects[1::2], strict=True))
    triples = [(x, y, x ^ y) for x, y in pairs]
    masks = list(dict.fromkeys(v for triple in triples for v in triple if v))
    if not masks or any((v >> k) == 0 for v in masks):
        raise ValueError("empty circuit or undetectable single-gate logical fault")
    ids = {v: i for i, v in enumerate(masks)}
    ids[0] = len(masks)
    cols = np.array([[ids[v] for v in triple] for triple in triples], dtype=np.int32)
    return FaultMatrix(
        signature_matrix(masks, k, len(detectors)),
        signature_matrix(masks, 0, k),
        np.array(detectors),
        cols,
        masks + [0],
    )
