"""Check CSS stabilizers, logical pairs and two-qubit schedules over GF(2)."""

from dataclasses import dataclass

import numpy as np

Layer = list[tuple[int, int]]


def reduce_rows(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return binary reduced row echelon form and pivot columns."""
    a = matrix.astype(np.uint8, copy=True)
    pivots: list[int] = []
    for col in range(a.shape[1]):
        row = len(pivots)
        hits = np.flatnonzero(a[row:, col])
        if not hits.size:
            continue
        other = row + hits[0]
        a[[row, other]] = a[[other, row]]
        mask = a[:, col].astype(bool)
        mask[row] = False
        a[mask] ^= a[row]
        pivots.append(col)
    return a, pivots


def quotient(checks: np.ndarray, stabilizers: np.ndarray) -> np.ndarray:
    """Extend the stabilizer basis to the check kernel and return the extra rows."""
    rows, pivots = reduce_rows(checks)
    free = np.setdiff1d(np.arange(checks.shape[1]), pivots)
    kernel = np.eye(checks.shape[1], dtype=np.uint8)[free]
    kernel[:, pivots] = rows[: len(pivots), free].T
    _, selected = reduce_rows(np.vstack((stabilizers, kernel)).T)
    return kernel[[i - len(stabilizers) for i in selected if i >= len(stabilizers)]]


def logical_pair(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use deterministic kernel representatives for Z and dualize the X basis."""
    lx, lz = quotient(hz, hx), quotient(hx, hz)
    k = len(lz)
    rows, pivots = reduce_rows(np.hstack(((lx @ lz.T) % 2, lx)))
    if pivots != list(range(k)):
        raise ValueError("singular logical pairing")
    return rows[:, k:], lz


@dataclass
class CSSCode:
    """Data first, then X ancillas and Z ancillas in check row order."""

    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    layers: list[Layer]

    def __post_init__(self) -> None:
        """Reject inconsistent matrices, incomplete schedules and colliding gates."""
        n, k = self.hx.shape[1], len(self.lz)
        for a in (self.hx, self.hz, self.lx, self.lz):
            if a.ndim != 2 or a.shape[1] != n or not np.isin(a, [0, 1]).all():
                raise ValueError("expected binary matrices of equal width")
        if n - sum(len(reduce_rows(h)[1]) for h in (self.hx, self.hz)) != k:
            raise ValueError("incorrect logical dimension")
        if any(
            np.any((x @ z.T) % 2)
            for x, z in [(self.hx, self.hz), (self.lx, self.hz), (self.hx, self.lz)]
        ):
            raise ValueError("noncommuting checks or logical operators")
        if not np.array_equal((self.lx @ self.lz.T) % 2, np.eye(k)):
            raise ValueError("logical operators must form conjugate pairs")
        gates = [(n + i, j) for i, j in zip(*self.hx.nonzero())]
        gates.extend((j, n + len(self.hx) + i) for i, j in zip(*self.hz.nonzero()))
        for layer in self.layers:
            if len({q for pair in layer for q in pair}) != 2 * len(layer):
                raise ValueError("overlapping CNOTs within one layer")
        if sorted(gates) != sorted(pair for layer in self.layers for pair in layer):
            raise ValueError("wrong CNOT direction or missing check incidence")
