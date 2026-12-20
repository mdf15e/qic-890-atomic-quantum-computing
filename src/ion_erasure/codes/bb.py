"""Bivariate bicycle memories from arXiv:2308.07915, Table 3 and Eq. (9)."""

import numpy as np

from .css import CSSCode, Layer, logical_pair

INSTANCES = {"72_12_6": (6, 6), "144_12_12": (12, 6)}


def bicycle(instance: str) -> CSSCode:
    """Build Hx=[A B], Hz=[B^T A^T] and the seven entangling layers."""
    ell, m = INSTANCES[instance]
    size = ell * m
    grid = np.arange(size).reshape(ell, m)
    # Rows of the six monomial permutations in polynomial order.
    a1, a2, a3, b1, b2, b3 = [
        np.roll(grid, -power, axis=axis).ravel()
        for axis, power in [(0, 3), (1, 1), (1, 2), (1, 3), (0, 1), (0, 2)]
    ]
    eye = np.eye(size, dtype=np.uint8)
    a = eye[a1] ^ eye[a2] ^ eye[a3]
    b = eye[b1] ^ eye[b2] ^ eye[b3]
    hx, hz = np.hstack((a, b)), np.hstack((b.T, a.T))

    def gates(src: int, dst: int, perm: np.ndarray) -> Layer:
        """Connect the rows of one register to the permuted columns of another."""
        return [(src * size + i, dst * size + int(j)) for i, j in enumerate(perm)]

    # Registers in local indexing order are left, right, X check, Z check.
    layers = [
        gates(1, 3, a1),
        gates(2, 0, a2) + gates(1, 3, a3),
        gates(2, 1, b2) + gates(0, 3, b1),
        gates(2, 1, b1) + gates(0, 3, b2),
        gates(2, 1, b3) + gates(0, 3, b3),
        gates(2, 0, a1) + gates(1, 3, a2),
        gates(2, 0, a3),
    ]
    return CSSCode(hx, hz, *logical_pair(hx, hz), layers)
