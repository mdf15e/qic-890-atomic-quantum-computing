"""Convert independent scattering events on two ions into a flagged CNOT channel."""

from dataclasses import dataclass
from functools import cache
from math import isfinite, pi, sin

import numpy as np
from scipy.integrate import quad

from .atomic_rates import IonRates

# Integer labels follow Stim's I, X, Y, Z order. XOR multiplies Paulis modulo phase.
# Post-MS rotations map X,Y,Z to Z,X,Y (control) and X,Z,Y (target).
CONTROL = (0, 3, 1, 2)
TARGET = (0, 1, 3, 2)


@dataclass(frozen=True)
class GateNoise:
    """Probability of a shared flag and the two-ion Pauli law conditional on no flag."""

    flag: float
    paulis: tuple[float, ...]  # II, IX, IY, IZ, XI, ..., ZZ.


@cache
def partner_flip() -> float:
    """Average the partner's flip probability over uniform leakage times in one loop."""

    def probability(u: float) -> float:
        """Return the spin-flip probability at fractional pulse time u."""
        return sin(pi * u / 4 - sin(2 * pi * u) / 8) ** 2

    return float(quad(probability, 0, 1)[0])


def ion_faults(rates: IonRates) -> np.ndarray:
    """Return unflagged MS-frame probabilities, with the scattering ion indexed first."""
    table = np.zeros((4, 4))
    table[0, 0] = 1 - rates.total
    table[1, 0] = rates.bit  # Represent the Raman bit-flip category by X.
    r = 0.1349  # Mean extra single-spin X probability following a phase flip.
    for own_x, other_x, weight in [(0, 0, 0.5 - r), (1, 0, r), (0, 1, r), (1, 1, 0.5 - r)]:
        table[3 ^ own_x, other_x] += rates.phase * weight
    table[:, 0] += rates.leakage * (1 - partner_flip()) / 4
    table[:, 1] += rates.leakage * partner_flip() / 4
    return table


def cnot_noise(rates: IonRates) -> GateNoise:
    """Compose both ions' faults and conjugate through the ideal final rotations."""
    if not all(isfinite(p) and p >= 0 for p in vars(rates).values()) or rates.total > 1:
        raise ValueError("invalid probabilities for one ion")
    flag = rates.erasure * (2 - rates.erasure)
    if rates.erasure == 1:
        return GateNoise(1, (1.0,) + (0.0,) * 15)
    local = ion_faults(rates) / (1 - rates.erasure)
    result = np.zeros(16)
    for c1, t1 in np.ndindex(4, 4):
        for c2, t2 in np.ndindex(4, 4):
            output = 4 * CONTROL[c1 ^ c2] + TARGET[t1 ^ t2]
            result[output] += local[c1, t1] * local[t2, c2]
    return GateNoise(flag, tuple(result))
