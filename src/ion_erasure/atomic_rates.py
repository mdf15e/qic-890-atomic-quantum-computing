"""Spontaneous-scattering probabilities during a single-loop calcium-43 ion gate."""

from dataclasses import dataclass
from math import isfinite, pi, sqrt

from scipy.constants import c
from scipy.optimize import brentq, minimize_scalar

# Level energies in inverse centimeters, relative to the ground state (Ca II).
P_HALF = 25191.518
P_THREE_HALVES = 25414.414
FINE_STRUCTURE = 2 * pi * c * 100 * (P_THREE_HALVES - P_HALF)
DECAY_RATE = 1 / 6.924e-9
LAMB_DICKE = 0.05


@dataclass(frozen=True)
class IonRates:
    """Mutually exclusive probabilities on one ion during a two-ion gate."""

    bit: float
    phase: float
    leakage: float  # Undetected leakage only.
    erasure: float

    @property
    def total(self) -> float:
        """Return the probability of any scattering fault on the ion."""
        return self.bit + self.phase + self.leakage + self.erasure


def scattering(encoding: str, ratio: float) -> IonRates:
    """Evaluate the per-gate rates at positive detuning in fine-structure units."""
    if encoding not in {"ground", "metastable"}:
        raise ValueError("encoding must be ground or metastable")
    delta = ratio * FINE_STRUCTURE
    if not 0 < delta < 2 * pi * c * 100 * (P_THREE_HALVES - 13710.89):
        raise ValueError("detuning outside the open optical channels")
    if encoding == "ground" and ratio >= 1:
        raise ValueError("ground detuning must lie between the two resonances")
    r1, r2, r3 = (
        branch * (1 - delta / (2 * pi * c * 100 * (P_THREE_HALVES - level))) ** 3
        for branch, level in [(0.9347, 0), (0.0066, 13650.20), (0.0587, 13710.89)]
    )
    scale = pi * DECAY_RATE / (LAMB_DICKE * delta)
    if encoding == "ground":
        bit = scale * r1 / (3 * (1 - ratio))
        leakage = bit + 2 * scale * (
            r2 * (1 - 2 * ratio + 6 * ratio**2) / (1 - ratio) + r3 * (1 - ratio)
        )
        return IonRates(bit, 0.0, leakage, 0.0)
    scale /= 2 * sqrt(7 / 220)
    return IonRates(
        scale * (7 / 165) * r3,
        scale * 0.0035 * r3,
        scale * 0.3904 * r3,
        scale * (29 / 55) * (r1 + r2),
    )


def match_gate_rate(encoding: str, probability: float) -> tuple[float, IonRates]:
    """Match the probability of at least one fault, using the low-detuning ground branch."""
    if encoding not in {"ground", "metastable"} or not 0 <= probability < 1:
        raise ValueError("choose a supported encoding and a gate probability in [0, 1)")
    if probability == 0:
        return 0.0, IonRates(0, 0, 0, 0)
    target = probability / (1 + sqrt(1 - probability))

    def difference(ratio: float) -> float:
        """Compare the calculated per-ion probability to the target."""
        return scattering(encoding, ratio).total - target

    upper = 1.0  # Sweep up to one fine-structure splitting for metastable ions.
    if encoding == "ground":
        upper = minimize_scalar(difference, bounds=(1e-8, 1 - 1e-8), method="bounded").x
    if not isfinite(upper) or difference(upper) > 0:
        raise ValueError(f"{probability:g} is below the supported {encoding} gate rate")
    ratio = brentq(difference, 1e-8, upper, xtol=1e-15)
    return ratio, scattering(encoding, ratio)
