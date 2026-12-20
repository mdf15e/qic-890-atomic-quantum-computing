"""Construct ideal logical Z memories with one syndrome ion per check."""

import numpy as np
import stim

from ..codes.css import CSSCode


def css_memory(code: CSSCode, rounds: int) -> stim.Circuit:
    """Prepare logical zeros and compare consecutive check outcomes including readout."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    circuit = stim.Circuit()
    n = code.hx.shape[1]
    nx, nz = len(code.hx), len(code.hz)
    circuit.append("R", range(n))
    for r in range(rounds):
        circuit.append("RX", range(n, n + nx))
        circuit.append("R", range(n + nx, n + nx + nz))
        for layer in code.layers:
            circuit.append("TICK")
            circuit.append("CX", [q for pair in layer for q in pair])
        circuit.append("TICK")
        circuit.append("MX", range(n, n + nx))
        circuit.append("M", range(n + nx, n + nx + nz))
        for i in range(-nx - nz if r else -nz, 0):
            rec = [stim.target_rec(i)]
            if r:
                rec.append(stim.target_rec(i - nx - nz))
            circuit.append("DETECTOR", rec)
    circuit.append("M", range(n))
    for i, check in enumerate(code.hz):
        circuit.append("DETECTOR", [stim.target_rec(i - n - nz), *readout(check)])
    for i, logical in enumerate(code.lz):
        circuit.append("OBSERVABLE_INCLUDE", readout(logical), i)
    circuit.detector_error_model()
    return circuit


def readout(row: np.ndarray) -> list[stim.GateTarget]:
    """Select the last data measurements on the support of a Z operator."""
    return [stim.target_rec(int(i) - len(row)) for i in np.flatnonzero(row)]
