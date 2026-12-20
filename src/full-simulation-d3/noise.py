"""Sample shared ion faults for the two descriptions of an interrupted CNOT."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from qulacs import QuantumState
from qulacs.gate import CNOT, X, Y, Z

from src.ion_erasure.atomic_rates import IonRates
from src.ion_erasure.gate_noise import CONTROL, TARGET, ion_faults, partner_flip

from .leakage import interrupt_cnot, replace_ion


class Event(IntEnum):
    """Mutually exclusive outcomes on one participating ion."""

    NONE = 0
    BIT = 1
    PHASE = 2
    LEAK = 3
    FLAG = 4


@dataclass(frozen=True)
class Fault:
    """Store output Paulis and the side (0 control, 1 target) of a single hidden leak."""

    paulis: tuple[int, int] = (0, 0)
    flagged: bool = False
    side: int | None = None
    fraction: float = 1.0
    partner_x: bool = False


# Row and column index the MS-frame Pauli on the scattering ion and its partner.
PHASE_LAW = ion_faults(IonRates(0, 1, 0, 0)).ravel()


def gate_fault(events: tuple[Event, Event], rng: np.random.Generator) -> Fault:
    """Draw a joint fault, including an independent Pauli fault on a surviving ion."""
    if Event.FLAG in events or events == (Event.LEAK, Event.LEAK):
        # Either case replaces both outputs. Only a detected leak alerts the decoder.
        pair = divmod(int(rng.integers(16)), 4)
        return Fault(pair, flagged=Event.FLAG in events)

    symbols = [0, 0]
    for side, event in enumerate(events):
        if event == Event.BIT:
            symbols[side] ^= 1
        elif event == Event.PHASE:
            own, other = divmod(int(rng.choice(16, p=PHASE_LAW)), 4)
            symbols[side] ^= own
            symbols[1 - side] ^= other

    paulis = (CONTROL[symbols[0]], TARGET[symbols[1]])
    if Event.LEAK not in events:
        return Fault(paulis)
    return Fault(
        paulis,
        side=events.index(Event.LEAK),
        fraction=rng.random(),
        partner_x=rng.random() < partner_flip(),
    )


def sample_faults(rates: IonRates, gates: int, rng: np.random.Generator) -> dict[int, Fault]:
    """Draw independent ion events and retain gate indices in the Stim schedule."""
    cutoffs = np.cumsum([rates.bit, rates.phase, rates.leakage, rates.erasure])
    outcomes = (Event.BIT, Event.PHASE, Event.LEAK, Event.FLAG, Event.NONE)
    draw = rng.random((gates, 2))
    locations = np.flatnonzero((draw < cutoffs[-1]).any(axis=1))
    faults = {}
    for index in locations:
        left, right = np.searchsorted(cutoffs, draw[index], side="right")
        events = outcomes[left], outcomes[right]
        faults[int(index)] = gate_fault(events, rng)
    return faults


def apply_faulty_cnot(
    state: QuantumState,
    control: int,
    target: int,
    fault: Fault,
    mode: str,
    rng: np.random.Generator,
) -> None:
    """Apply one faulty CNOT, using only one propagation model for a hidden leak."""
    if mode not in ("interrupted", "pauli"):
        raise ValueError("unknown leakage model")
    ions = (control, target)
    if fault.side is None:
        CNOT(control, target).update_quantum_state(state)
    elif mode == "interrupted":
        interrupt_cnot(state, control, target, ions[fault.side], fault.fraction, rng)
    else:
        CNOT(control, target).update_quantum_state(state)
        replace_ion(state, ions[fault.side], rng)
        if fault.partner_x:
            # X at the end of the pulse propagates to Z on the control or X on the target.
            flip = X(target) if fault.side == 0 else Z(control)
            flip.update_quantum_state(state)

    # Simultaneous non-leakage faults retain the same output Pauli in both models.
    for ion, symbol in zip(ions, fault.paulis, strict=True):
        if symbol:
            (X, Y, Z)[symbol - 1](ion).update_quantum_state(state)
