"""Decode logical Z memories by belief propagation with ordered statistics fallback."""

import numpy as np
from ldpc import BpDecoder, BpOsdDecoder

from ..circuits.fault_matrix import FaultMatrix
from ..gate_noise import GateNoise
from .erasure import Priors
from .osd import osd_zero


class Decoder:
    """Reuse one sparse BP-OSD graph across shots, refreshing conditional priors."""

    def __init__(
        self,
        faults: FaultMatrix,
        noise: GateNoise,
        flag_prior: float = 0.499,
        iterations: int = 20,
        order: int = 0,
    ):
        """Select OSD-0 or a combination sweep with a positive search order."""
        h = faults.checks
        if iterations < 1 or not 0 <= order <= h.shape[1] - h.shape[0]:
            raise ValueError("invalid BP iterations or OSD order")
        self.faults = faults
        self.priors = Priors(faults.columns, noise, flag_prior)
        self.clear = np.zeros(len(faults.columns), dtype=bool)
        self.base = self.priors.probabilities(self.clear, h.shape[1])
        self.dirty = False
        self.fallbacks = 0
        self.order = order
        kwargs = dict(
            error_channel=self.base.tolist(),
            max_iter=iterations,
            bp_method="minimum_sum",
            ms_scaling_factor=0.8,
            schedule="parallel",
            input_vector_type="syndrome",
        )
        self.engine: BpDecoder | BpOsdDecoder
        if order:
            self.engine = BpOsdDecoder(h, **kwargs, osd_method="OSD_CS", osd_order=order)
        else:
            self.engine = BpDecoder(h, **kwargs)

    def predict(self, syndrome: np.ndarray, flags: np.ndarray) -> np.ndarray:
        """Predict logical flips given only measured comparisons and flag locations."""
        f = self.faults
        if not syndrome.any():
            return np.zeros(f.logical.shape[0], dtype=bool)
        if flags.any():
            self.engine.update_channel_probs(self.priors.probabilities(flags, len(self.base)))
            self.dirty = True
        elif self.dirty:
            self.engine.update_channel_probs(self.base)
            self.dirty = False
        correction = self.engine.decode(np.ascontiguousarray(syndrome, dtype=np.uint8))
        if not self.engine.converge:
            self.fallbacks += 1
            if not self.order:
                return osd_zero(syndrome, self.engine.log_prob_ratios, f.masks, f.logical.shape[0])
            if np.any((f.checks @ correction) % 2 != syndrome):
                raise RuntimeError("OSD correction violates detector constraints")
        return ((f.logical @ correction) % 2).astype(bool)
