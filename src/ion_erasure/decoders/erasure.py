"""Condition a binary detector model on the flagged CNOTs of each shot."""

import numpy as np

from ..gate_noise import GateNoise


def flip_rates(noise: GateNoise) -> np.ndarray:
    """Factor the Z-memory marginal exactly into independent XI, IX and XX draws.

    The three moments E[(-1)^control], E[(-1)^target], E[(-1)^(control+target)]
    are products of the biases 1-2p of the corresponding independent draws.
    Solving those three equations retains the shared XX component.
    """
    channel = np.asarray(noise.paulis).reshape(4, 4)
    sign = np.array([1, -1, -1, 1])
    moments = np.array(
        [sign @ channel @ abs(sign), abs(sign) @ channel @ sign, sign @ channel @ sign]
    )
    if np.any(moments <= 0):
        raise ValueError("nonpositive Pauli bias")
    a, b, c = np.log(moments)
    rates = -np.expm1(np.array([a + c - b, b + c - a, a + b - c]) / 2) / 2
    if np.any(rates < -1e-12):
        raise ValueError("the channel does not admit independent binary mechanisms")
    return rates.clip(0, 0.5)


class Priors:
    """Merge equal detector and logical signatures using XOR probabilities."""

    def __init__(self, columns: np.ndarray, noise: GateNoise, flag_prior: float):
        """Cache the combined log bias for unflagged gates."""
        if not 0 < flag_prior <= 0.5:
            raise ValueError("flag prior must be in (0, 0.5]")
        self.columns = columns
        self.prior = flag_prior
        self.bias = np.log1p(-2 * flip_rates(noise))
        # Index max(columns) is the silent sentinel only when present.
        self.base = np.zeros(int(columns.max()) + 1)
        for ids, bias in zip(columns.T, self.bias, strict=True):
            self.base += np.bincount(ids, minlength=len(self.base)) * bias

    def probabilities(self, flags: np.ndarray, width: int) -> np.ndarray:
        """Replace the flagged gates by independent flips of the two outputs."""
        log_bias = self.base.copy()
        if flags.any():
            hits = self.columns[flags]
            for ids, bias in zip(hits.T, self.bias, strict=True):
                np.add.at(log_bias, ids, -bias)
            if self.prior == 0.5:
                log_bias[hits[:, :2]] = -np.inf
            else:
                np.add.at(log_bias, hits[:, :2].ravel(), np.log1p(-2 * self.prior))
        # Keep absent mechanisms numerically finite for the min-sum implementation.
        return (-np.expm1(log_bias[:width]) / 2).clip(1e-15, 0.5)
