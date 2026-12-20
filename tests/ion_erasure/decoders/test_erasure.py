"""Verify binary factorization, signature merging and conditioned priors."""

import numpy as np
import pytest

from ion_erasure.atomic_rates import match_gate_rate
from ion_erasure.decoders.erasure import Priors, flip_rates
from ion_erasure.gate_noise import cnot_noise


@pytest.mark.parametrize("enc", ["ground", "metastable"])
@pytest.mark.parametrize("p", [0, 0.003, 0.01, 0.04, 0.08])
def test_exact_marginal(enc: str, p: float) -> None:
    """Enumerate all eight independent draws and compare with all sixteen Paulis."""
    noise = cnot_noise(match_gate_rate(enc, p)[1])
    rates = flip_rates(noise)
    expected = np.zeros(4)
    actual = np.zeros(4)
    for i, v in enumerate(noise.paulis):
        expected[int(i // 4 in (1, 2)) + 2 * int(i % 4 in (1, 2))] += v
    for bits in np.ndindex(2, 2, 2):
        a, b, c = bits
        actual[(a ^ c) + 2 * (b ^ c)] += np.prod(np.where(bits, rates, 1 - rates))
    assert np.allclose(expected, actual, atol=1e-14, rtol=0)


def test_merged_priors() -> None:
    """Compare per-shot XOR probabilities to explicit products including duplicate effects."""
    noise = cnot_noise(match_gate_rate("metastable", 0.02)[1])
    ids = np.array([[0, 1, 2], [2, 0, 1], [0, 3, 0], [3, 2, 2]])
    for p in [0.499, 0.5]:
        priors = Priors(ids, noise, p)
        for mask in np.ndindex(2, 2, 2, 2):
            expected = np.ones(4)
            for flagged, gates in zip(mask, ids, strict=True):
                for i, rate in zip(gates, [p, p, 0] if flagged else flip_rates(noise), strict=True):
                    expected[i] *= 1 - 2 * rate
            assert np.allclose(
                priors.probabilities(np.array(mask, bool), 3), (1 - expected[:3]) / 2
            )
