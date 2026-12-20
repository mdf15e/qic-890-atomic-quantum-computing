"""Check the decoder on known faults and after changing the erasure pattern."""

import numpy as np
import pytest

from ion_erasure.atomic_rates import match_gate_rate
from ion_erasure.circuits.fault_matrix import fault_matrix
from ion_erasure.decoders.bp_osd import Decoder
from ion_erasure.experiment import ideal_memory
from ion_erasure.gate_noise import cnot_noise


@pytest.mark.parametrize("order", [0, 2])
def test_single_fault(order: int) -> None:
    """Correct every single output mechanism of a small logical Z memory."""
    f = fault_matrix(ideal_memory("surface", "9_1_3", 3))
    noise = cnot_noise(match_gate_rate("metastable", 0.01)[1])
    decoder = Decoder(f, noise, order=order)
    for syn, logical in zip(f.checks.toarray().T, f.logical.toarray().T, strict=True):
        assert np.array_equal(decoder.predict(syn, decoder.clear), logical)


def test_unflagged_reset() -> None:
    """Restore the physical baseline after a flagged shot even across empty syndromes."""
    f = fault_matrix(ideal_memory("surface", "9_1_3", 3))
    noise = cnot_noise(match_gate_rate("metastable", 0.01)[1])
    decoder = Decoder(f, noise, iterations=1)
    syn = f.checks.toarray()[:, 0]
    baseline = decoder.predict(syn, decoder.clear)
    decoder.predict(syn, ~decoder.clear)
    assert not np.allclose(decoder.engine.error_channel, decoder.base)
    decoder.predict(syn * 0, decoder.clear)
    assert np.array_equal(decoder.predict(syn, decoder.clear), baseline)
    np.testing.assert_allclose(decoder.engine.error_channel, decoder.base)


@pytest.mark.parametrize("encoding", ["ground", "metastable"])
def test_package_reference(encoding: str) -> None:
    """Check packed OSD-0 against the package implementation on the same BB shots."""
    from ldpc import BpOsdDecoder

    from ion_erasure.circuits.sampling import sample

    circuit = ideal_memory("bb", "72_12_6", 2)
    f = fault_matrix(circuit)
    noise = cnot_noise(match_gate_rate(encoding, 0.02)[1])
    candidate = Decoder(f, noise, iterations=8)
    reference = BpOsdDecoder(
        f.checks,
        error_channel=candidate.base.tolist(),
        max_iter=8,
        bp_method="minimum_sum",
        ms_scaling_factor=0.8,
        schedule="parallel",
        input_vector_type="syndrome",
        osd_method="OSD_0",
        osd_order=0,
    )
    for batch in sample(circuit, f, noise, 128, 32):
        for syn, flags in zip(batch.syndrome, batch.flags, strict=True):
            reference.update_channel_probs(
                candidate.priors.probabilities(flags, len(candidate.base))
            )
            correction = reference.decode(syn)
            np.testing.assert_array_equal((f.checks @ correction) % 2, syn)
            np.testing.assert_array_equal(
                candidate.predict(syn, flags), (f.logical @ correction) % 2
            )
    assert candidate.fallbacks > 0
