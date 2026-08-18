import numpy as np
import pytest

from src.simulations.logical.logical_bell import (
    _apply_physical_readout_flips_to_parity,
    logical_bell_estimate_from_counts,
    measure_logical_bell_outcome,
)


class _FakePatch:
    """Record logical parity calls for Bell-readout tests."""

    def __init__(self, z_bit: int = 0, x_bit: int = 0) -> None:
        """Store deterministic logical measurement outcomes."""
        self.d = 3
        self.z_bit = z_bit
        self.x_bit = x_bit
        self.calls: list[tuple[str, int, int]] = []

    def measure_logical_z_parity_destructive(self, state, reg_offset=0, qubit_offset=0) -> int:
        """Record and return the configured logical-Z bit."""
        self.calls.append(("Z", reg_offset, qubit_offset))
        return self.z_bit

    def measure_logical_x_parity_destructive(self, state, reg_offset=0, qubit_offset=0) -> int:
        """Record and return the configured logical-X bit."""
        self.calls.append(("X", reg_offset, qubit_offset))
        return self.x_bit


class _FakeMultiPatch:
    """Provide two deterministic patches and their offsets."""

    def __init__(self, control: _FakePatch, target: _FakePatch) -> None:
        """Store the control and target patch doubles."""
        self.patches = [control, target]

    def patch(self, patch_idx: int) -> _FakePatch:
        """Return the requested fake patch."""
        return self.patches[patch_idx]

    def patch_offset(self, patch_idx: int) -> int:
        """Return a distinct offset for each fake patch."""
        return 10 * patch_idx


def test_bell_readout_measures_control_x_only_on_the_selected_target_branch() -> None:
    """Measure control logical X only after observing the selected target logical Z bit."""
    control = _FakePatch(x_bit=1)
    target = _FakePatch(z_bit=1)
    multi = _FakeMultiPatch(control, target)

    outcome = measure_logical_bell_outcome(multi, object())  # type: ignore[arg-type]

    assert outcome.target_z_postselected
    assert outcome.control_x_minus_bit == 1
    assert target.calls == [("Z", 0, 10)]
    assert control.calls == [("X", 64, 0)]


def test_bell_readout_skips_control_measurement_on_the_rejected_target_branch() -> None:
    """Leave the control patch unmeasured when target logical Z fails postselection."""
    control = _FakePatch(x_bit=1)
    target = _FakePatch(z_bit=0)

    outcome = measure_logical_bell_outcome(
        _FakeMultiPatch(control, target),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
    )

    assert not outcome.target_z_postselected
    assert outcome.control_x_minus_bit == 0
    assert control.calls == []


def test_bell_readout_applies_physical_readout_flips_to_logical_parities() -> None:
    """Apply readout flips to the physical bits used by the final logical parities."""
    control = _FakePatch(x_bit=0)
    target = _FakePatch(z_bit=0)

    outcome = measure_logical_bell_outcome(
        _FakeMultiPatch(control, target),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        readout_error_rate=1.0,
    )

    assert outcome.target_z_postselected
    assert outcome.control_x_minus_bit == 1


def test_physical_readout_flip_helper_rejects_invalid_path_weight() -> None:
    """Reject a logical parity readout with no physical support."""
    with pytest.raises(ValueError, match="path_weight"):
        _apply_physical_readout_flips_to_parity(0, path_weight=0, readout_error_rate=0.1)


def test_physical_readout_flip_helper_uses_the_parity_of_independent_bit_flips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XOR the measured parity with the parity of all physical readout flips."""
    sampled_values = np.array([0.01, 0.40, 0.02])

    def fake_random(size: int) -> np.ndarray:
        """Return one controlled random value for each measured physical bit."""
        assert size == 3
        return sampled_values

    monkeypatch.setattr(np.random, "random", fake_random)

    assert (
        _apply_physical_readout_flips_to_parity(
            1,
            path_weight=3,
            readout_error_rate=0.1,
        )
        == 1
    )


def test_physical_readout_flip_helper_flips_parity_after_an_odd_number_of_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invert the measured logical parity after an odd number of readout flips."""
    monkeypatch.setattr(np.random, "random", lambda size: np.array([0.01, 0.40, 0.50]))

    assert (
        _apply_physical_readout_flips_to_parity(
            0,
            path_weight=3,
            readout_error_rate=0.1,
        )
        == 1
    )


def test_logical_bell_estimate_conditions_singlet_rate_on_projection() -> None:
    """Normalize logical singlet counts by successfully projected state pairs."""
    estimate = logical_bell_estimate_from_counts(
        raw_attempts=100,
        projection_accepted_count=40,
        target_z_postselected_count=20,
        singlet_count=4,
    )

    assert estimate.d_hat == pytest.approx(0.1)
    assert estimate.raw_copies_used == 200
    assert estimate.projection_pass_rate == pytest.approx(0.4)
    assert estimate.target_z_rate_given_projection == pytest.approx(0.5)


def test_logical_bell_estimate_rejects_inconsistent_counts() -> None:
    """Reject aggregate Bell counts that cannot arise from nested acceptance events."""
    with pytest.raises(ValueError, match="inconsistent"):
        logical_bell_estimate_from_counts(
            raw_attempts=100,
            projection_accepted_count=40,
            target_z_postselected_count=20,
            singlet_count=21,
        )
