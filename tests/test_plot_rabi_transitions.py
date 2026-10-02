"""Check Rabi transition probabilities, sampling, and PDF output."""

import re
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from src import plot_rabi_transitions as simulation


def test_resonant_pi_pulses_and_full_cycles() -> None:
    """Verify complete population transfer at odd pi pulses and return at even ones."""
    tau = np.arange(7) * np.pi
    np.testing.assert_allclose(
        simulation.transition_probability(0.0, tau), [0, 1, 0, 1, 0, 1, 0], atol=1e-14
    )


def test_probability_matches_hamiltonian_evolution() -> None:
    """Check the probability formula against independently computed Hamiltonian evolution."""
    # Independently exponentiate H/(hbar*Omega) = (sigma_x + x*sigma_z)/2.
    for x in (-5.0, -1.7, 0.0, 0.4, 5.0):
        hamiltonian = np.array([[x, 1.0], [1.0, -x]]) / 2
        energies, vectors = np.linalg.eigh(hamiltonian)
        for tau in (0.0, 0.7, np.pi, 6 * np.pi):
            evolution = (vectors * np.exp(-1j * energies * tau)) @ vectors.conj().T
            expected = abs(evolution[1, 0]) ** 2
            assert float(simulation.transition_probability(x, tau)) == pytest.approx(
                expected, abs=1e-14
            )


def test_detuning_symmetry_and_probability_bounds() -> None:
    """Verify detuning symmetry, the excitation bound, and unit transfer at resonance."""
    x = np.linspace(-5, 5, 200)
    probability = simulation.transition_probability(x, np.pi)
    np.testing.assert_allclose(probability, probability[::-1], atol=1e-14)
    assert np.all(probability >= 0)
    assert np.all(probability <= 1 / (1 + x**2) + 1e-14)
    assert float(simulation.transition_probability(0, np.pi)) == pytest.approx(1)


@pytest.mark.parametrize("num_points", [200, 37])
def test_pdf_output_and_configurable_sweeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_points: int
) -> None:
    """Verify PDF naming and equally spaced sweeps with the requested number of points."""
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(simulation, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(simulation, "NUM_POINTS", num_points)
    figures: list[Figure] = []
    original_close = simulation.plt.close

    def capture_and_close(fig: Figure) -> None:
        """Retain the completed figure for inspection and close its plotting resources."""
        figures.append(fig)
        original_close(fig)

    # Capture the finished figure while retaining real PDF generation and cleanup.
    monkeypatch.setattr(simulation.plt, "close", capture_and_close)
    simulation.main()

    files = list(output_dir.glob("*.pdf"))
    assert len(files) == 1
    assert re.fullmatch(r"rabi_transitions_\d{4}(?:_\d{2}){5}\.pdf", files[0].name)
    assert files[0].read_bytes().startswith(b"%PDF-")
    figure = figures[-1]
    assert len(figure.axes) == 2
    for ax, bounds in zip(figure.axes, [(-5, 5), (0, 6 * np.pi)], strict=True):
        line = ax.lines[0]
        x_data = np.asarray(line.get_xdata(), dtype=float)
        y_data = np.asarray(line.get_ydata(), dtype=float)
        assert len(x_data) == num_points
        assert len(y_data) == num_points
        np.testing.assert_allclose(x_data, np.linspace(*bounds, num_points))


@pytest.mark.parametrize("invalid", [0, 1, -5, 2.5])
def test_invalid_point_count(monkeypatch: pytest.MonkeyPatch, invalid: float) -> None:
    """Check that noninteger point counts and counts below two are rejected."""
    monkeypatch.setattr(simulation, "NUM_POINTS", invalid)
    with pytest.raises(ValueError, match="integer of at least 2"):
        simulation.main()
