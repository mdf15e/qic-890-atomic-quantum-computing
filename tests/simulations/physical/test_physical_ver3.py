import numpy as np
import pytest

from src.simulations.physical import physical_ver3
from src.simulations.physical.physical_ver3 import (
    exact_general_coherence_squared,
    exact_target_fidelity,
    general_noisy_density_matrix,
    main,
    run_general_state_simulation,
    target_pauli_means,
    validate_target_amplitudes,
)


def test_target_amplitudes_accept_arbitrary_normalized_complex_values() -> None:
    """Accept complex amplitudes whenever their squared magnitudes sum to one."""
    alpha = np.sqrt(0.3)
    beta = np.sqrt(0.7) * np.exp(0.41j * np.pi)

    target = validate_target_amplitudes(alpha, beta)

    np.testing.assert_allclose(target, [alpha, beta])
    assert np.vdot(target, target).real == pytest.approx(1.0)


def test_target_amplitudes_reject_a_vector_that_is_not_normalized() -> None:
    """Reject target amplitudes that violate the normalization constraint."""
    with pytest.raises(ValueError, match=r"\|alpha\|\^2 \+ \|beta\|\^2 = 1"):
        validate_target_amplitudes(0.8, 0.8j)


def test_target_pauli_means_match_a_general_pure_state() -> None:
    """Recover all three Bloch coordinates from arbitrary target amplitudes."""
    alpha = np.sqrt(0.6)
    beta = np.sqrt(0.4) * np.exp(0.23j * np.pi)

    means = target_pauli_means(alpha, beta)
    overlap = np.conj(alpha) * beta

    assert means == pytest.approx(
        {
            "I": 1.0,
            "X": 2.0 * np.real(overlap),
            "Y": 2.0 * np.imag(overlap),
            "Z": abs(alpha) ** 2 - abs(beta) ** 2,
        }
    )
    assert means["X"] ** 2 + means["Y"] ** 2 + means["Z"] ** 2 == pytest.approx(1.0)


def test_noisy_state_uses_the_requested_target_basis_entries() -> None:
    """Construct a noisy state with the requested fidelity and target-basis coherence."""
    alpha = np.sqrt(0.35)
    beta = np.sqrt(0.65) * np.exp(-0.29j * np.pi)
    fidelity = 0.93
    coherence = 0.4 * np.sqrt(fidelity * (1.0 - fidelity)) * np.exp(0.17j * np.pi)

    rho = general_noisy_density_matrix(
        alpha,
        beta,
        fidelity=fidelity,
        coherence=coherence,
    )

    assert exact_target_fidelity(rho, alpha, beta) == pytest.approx(fidelity)
    assert exact_general_coherence_squared(rho, alpha, beta) == pytest.approx(abs(coherence) ** 2)
    np.testing.assert_allclose(rho, rho.conj().T)
    assert np.trace(rho) == pytest.approx(1.0)


def test_general_protocol_recovers_an_arbitrary_target_fidelity() -> None:
    """Recover fidelity for a target outside the analog rotation-state family."""
    alpha = np.sqrt(0.37)
    beta = np.sqrt(0.63) * np.exp(0.31j * np.pi)

    result = run_general_state_simulation(
        alpha=alpha,
        beta=beta,
        resource_infidelity=0.04,
        coherence_fraction=0.55,
        coherence_phase=0.27 * np.pi,
        bell_shots=20_000,
        pauli_shots_per_basis=20_000,
        seed=24680,
    )

    assert result.exact_infidelity == pytest.approx(0.04)
    assert result.protocol.infidelity_hat == pytest.approx(0.04, abs=0.01)
    assert result.protocol.copies_used == 100_000
    assert result.dfe.copies_used == 100_000
    assert result.dfe.infidelity_hat == pytest.approx(0.04, abs=0.015)
    assert result.protocol_infidelity_standard_error >= 0.0
    assert result.dfe.infidelity_standard_error >= 0.0


def test_general_protocol_components_satisfy_the_exact_fidelity_identity() -> None:
    """Verify that the Bell and coherence terms reconstruct the configured infidelity."""
    alpha = np.sqrt(0.72)
    beta = np.sqrt(0.28) * np.exp(-0.19j * np.pi)

    result = run_general_state_simulation(
        alpha=alpha,
        beta=beta,
        resource_infidelity=0.08,
        coherence_fraction=0.7,
        coherence_phase=-0.33 * np.pi,
        bell_shots=100,
        pauli_shots_per_basis=100,
        seed=13579,
    )

    expected_product = result.exact_infidelity * (1.0 - result.exact_infidelity)
    assert result.exact_bell + result.exact_coherence_squared == pytest.approx(
        expected_product,
        abs=1.0e-12,
    )


def test_main_saves_each_seeds_plots_and_one_shared_log(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save three plots per seed and summarize all runs in one shared log."""
    monkeypatch.setattr(physical_ver3, "BELL_SHOTS", 40)
    monkeypatch.setattr(physical_ver3, "PAULI_SHOTS_PER_BASIS", 20)
    monkeypatch.setattr(physical_ver3, "RANDOM_SEEDS", [101, 202])

    returned_output_dir = main(tmp_path)

    output = capsys.readouterr().out
    assert returned_output_dir == tmp_path
    assert "target alpha=" in output
    assert "target beta=" in output
    assert "copies per method=140" in output
    assert "summary over 2 random seeds" in output
    assert "empirical s.d.=" in output
    for seed in (101, 202):
        seed_dir = tmp_path / f"seed-{seed}"
        assert (seed_dir / physical_ver3.OUTPUT_BELL_FILENAME).is_file()
        assert (seed_dir / physical_ver3.OUTPUT_COHERENCE_FILENAME).is_file()
        assert (seed_dir / physical_ver3.OUTPUT_FIDELITY_FILENAME).is_file()
    assert (tmp_path / "physical_ver3_run_log.txt").is_file()


@pytest.mark.parametrize("seeds", [[], [17, 17], [-1]])
def test_main_rejects_invalid_seed_lists(
    seeds,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject seed lists that cannot specify distinct independent simulations."""
    monkeypatch.setattr(physical_ver3, "RANDOM_SEEDS", seeds)

    with pytest.raises(ValueError):
        main(tmp_path)
