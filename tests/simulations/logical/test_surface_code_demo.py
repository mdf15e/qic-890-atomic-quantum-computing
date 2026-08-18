from src.simulations.logical import surface_code_demo


def test_demo_time_steps_use_existing_data_qubits(monkeypatch) -> None:
    """Verify demo time steps mark data qubits active without allocating more qubits."""
    recorded_steps = []

    def fake_finish_time_step(
        multi,
        state,
        schedule,
        active_qubits,
        active_error_rate,
        base_error_rate,
    ):
        """Record demo time-step metadata without applying noise or QEC."""
        recorded_steps.append(
            (multi.n_qubit(), set(active_qubits), active_error_rate, base_error_rate)
        )

    monkeypatch.setattr(surface_code_demo, "_finish_time_step", fake_finish_time_step)

    assert surface_code_demo.run_single_demo_trial(p=0.0) == (1, 1, True)

    patch0_data = set(range(0, 9))
    patch1_data = set(range(10, 19))
    assert recorded_steps == [
        (20, patch0_data | patch1_data, 0.0, 0.0),
        (20, patch0_data, 0.0, 0.0),
        (20, patch0_data | patch1_data, 0.0, 0.0),
    ]


def test_demo_trial_is_deterministic_without_noise() -> None:
    """Verify the scheduled demo still prepares the expected noiseless Bell stabilizers."""
    assert surface_code_demo.run_single_demo_trial(p=0.0) == (1, 1, True)
