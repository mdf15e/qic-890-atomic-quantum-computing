import numpy as np

from src.simulations.logical.logical_spacetime_decoder import (
    decode_syndrome_history,
    spacetime_recovery_lookup_table,
    syndrome_history_to_detection_events,
)


AS_SUPPORTS = ((1, 2, 4, 5), (0, 3), (3, 4, 6, 7), (5, 8))


def test_detection_events_are_changes_between_consecutive_syndrome_rounds() -> None:
    """Convert a transient readout fault into two detection events in time."""
    history = np.asarray(
        [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )

    events = syndrome_history_to_detection_events(history)

    expected = np.asarray(
        [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(events, expected)


def test_spacetime_decoder_does_not_turn_one_readout_fault_into_a_data_recovery() -> None:
    """Match two time-separated events as one syndrome-readout error."""
    history = np.zeros((3, 4), dtype=np.uint8)
    history[1, 0] = 1

    result = decode_syndrome_history(
        history,
        AS_SUPPORTS,
        n_data_qubits=9,
        data_error_probability=0.005,
        measurement_error_probability=0.005,
    )

    assert np.count_nonzero(result.data_faults_by_round) == 0
    assert np.count_nonzero(result.final_recovery) == 0


def test_spacetime_decoder_locates_a_persistent_data_error_in_time_and_space() -> None:
    """Decode the two stabilizer changes caused by a central data-qubit error."""
    history = np.zeros((3, 4), dtype=np.uint8)
    history[1:, [0, 2]] = 1

    result = decode_syndrome_history(
        history,
        AS_SUPPORTS,
        n_data_qubits=9,
        data_error_probability=0.005,
        measurement_error_probability=0.005,
    )

    expected_faults = np.zeros((3, 9), dtype=np.uint8)
    expected_faults[1, 4] = 1
    np.testing.assert_array_equal(result.data_faults_by_round, expected_faults)
    np.testing.assert_array_equal(result.final_recovery, expected_faults[1])


def test_native_lookup_table_matches_the_direct_spacetime_decode() -> None:
    """Return the same final recovery from a precomputed native-backend lookup."""
    history = np.zeros((3, 4), dtype=np.uint8)
    history[1:, [0, 2]] = 1
    events = syndrome_history_to_detection_events(history).reshape(-1)
    event_index = sum(int(bit) << index for index, bit in enumerate(events))
    table = spacetime_recovery_lookup_table(AS_SUPPORTS, 9, 3, 0.005, 0.005)

    assert table[event_index] == (4,)
