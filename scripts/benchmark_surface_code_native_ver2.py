from __future__ import annotations

import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

from qulacs import QuantumState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.surface_code_native_ver2 import NativeGateErrorRates, SurfaceCode
from src.simulations.logical import logical_rust


RUN_MODE: str = "full-loop"
DISTANCE: int = 3
ITERATIONS: int = 1000
REPEATS: int = 3
THETA: float = 0.04
GLOBAL_XY_ERROR_RATE: float = 0.001
LOCAL_Z_ERROR_RATE: float = 0.001
LOCAL_CZ_ERROR_RATE: float = 0.001
CORRECTED: bool = False


def _run_fresh_build(distance: int, iterations: int) -> float:
    """Measure repeated logical-zero preparation with a freshly rebuilt Qulacs circuit."""
    surface_code = SurfaceCode(d=distance)
    start = time.perf_counter()
    for _ in range(iterations):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        circuit = surface_code.build_hand_compiled_logical_zero_circuit(p=0.0)
        circuit.update_quantum_state(state)
    return time.perf_counter() - start


def _run_cached_prepare(distance: int, iterations: int) -> float:
    """Measure repeated logical-zero preparation through the cached public method."""
    surface_code = SurfaceCode(d=distance)
    start = time.perf_counter()
    for _ in range(iterations):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
    return time.perf_counter() - start


def _run_rust_cpu_prepare(distance: int, iterations: int) -> float:
    """Measure Rust CPU d=3 native-ver2 logical-zero preparation."""
    if distance != 3:
        raise ValueError("Rust CPU native-ver2 PoC currently supports only d=3.")
    return logical_rust.benchmark_native_ver2_prepare_zero_d3(iterations)


def _syndrome_index(results: dict[tuple[int, ...], int], positions: list[list[int]]) -> int:
    """Return the compact lookup index for stabilizer measurement results."""
    return sum(results[tuple(position)] << index for index, position in enumerate(positions))


def _recovery_logical_z_flip(recovery: list[int]) -> int:
    """Return whether an X recovery flips the d=3 logical-Z readout parity."""
    return sum(qubit < 3 for qubit in recovery) & 1


def _run_python_full_loop(
    distance: int,
    iterations: int,
    theta: float,
    error_rates: NativeGateErrorRates,
    corrected: bool,
) -> tuple[float, tuple[int, int]]:
    """Measure the Python/Qulacs native-ver2 prep/rotation/QEC/readout shot loop."""
    if distance != 3:
        raise ValueError("full-loop benchmark currently supports only d=3.")
    surface_code = SurfaceCode(d=distance)
    x_recovery_table, _ = logical_rust.recovery_tables()
    valid = 0
    errors = 0
    start = time.perf_counter()
    for _ in range(iterations):
        state = QuantumState(surface_code.n_qubit())
        state.set_zero_state()
        surface_code.prepare_logical_zero_by_circuit(state, p=error_rates)
        surface_code.apply_logical_x_rotation(state, theta, p=error_rates)
        bp_results = surface_code.measure_stabilizers(
            state,
            "Bp",
            surface_code.d**2,
            0,
            p=error_rates,
        )
        as_results = surface_code.measure_stabilizers(
            state,
            "As",
            surface_code.d**2,
            len(bp_results),
            p=error_rates,
        )
        actual_flip = surface_code.measure_logical_z(state)
        if corrected:
            recovery = x_recovery_table[
                _syndrome_index(as_results, surface_code._get_As_position())
            ]
            predicted_flip = _recovery_logical_z_flip(recovery)
            valid += 1
            errors += actual_flip ^ predicted_flip
        elif all(bit == 0 for bit in bp_results.values()) and all(
            bit == 0 for bit in as_results.values()
        ):
            valid += 1
            errors += actual_flip
    return time.perf_counter() - start, (valid, errors)


def _run_rust_cpu_full_loop(
    distance: int,
    iterations: int,
    theta: float,
    error_rates: NativeGateErrorRates,
    corrected: bool,
) -> tuple[float, tuple[int, int]]:
    """Measure the Rust CPU native-ver2 prep/rotation/QEC/readout shot loop."""
    if distance != 3:
        raise ValueError("Rust CPU full-loop benchmark currently supports only d=3.")
    start = time.perf_counter()
    counts = logical_rust.run_native_ver2_d3_chunk(
        theta=theta,
        global_xy_error_rate=error_rates.global_xy,
        local_z_error_rate=error_rates.local_z,
        local_cz_error_rate=error_rates.local_cz,
        shots=iterations,
        seed=13579,
        corrected=corrected,
    )
    return time.perf_counter() - start, counts


def _run_fresh_build_only(distance: int, iterations: int) -> float:
    """Measure only repeated hand-compiled circuit construction."""
    surface_code = SurfaceCode(d=distance)
    start = time.perf_counter()
    for _ in range(iterations):
        surface_code.build_hand_compiled_logical_zero_circuit(p=0.0)
    return time.perf_counter() - start


def _run_cached_lookup_only(distance: int, iterations: int) -> float:
    """Measure only repeated cached hand-compiled circuit lookup."""
    surface_code = SurfaceCode(d=distance)
    surface_code._get_hand_compiled_logical_zero_circuit(p=0.0)
    start = time.perf_counter()
    for _ in range(iterations):
        surface_code._get_hand_compiled_logical_zero_circuit(p=0.0)
    return time.perf_counter() - start


def _measure(fn: Callable[[], float], repeats: int) -> tuple[float, list[float]]:
    """Return the median time and all timings for one benchmark function."""
    timings = [fn() for _ in range(repeats)]
    return statistics.median(timings), timings


def _measure_counts(
    fn: Callable[[], tuple[float, tuple[int, int]]],
    repeats: int,
) -> tuple[float, list[float], list[tuple[int, int]]]:
    """Return median timing plus per-repeat timings and count outputs."""
    timings = []
    counts = []
    for _ in range(repeats):
        elapsed, output_counts = fn()
        timings.append(elapsed)
        counts.append(output_counts)
    return statistics.median(timings), timings, counts


def main() -> None:
    """Run the native-ver2 benchmark configured by module-level constants."""
    if RUN_MODE == "full-loop":
        error_rates = NativeGateErrorRates(
            global_xy=GLOBAL_XY_ERROR_RATE,
            local_z=LOCAL_Z_ERROR_RATE,
            local_cz=LOCAL_CZ_ERROR_RATE,
        )
        python_median, python_timings, python_counts = _measure_counts(
            lambda: _run_python_full_loop(
                DISTANCE,
                ITERATIONS,
                THETA,
                error_rates,
                CORRECTED,
            ),
            REPEATS,
        )
        rust_median, rust_timings, rust_counts = _measure_counts(
            lambda: _run_rust_cpu_full_loop(
                DISTANCE,
                ITERATIONS,
                THETA,
                error_rates,
                CORRECTED,
            ),
            REPEATS,
        )
        print(
            f"mode=full-loop, distance={DISTANCE}, iterations={ITERATIONS}, "
            f"repeats={REPEATS}, corrected={CORRECTED}"
        )
        print(f"python timings={python_timings}")
        print(f"rust-cpu timings={rust_timings}")
        print(f"python counts={python_counts}")
        print(f"rust-cpu counts={rust_counts}")
        print(f"python median={python_median:.6f}s")
        print(f"rust-cpu median={rust_median:.6f}s")
        print(f"rust-vs-python speedup={python_median / rust_median:.2f}x")
        return

    if RUN_MODE == "build-only":
        fresh_runner = _run_fresh_build_only
        cached_runner = _run_cached_lookup_only
        label = "build-only"
        rust_median = None
        rust_timings = None
    elif RUN_MODE == "state-update":
        fresh_runner = _run_fresh_build
        cached_runner = _run_cached_prepare
        label = "state-update"
        if DISTANCE == 3 and logical_rust.rust_backend_available():
            rust_median, rust_timings = _measure(
                lambda: _run_rust_cpu_prepare(DISTANCE, ITERATIONS),
                REPEATS,
            )
        else:
            rust_median = None
            rust_timings = None
    else:
        raise ValueError("RUN_MODE must be 'full-loop', 'build-only', or 'state-update'.")

    fresh_median, fresh_timings = _measure(lambda: fresh_runner(DISTANCE, ITERATIONS), REPEATS)
    cached_median, cached_timings = _measure(lambda: cached_runner(DISTANCE, ITERATIONS), REPEATS)

    print(f"mode={label}, distance={DISTANCE}, iterations={ITERATIONS}, repeats={REPEATS}")
    print(f"fresh-build timings={fresh_timings}")
    print(f"cached timings={cached_timings}")
    print(f"fresh-build median={fresh_median:.6f}s")
    print(f"cached median={cached_median:.6f}s")
    print(f"speedup={fresh_median / cached_median:.2f}x")
    if rust_median is not None and rust_timings is not None:
        print(f"rust-cpu timings={rust_timings}")
        print(f"rust-cpu median={rust_median:.6f}s")
        print(f"rust-vs-cached speedup={cached_median / rust_median:.2f}x")
        print(f"rust-vs-fresh speedup={fresh_median / rust_median:.2f}x")


if __name__ == "__main__":
    main()
