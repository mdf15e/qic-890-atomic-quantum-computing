from functools import lru_cache

import numpy as np
import pymatching
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise

from src.models.surface_code import SurfaceCode
from src.simulations.logical.logical_spacetime_decoder import spacetime_recovery_lookup_table

try:
    import _logical_rust
except ImportError as import_error:
    _logical_rust = None
    _RUST_IMPORT_ERROR: ImportError | None = import_error
else:
    _RUST_IMPORT_ERROR = None


def rust_backend_available() -> bool:
    """Return whether the compiled Rust extension can be imported."""
    return _logical_rust is not None


def require_rust_backend() -> None:
    """Raise an actionable error when the Rust extension is unavailable."""
    if _logical_rust is None:
        raise RuntimeError(
            "Rust logical backend is not built. Run "
            "`uv run maturin develop --release --manifest-path "
            "src/rust/logical_poc/Cargo.toml`."
        ) from _RUST_IMPORT_ERROR


def metal_backend_available() -> bool:
    """Return whether the extension can access an Apple Metal device."""
    return bool(
        _logical_rust is not None
        and hasattr(_logical_rust, "metal_backend_available")
        and _logical_rust.metal_backend_available()
    )


def require_metal_backend() -> None:
    """Raise an actionable error when the Apple Metal backend is unavailable."""
    require_rust_backend()
    if not metal_backend_available():
        raise RuntimeError(
            "Apple Metal backend is unavailable. It requires macOS, an Apple GPU, "
            "and a Rust extension rebuilt with the current Cargo.toml."
        )


def metal_device_name() -> str | None:
    """Return the active Metal device name, or None when Metal is unavailable."""
    if not metal_backend_available():
        return None
    return str(_logical_rust.metal_device_name())


@lru_cache(maxsize=1)
def prepared_patch_vector() -> np.ndarray:
    """Return a cached d=3 logical-|+> patch state used by the Rust kernel."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    state.set_zero_state()
    patch.prepare_logical_plus_by_circuit(state, p=0.0)
    return np.ascontiguousarray(state.get_vector(), dtype=np.complex128)


def _build_recovery_matching(stabilizer_positions: list[list[int]]) -> pymatching.Matching:
    """Build the same d=3 physical-recovery graph used by the Python backend."""
    matching = pymatching.Matching()
    boundary_nodes: set[int] = set()
    next_node_id = len(stabilizer_positions)

    for data_qubit in range(9):
        nodes = [
            node_id
            for node_id, position in enumerate(stabilizer_positions)
            if data_qubit in position
        ]
        if len(nodes) == 2:
            matching.add_edge(nodes[0], nodes[1], fault_ids=data_qubit)
        elif len(nodes) == 1:
            boundary_node = next_node_id
            next_node_id += 1
            boundary_nodes.add(boundary_node)
            matching.add_edge(nodes[0], boundary_node, fault_ids=data_qubit)
        else:
            raise ValueError(
                f"Unexpected detector degree for data qubit {data_qubit}: {len(nodes)}"
            )

    matching.set_boundary_nodes(boundary_nodes)
    return matching


def _recovery_table(
    matching: pymatching.Matching,
    n_stabilizers: int,
) -> list[list[int]]:
    """Convert an MWPM decoder into a complete syndrome lookup table."""
    table: list[list[int]] = []
    for syndrome_index in range(1 << n_stabilizers):
        syndrome = [(syndrome_index >> bit_index) & 1 for bit_index in range(n_stabilizers)]
        correction = matching.decode(syndrome)
        table.append(
            [local_qubit for local_qubit, bit in enumerate(correction[:9]) if int(bit) & 1]
        )
    return table


@lru_cache(maxsize=1)
def recovery_tables() -> tuple[list[list[int]], list[list[int]]]:
    """Return cached X- and Z-recovery lookup tables for the Rust kernel."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    as_positions = patch._get_As_position()
    bp_positions = patch._get_Bp_position()
    return (
        _recovery_table(_build_recovery_matching(as_positions), len(as_positions)),
        _recovery_table(_build_recovery_matching(bp_positions), len(bp_positions)),
    )


@lru_cache(maxsize=16)
def spacetime_recovery_tables(
    qec_cycles_per_parity: int,
    operation_error_rate: float,
) -> tuple[list[list[int]], list[list[int]]]:
    """Return d=3 recovery tables indexed by complete syndrome-change histories."""
    if not 1 <= qec_cycles_per_parity <= 4:
        raise ValueError("native spacetime decoding supports 1 to 4 QEC cycles per parity.")
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    as_supports = tuple(tuple(support) for support in patch._get_As_position())
    bp_supports = tuple(tuple(support) for support in patch._get_Bp_position())
    probability = float(operation_error_rate)
    return (
        [
            list(recovery)
            for recovery in spacetime_recovery_lookup_table(
                as_supports,
                9,
                qec_cycles_per_parity,
                probability,
                probability,
            )
        ],
        [
            list(recovery)
            for recovery in spacetime_recovery_lookup_table(
                bp_supports,
                9,
                qec_cycles_per_parity,
                probability,
                probability,
            )
        ],
    )


def run_rust_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    qec_cycle_period: int,
    threads: int = 4,
    readout_error_rate: float | None = None,
    projection_error_rate: float | None = None,
    hook_safe_projection: bool = False,
    projection_rounds: int = 1,
) -> tuple[int, int, int]:
    """Run one d=3 logical-path Monte Carlo chunk entirely in the Rust kernel."""
    require_rust_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if readout_error_rate is None:
        readout_error_rate = operation_error_rate
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if projection_rounds <= 0:
        raise ValueError("projection_rounds must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_chunk(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        shots,
        seed,
        qec_cycle_period,
        threads,
        x_recovery_table,
        z_recovery_table,
        hook_safe_projection,
        projection_rounds,
    )
    v0, v1, v2 = counts
    return (int(v0), int(v1), int(v2))


def run_metal_chunk_legacy(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    qec_cycle_period: int,
    threads: int = 4,
    readout_error_rate: float | None = None,
    projection_error_rate: float | None = None,
    hook_safe_projection: bool = False,
    projection_rounds: int = 1,
) -> tuple[int, int, int]:
    """Run the synchronization-heavy Metal path for performance comparison."""
    require_metal_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if readout_error_rate is None:
        readout_error_rate = operation_error_rate
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if projection_rounds <= 0:
        raise ValueError("projection_rounds must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_metal_chunk(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        shots,
        seed,
        qec_cycle_period,
        threads,
        True,
        0,
        x_recovery_table,
        z_recovery_table,
        hook_safe_projection,
        projection_rounds,
    )
    v0, v1, v2 = counts
    return (int(v0), int(v1), int(v2))


def debug_native_ver2_prepare_zero_d3() -> np.ndarray:
    """Return the Rust CPU d=3 native-ver2 logical-zero statevector."""
    require_rust_backend()
    return np.asarray(_logical_rust.debug_native_ver2_prepare_zero_d3(), dtype=np.complex128)


def benchmark_native_ver2_prepare_zero_d3(iterations: int) -> float:
    """Benchmark the Rust CPU d=3 native-ver2 logical-zero statevector preparation."""
    require_rust_backend()
    if iterations < 0:
        raise ValueError("iterations must be non-negative.")
    return float(_logical_rust.benchmark_native_ver2_prepare_zero_d3(iterations))


def run_native_ver2_d3_chunk(
    theta: float,
    global_xy_error_rate: float,
    local_z_error_rate: float,
    local_cz_error_rate: float,
    shots: int,
    seed: int,
    corrected: bool,
) -> tuple[int, int]:
    """Run d=3 native-ver2 prep/rotation/QEC/readout entirely in the Rust CPU backend."""
    require_rust_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    x_recovery_table, _ = recovery_tables()
    valid, errors = _logical_rust.run_native_ver2_d3_chunk(
        theta,
        global_xy_error_rate,
        local_z_error_rate,
        local_cz_error_rate,
        shots,
        seed,
        corrected,
        x_recovery_table,
    )
    return int(valid), int(errors)


def run_metal_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    qec_cycle_period: int,
    threads: int = 4,
    readout_error_rate: float | None = None,
    projection_error_rate: float | None = None,
    hook_safe_projection: bool = False,
    projection_rounds: int = 1,
) -> tuple[int, int, int]:
    """Run one d=3 logical-path Monte Carlo chunk with Rust controlling Metal."""
    require_metal_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if readout_error_rate is None:
        readout_error_rate = operation_error_rate
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if projection_rounds <= 0:
        raise ValueError("projection_rounds must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_metal_chunk(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        shots,
        seed,
        qec_cycle_period,
        threads,
        False,
        0,
        x_recovery_table,
        z_recovery_table,
        hook_safe_projection,
        projection_rounds,
    )
    v0, v1, v2 = counts
    return (int(v0), int(v1), int(v2))


def run_metal_chunk_batched(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    qec_cycle_period: int,
    threads: int = 4,
    batch_size: int = 4,
    readout_error_rate: float | None = None,
    projection_error_rate: float | None = None,
    hook_safe_projection: bool = False,
    projection_rounds: int = 1,
) -> tuple[int, int, int]:
    """Run exact QEC trajectories grouped into shared Metal command buffers."""
    require_metal_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if readout_error_rate is None:
        readout_error_rate = operation_error_rate
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if projection_rounds <= 0:
        raise ValueError("projection_rounds must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_metal_chunk(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        shots,
        seed,
        qec_cycle_period,
        threads,
        False,
        batch_size,
        x_recovery_table,
        z_recovery_table,
        hook_safe_projection,
        projection_rounds,
    )
    v0, v1, v2 = counts
    return (int(v0), int(v1), int(v2))


def run_rust_pauli_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    basis: str,
    shots: int,
    seed: int,
    threads: int = 4,
    readout_error_rate: float | None = None,
    projection_error_rate: float | None = None,
    hook_safe_projection: bool = False,
    projection_rounds: int = 1,
) -> tuple[int, int]:
    """Run one d=3 logical Pauli-basis Monte Carlo chunk entirely in the Rust kernel."""
    require_rust_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if readout_error_rate is None:
        readout_error_rate = operation_error_rate
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if projection_rounds <= 0:
        raise ValueError("projection_rounds must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_chunk_pauli(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        basis,
        shots,
        seed,
        threads,
        x_recovery_table,
        z_recovery_table,
        hook_safe_projection,
        projection_rounds,
    )
    v0, v1 = counts
    return (int(v0), int(v1))


def run_rust_repeated_bell_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    threads: int = 4,
    parity_rounds: int = 3,
    qec_cycles_per_parity: int = 1,
) -> tuple[int, int, int]:
    """Run repeated logical Bell-parity sampling entirely in the Rust kernel."""
    require_rust_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if parity_rounds <= 0:
        raise ValueError("parity_rounds must be positive.")
    if qec_cycles_per_parity < 0:
        raise ValueError("qec_cycles_per_parity must be non-negative.")
    if qec_cycles_per_parity == 0:
        x_recovery_table, z_recovery_table = recovery_tables()
    else:
        x_recovery_table, z_recovery_table = spacetime_recovery_tables(
            qec_cycles_per_parity,
            operation_error_rate,
        )
    counts = _logical_rust.run_chunk_repeated_bell(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        operation_error_rate,
        operation_error_rate,
        shots,
        seed,
        threads,
        parity_rounds,
        qec_cycles_per_parity,
        x_recovery_table,
        z_recovery_table,
    )
    v0, v1, v2 = counts
    return (int(v0), int(v1), int(v2))


def run_rust_destructive_bell_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    threads: int = 4,
) -> tuple[int, int]:
    """Run one-shot logical ZZ followed by decoded destructive XX in Rust."""
    require_rust_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_chunk_destructive_bell(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        operation_error_rate,
        operation_error_rate,
        shots,
        seed,
        threads,
        x_recovery_table,
        z_recovery_table,
    )
    v0, v1 = counts
    return (int(v0), int(v1))


def run_metal_destructive_bell_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    threads: int = 4,
    batch_size: int = 4,
) -> tuple[int, int]:
    """Run destructive logical Bell shots in shared Metal command buffers."""
    require_metal_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_metal_chunk_destructive_bell(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        operation_error_rate,
        shots,
        seed,
        threads,
        batch_size,
        x_recovery_table,
        z_recovery_table,
    )
    v0, v1 = counts
    return (int(v0), int(v1))


def run_metal_repeated_bell_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    shots: int,
    seed: int,
    threads: int = 4,
    parity_rounds: int = 3,
    qec_cycles_per_parity: int = 1,
    batch_size: int = 4,
) -> tuple[int, int, int]:
    """Run repeated Bell shots in shared Metal command buffers controlled by Rust."""
    require_metal_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if parity_rounds <= 0:
        raise ValueError("parity_rounds must be positive.")
    if qec_cycles_per_parity < 0:
        raise ValueError("qec_cycles_per_parity must be non-negative.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if qec_cycles_per_parity == 0:
        x_recovery_table, z_recovery_table = recovery_tables()
    else:
        x_recovery_table, z_recovery_table = spacetime_recovery_tables(
            qec_cycles_per_parity,
            operation_error_rate,
        )
    counts = _logical_rust.run_metal_chunk_repeated_bell(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        operation_error_rate,
        shots,
        seed,
        threads,
        parity_rounds,
        qec_cycles_per_parity,
        batch_size,
        x_recovery_table,
        z_recovery_table,
    )
    v0, v1, v2 = counts
    return (int(v0), int(v1), int(v2))


def run_metal_pauli_chunk(
    alpha: float,
    resource_error_rate: float,
    operation_error_rate: float,
    basis: str,
    shots: int,
    seed: int,
    threads: int = 4,
    readout_error_rate: float | None = None,
    projection_error_rate: float | None = None,
    hook_safe_projection: bool = False,
    projection_rounds: int = 1,
) -> tuple[int, int]:
    """Run one d=3 logical Pauli-basis Monte Carlo chunk with Rust controlling Metal."""
    require_metal_backend()
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if readout_error_rate is None:
        readout_error_rate = operation_error_rate
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if projection_rounds <= 0:
        raise ValueError("projection_rounds must be positive.")
    x_recovery_table, z_recovery_table = recovery_tables()
    counts = _logical_rust.run_metal_chunk_pauli(
        prepared_patch_vector(),
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        basis,
        shots,
        seed,
        threads,
        x_recovery_table,
        z_recovery_table,
        hook_safe_projection,
        projection_rounds,
    )
    v0, v1 = counts
    return (int(v0), int(v1))


def debug_pauli_measurement_branch(
    alpha: float,
    z_error_mask: int,
    basis: str,
    forced_bits: list[int],
) -> tuple[float, np.ndarray, int]:
    """Return the forced-outcome branch probability, state, and parity for one basis."""
    require_rust_backend()
    probability, state, parity = _logical_rust.debug_pauli_measurement_branch(
        prepared_patch_vector(),
        alpha,
        z_error_mask,
        basis,
        forced_bits,
    )
    return float(probability), np.asarray(state, dtype=np.complex128), int(parity)


def debug_rotate_patch(alpha: float, z_error_mask: int) -> np.ndarray:
    """Return the Rust state after the path rotation and a forced path-Z mask."""
    require_rust_backend()
    return np.asarray(
        _logical_rust.debug_rotate_patch(prepared_patch_vector(), alpha, z_error_mask),
        dtype=np.complex128,
    )


def debug_apply_gates(state_vector: np.ndarray) -> np.ndarray:
    """Apply the fixed Rust primitive-gate validation sequence."""
    require_rust_backend()
    contiguous = np.ascontiguousarray(state_vector, dtype=np.complex128)
    return np.asarray(_logical_rust.debug_apply_gates(contiguous), dtype=np.complex128)


def debug_metal_apply_gates(state_vector: np.ndarray) -> np.ndarray:
    """Apply the fixed primitive-gate sequence with Apple Metal."""
    require_metal_backend()
    contiguous = np.ascontiguousarray(state_vector, dtype=np.complex128)
    return np.asarray(_logical_rust.debug_metal_apply_gates(contiguous), dtype=np.complex128)


def debug_measurement_probability_one(state_vector: np.ndarray, qubit: int) -> float:
    """Return the Rust-computed probability of measuring one on a qubit."""
    require_rust_backend()
    contiguous = np.ascontiguousarray(state_vector, dtype=np.complex128)
    return float(_logical_rust.debug_measurement_probability_one(contiguous, qubit))


def debug_metal_measurement_probability_one(
    state_vector: np.ndarray,
    qubit: int,
) -> float:
    """Return the Metal-computed probability of measuring one on a qubit."""
    require_metal_backend()
    contiguous = np.ascontiguousarray(state_vector, dtype=np.complex128)
    return float(_logical_rust.debug_metal_measurement_probability_one(contiguous, qubit))


def debug_metal_tensor_patches(
    control_vector: np.ndarray,
    target_vector: np.ndarray,
) -> np.ndarray:
    """Return the Metal tensor product of two d=3 patch state vectors."""
    require_metal_backend()
    control = np.ascontiguousarray(control_vector, dtype=np.complex128)
    target = np.ascontiguousarray(target_vector, dtype=np.complex128)
    return np.asarray(
        _logical_rust.debug_metal_tensor_patches(control, target),
        dtype=np.complex128,
    )


def debug_metal_apply_stabilizer(
    state_vector: np.ndarray,
    x_type: bool,
    stabilizer_index: int,
) -> np.ndarray:
    """Apply one fused Metal stabilizer unitary for validation."""
    require_metal_backend()
    contiguous = np.ascontiguousarray(state_vector, dtype=np.complex128)
    return np.asarray(
        _logical_rust.debug_metal_apply_stabilizer(
            contiguous,
            x_type,
            stabilizer_index,
        ),
        dtype=np.complex128,
    )


def debug_projection_zero_branch(alpha: float, z_error_mask: int) -> tuple[float, np.ndarray]:
    """Return the all-zero projection probability and normalized Rust branch state."""
    require_rust_backend()
    probability, state = _logical_rust.debug_projection_zero_branch(
        prepared_patch_vector(), alpha, z_error_mask
    )
    return float(probability), np.asarray(state, dtype=np.complex128)
