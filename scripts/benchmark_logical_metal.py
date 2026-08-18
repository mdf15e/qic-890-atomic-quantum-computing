"""Compare the CPU-Rust and Apple Metal logical Bell backends.

Runs the same fixed-seed two-patch logical Bell protocol on four variants -
CPU Rust, the synchronization-heavy "legacy" Metal path, the GPU-resident
default Metal path, and the command-buffer-batched Metal path - and checks
that all four produce identical counts while reporting each backend's
speedup over CPU Rust.
"""

import argparse
import time
from collections.abc import Callable

from src.simulations.logical import logical
from src.simulations.logical.logical_rust import (
    metal_device_name,
    run_metal_chunk,
    run_metal_chunk_batched,
    run_metal_chunk_legacy,
    run_rust_chunk,
)


ChunkRunner = Callable[..., tuple[int, int, int]]


def _parse_args() -> argparse.Namespace:
    """Parse benchmark command-line arguments."""
    parser = argparse.ArgumentParser(description="Compare CPU Rust and Apple Metal backends.")
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--theta", type=float, default=0.03)
    parser.add_argument("--resource-p", type=float, default=0.05)
    parser.add_argument("--operation-p", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=24680)
    parser.add_argument("--rust-threads", type=int, default=12)
    parser.add_argument("--metal-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def _run_timed(
    function: ChunkRunner,
    arguments: dict[str, object],
) -> tuple[tuple[int, int, int], float]:
    """Run one backend call and return aggregate counts with elapsed time."""
    start = time.perf_counter()
    counts = function(**arguments)
    return counts, time.perf_counter() - start


def main() -> None:
    """Compare fixed-seed CPU Rust and Metal results and timings."""
    args = _parse_args()
    if args.shots <= 0:
        raise ValueError("--shots must be positive.")
    alpha = logical._target_theta_to_physical_alpha(args.theta, path_length=3)
    common = {
        "alpha": alpha,
        "resource_error_rate": args.resource_p,
        "operation_error_rate": args.operation_p,
        "shots": args.shots,
        "seed": args.seed,
        "qec_cycle_period": logical.QEC_CYCLE_PERIOD,
    }
    rust_counts, rust_elapsed = _run_timed(
        run_rust_chunk,
        {**common, "threads": args.rust_threads},
    )
    legacy_counts, legacy_elapsed = _run_timed(
        run_metal_chunk_legacy,
        {**common, "threads": args.metal_threads},
    )
    metal_counts, metal_elapsed = _run_timed(
        run_metal_chunk,
        {**common, "threads": args.metal_threads},
    )
    batched_counts, batched_elapsed = _run_timed(
        run_metal_chunk_batched,
        {
            **common,
            "threads": args.metal_threads,
            "batch_size": args.batch_size,
        },
    )

    print(f"Metal device={metal_device_name()}")
    print(f"CPU Rust counts={rust_counts}, elapsed={rust_elapsed:.6f}s")
    print(f"Legacy Metal counts={legacy_counts}, elapsed={legacy_elapsed:.6f}s")
    print(f"Metal counts={metal_counts}, elapsed={metal_elapsed:.6f}s")
    print(f"Batched Metal counts={batched_counts}, elapsed={batched_elapsed:.6f}s")
    print(
        "Counts identical=",
        rust_counts == legacy_counts == metal_counts == batched_counts,
    )
    print(f"GPU-resident measurement speedup={legacy_elapsed / metal_elapsed:.2f}x")
    print(f"Command-buffer batch speedup={metal_elapsed / batched_elapsed:.2f}x")
    print(f"Combined speedup={legacy_elapsed / batched_elapsed:.2f}x")
    print(f"Metal speedup={rust_elapsed / metal_elapsed:.2f}x")


if __name__ == "__main__":
    main()
