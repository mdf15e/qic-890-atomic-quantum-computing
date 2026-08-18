"""Compare the CPU-Rust and Apple Metal logical Pauli-coherence backends.

Runs the same fixed-seed single-patch logical Pauli protocol on both
backends for each of X, Y, and Z, checks that the two produce identical
counts, and reports Metal's speedup (or slowdown) relative to CPU Rust.
"""

import argparse
import time

from src.simulations.logical import logical
from src.simulations.logical.logical_rust import (
    metal_device_name,
    run_metal_pauli_chunk,
    run_rust_pauli_chunk,
)


def _parse_args() -> argparse.Namespace:
    """Parse benchmark command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare CPU Rust and Apple Metal logical Pauli-coherence backends."
    )
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--theta", type=float, default=0.03)
    parser.add_argument("--resource-p", type=float, default=0.05)
    parser.add_argument("--operation-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=24680)
    parser.add_argument("--rust-threads", type=int, default=12)
    parser.add_argument("--metal-threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """Compare fixed-seed CPU Rust and Metal Pauli-chunk results and timings."""
    args = _parse_args()
    if args.shots <= 0:
        raise ValueError("--shots must be positive.")
    alpha = logical._target_theta_to_physical_alpha(args.theta, path_length=3)

    print(f"Metal device={metal_device_name()}")
    for basis in ("X", "Y", "Z"):
        rust_start = time.perf_counter()
        rust_counts = run_rust_pauli_chunk(
            alpha,
            args.resource_p,
            args.operation_p,
            basis,
            args.shots,
            args.seed,
            args.rust_threads,
        )
        rust_elapsed = time.perf_counter() - rust_start

        metal_start = time.perf_counter()
        metal_counts = run_metal_pauli_chunk(
            alpha,
            args.resource_p,
            args.operation_p,
            basis,
            args.shots,
            args.seed,
            args.metal_threads,
        )
        metal_elapsed = time.perf_counter() - metal_start

        print(f"--- basis={basis} ---")
        print(f"CPU Rust counts={rust_counts}, elapsed={rust_elapsed:.6f}s")
        print(f"Metal counts={metal_counts}, elapsed={metal_elapsed:.6f}s")
        print("Counts identical=", rust_counts == metal_counts)
        print(f"Metal speedup={rust_elapsed / metal_elapsed:.2f}x")


if __name__ == "__main__":
    main()
