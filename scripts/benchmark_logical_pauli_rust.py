"""Compare the Python and Rust logical Pauli-coherence backends.

Runs the single-patch logical Pauli protocol (resource-state rotation,
code-space projection, and a terminal X/Y/Z logical Pauli measurement) on
both backends for each of X, Y, and Z, reporting timing, speedup, and
whether their projection and minus-count rates are statistically compatible.
"""

import argparse
import math
import time

from src.simulations.logical import logical


def _wilson_interval(successes: int, trials: int, z_score: float = 4.0) -> tuple[float, float]:
    """Return a conservative Wilson interval for one binomial proportion."""
    if trials == 0:
        return 0.0, 1.0
    proportion = successes / trials
    denominator = 1.0 + (z_score**2 / trials)
    center = (proportion + (z_score**2 / (2.0 * trials))) / denominator
    radius = (
        z_score
        * math.sqrt((proportion * (1.0 - proportion) / trials) + (z_score**2 / (4.0 * trials**2)))
        / denominator
    )
    return center - radius, center + radius


def _intervals_overlap(
    python_successes: int,
    python_trials: int,
    rust_successes: int,
    rust_trials: int,
) -> bool:
    """Return whether conservative Python and Rust confidence intervals overlap."""
    python_interval = _wilson_interval(python_successes, python_trials)
    rust_interval = _wilson_interval(rust_successes, rust_trials)
    return max(python_interval[0], rust_interval[0]) <= min(python_interval[1], rust_interval[1])


def _parse_args() -> argparse.Namespace:
    """Parse benchmark command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare Python and Rust logical Pauli-coherence backends."
    )
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--theta", type=float, default=0.03)
    parser.add_argument("--resource-p", type=float, default=0.05)
    parser.add_argument("--operation-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=13579)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """Run both backends for X/Y/Z, print rates, timing, speedup, and compatibility checks."""
    args = _parse_args()
    if args.shots <= 0:
        raise ValueError("--shots must be positive.")

    for basis in ("X", "Y", "Z"):
        python_start = time.perf_counter()
        python_estimate = logical.estimate_logical_pauli_basis(
            theta=args.theta,
            resource_error_rate=args.resource_p,
            operation_error_rate=args.operation_p,
            basis=basis,
            raw_attempts=args.shots,
            backend="python",
        )
        python_elapsed = time.perf_counter() - python_start

        rust_start = time.perf_counter()
        rust_estimate = logical.estimate_logical_pauli_basis(
            theta=args.theta,
            resource_error_rate=args.resource_p,
            operation_error_rate=args.operation_p,
            basis=basis,
            raw_attempts=args.shots,
            backend="rust",
            seed=args.seed,
        )
        rust_elapsed = time.perf_counter() - rust_start

        print(f"--- basis={basis} ---")
        print(
            f"Python accepted={python_estimate.projection_accepted_count}, "
            f"minus={python_estimate.minus_count}, mean={python_estimate.mean:.4f}"
        )
        print(
            f"Rust   accepted={rust_estimate.projection_accepted_count}, "
            f"minus={rust_estimate.minus_count}, mean={rust_estimate.mean:.4f}"
        )
        print(f"Python elapsed={python_elapsed:.6f}s")
        print(f"Rust elapsed={rust_elapsed:.6f}s")
        print(f"Speedup={python_elapsed / rust_elapsed:.2f}x")
        print(
            "Projection compatible=",
            _intervals_overlap(
                python_estimate.projection_accepted_count,
                args.shots,
                rust_estimate.projection_accepted_count,
                args.shots,
            ),
        )
        print(
            "Minus-count compatible=",
            _intervals_overlap(
                python_estimate.minus_count,
                python_estimate.projection_accepted_count,
                rust_estimate.minus_count,
                rust_estimate.projection_accepted_count,
            ),
        )


if __name__ == "__main__":
    main()
