"""Compare the Python and CPU-Rust logical Bell backends.

Runs the two-patch logical Bell protocol (resource-state rotation, code-space
projection, transversal CNOT, and destructive Bell readout) with the same
parameters on both backends and reports timing, speedup, and whether their
projection/target-Z/conditional-X rates are statistically compatible.
"""

import argparse
import math
import time

from src.simulations.logical import logical
from src.simulations.logical.logical_rust import run_rust_chunk


def _rates(counts: tuple[int, int, int], shots: int) -> tuple[float, float, float]:
    """Convert aggregate counts into projection, target, and conditional-X rates."""
    projection_count, target_count, x_minus_count = counts
    conditional_x = float("nan") if target_count == 0 else x_minus_count / target_count
    return projection_count / shots, target_count / shots, conditional_x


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
    parser = argparse.ArgumentParser(description="Compare Python and Rust logical backends.")
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--theta", type=float, default=0.03)
    parser.add_argument("--resource-p", type=float, default=0.05)
    parser.add_argument("--operation-p", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=13579)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """Run both backends, print rates, timing, speedup, and compatibility checks."""
    args = _parse_args()
    if args.shots <= 0:
        raise ValueError("--shots must be positive.")

    python_start = time.perf_counter()
    python_counts = logical._run_chunk_worker(
        (args.theta, args.resource_p, args.operation_p, args.shots)
    )
    python_elapsed = time.perf_counter() - python_start

    alpha = logical._target_theta_to_physical_alpha(args.theta, path_length=3)
    rust_start = time.perf_counter()
    rust_counts = run_rust_chunk(
        alpha=alpha,
        resource_error_rate=args.resource_p,
        operation_error_rate=args.operation_p,
        shots=args.shots,
        seed=args.seed,
        qec_cycle_period=logical.QEC_CYCLE_PERIOD,
        threads=args.threads,
    )
    rust_elapsed = time.perf_counter() - rust_start

    print(f"Python counts={python_counts}, rates={_rates(python_counts, args.shots)}")
    print(f"Rust counts={rust_counts}, rates={_rates(rust_counts, args.shots)}")
    print(f"Python elapsed={python_elapsed:.6f}s")
    print(f"Rust elapsed={rust_elapsed:.6f}s")
    print(f"Speedup={python_elapsed / rust_elapsed:.2f}x")
    print(
        "Projection compatible=",
        _intervals_overlap(python_counts[0], args.shots, rust_counts[0], args.shots),
    )
    print(
        "Target-Z compatible=",
        _intervals_overlap(python_counts[1], args.shots, rust_counts[1], args.shots),
    )
    print(
        "Conditional-X compatible=",
        _intervals_overlap(python_counts[2], python_counts[1], rust_counts[2], rust_counts[1]),
    )


if __name__ == "__main__":
    main()
