"""Compare the Python and CPU-Rust repeated logical Bell backends."""

import argparse
import math
import time

from src.simulations.logical import logical
from src.simulations.logical.logical_repeated_bell import estimate_repeated_logical_bell
from src.simulations.logical.logical_rust import run_rust_repeated_bell_chunk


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
        description="Compare Python and Rust repeated logical Bell backends."
    )
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--theta", type=float, default=0.03)
    parser.add_argument("--resource-p", type=float, default=0.005)
    parser.add_argument("--operation-p", type=float, default=0.005)
    parser.add_argument("--parity-rounds", type=int, default=3)
    parser.add_argument("--qec-cycles-per-parity", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13579)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """Run both repeated Bell backends and print rates, timing, and compatibility checks."""
    args = _parse_args()
    if args.shots <= 0:
        raise ValueError("--shots must be positive.")
    if args.parity_rounds <= 0:
        raise ValueError("--parity-rounds must be positive.")
    if args.qec_cycles_per_parity < 0:
        raise ValueError("--qec-cycles-per-parity must be non-negative.")

    python_start = time.perf_counter()
    python_estimate = estimate_repeated_logical_bell(
        theta=args.theta,
        resource_error_rate=args.resource_p,
        raw_attempts=args.shots,
        operation_error_rate=args.operation_p,
        parity_rounds=args.parity_rounds,
        qec_cycles_per_parity=args.qec_cycles_per_parity,
        seed=args.seed,
        backend="python",
    )
    python_elapsed = time.perf_counter() - python_start

    alpha = logical._target_theta_to_physical_alpha(args.theta, path_length=3)
    rust_start = time.perf_counter()
    rust_counts = run_rust_repeated_bell_chunk(
        alpha=alpha,
        resource_error_rate=args.resource_p,
        operation_error_rate=args.operation_p,
        shots=args.shots,
        seed=args.seed,
        threads=args.threads,
        parity_rounds=args.parity_rounds,
        qec_cycles_per_parity=args.qec_cycles_per_parity,
    )
    rust_elapsed = time.perf_counter() - rust_start

    python_counts = (
        python_estimate.projection_accepted_count,
        python_estimate.bell_measurement_accepted_count,
        python_estimate.bell.singlet_count,
    )
    print(
        "Python counts="
        f"{python_counts}, projection_rate={python_estimate.projection_pass_rate:.6f}, "
        "bell_acceptance_given_projection="
        f"{python_estimate.bell_measurement_acceptance_rate_given_projection:.6f}, "
        f"d_hat={python_estimate.d_hat:.6e}"
    )

    rust_projection, rust_bell_accepted, rust_singlet = rust_counts
    rust_projection_rate = rust_projection / args.shots
    rust_acceptance = float("nan") if rust_projection == 0 else rust_bell_accepted / rust_projection
    rust_d_hat = float("nan") if rust_bell_accepted == 0 else rust_singlet / rust_bell_accepted
    print(
        f"Rust counts={rust_counts}, projection_rate={rust_projection_rate:.6f}, "
        f"bell_acceptance_given_projection={rust_acceptance:.6f}, d_hat={rust_d_hat:.6e}"
    )
    print(f"Python elapsed={python_elapsed:.6f}s")
    print(f"Rust elapsed={rust_elapsed:.6f}s")
    print(f"Speedup={python_elapsed / rust_elapsed:.2f}x")
    print(
        "Projection compatible=",
        _intervals_overlap(python_counts[0], args.shots, rust_counts[0], args.shots),
    )
    print(
        "Bell-acceptance compatible=",
        _intervals_overlap(python_counts[1], python_counts[0], rust_counts[1], rust_counts[0]),
    )
    print(
        "Singlet compatible=",
        _intervals_overlap(python_counts[2], python_counts[1], rust_counts[2], rust_counts[1]),
    )


if __name__ == "__main__":
    main()
