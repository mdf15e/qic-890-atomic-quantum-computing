"""Compare paired distance-three Qulacs trajectories with an independent Stim reference."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

# Let direct script execution use the same relative imports as python -m.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.full-simulation-d3"

from .plot import plot_results
from .simulation import run_point
from src.ion_erasure.atomic_rates import match_gate_rate

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs" / "full-simulation-d3"
DEFAULT_SHOTS = 1000
DEFAULT_RATES = (0.0072111, 0.011417, 0.018064, 0.028553, 0.045062)


def evaluate(job: tuple[str, float, int, int, int]) -> dict:
    """Run one independent point, including both members of each pair."""
    return run_point(*job)


def main(argv: list[str] | None = None) -> Path:
    """Run a reproducible sweep or regenerate figures from one saved CSV."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Both modes use the same faults and decoder. The interrupted mode stops the XX pulse at a uniform random time for each single undetected leak.",
    )
    parser.add_argument(
        "--encoding", nargs="+", choices=["ground", "metastable"], default=["ground"]
    )
    parser.add_argument(
        "--gate-rate",
        nargs="+",
        type=float,
        default=DEFAULT_RATES,
        help="probability of at least one ion fault per two-ion gate, e.g. 0.018064",
    )
    parser.add_argument(
        "--shots", type=int, default=DEFAULT_SHOTS, help="paired Qulacs trials per point"
    )
    parser.add_argument(
        "--stim-shots", type=int, help="independent Stim trials per point (default: --shots)"
    )
    parser.add_argument(
        "--seed", type=int, default=768, help="base seed for all points (default 768)"
    )
    parser.add_argument("--workers", type=int, default=1, help="parallel gate-rate points")
    parser.add_argument("--plot", type=Path, help="plot an existing CSV without simulating")
    args = parser.parse_args(argv)
    if args.plot:
        for figure in plot_results(args.plot, OUTPUTS):
            print(figure)
        return args.plot

    stim_shots = args.shots if args.stim_shots is None else args.stim_shots
    if min(args.shots, stim_shots, args.workers) < 1 or args.seed < 0:
        parser.error("shots and workers must be positive and seed nonnegative")
    points = list(product(args.encoding, args.gate_rate))
    if len(set(points)) != len(points):
        parser.error("duplicate parameter point")
    jobs = []
    for encoding, rate in points:
        try:
            match_gate_rate(encoding, rate)
        except ValueError as exc:
            parser.error(str(exc))
        # Key streams by physical point so reordering or parallelizing the sweep is harmless.
        key = int(np.float64(rate).view(np.uint64))
        seq = np.random.SeedSequence([args.seed, int(encoding == "metastable"), key])
        seed = int(seq.generate_state(1, dtype=np.uint64)[0])
        jobs.append((encoding, rate, args.shots, seed, stim_shots))

    folder = OUTPUTS / "data"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"comparison_{datetime.now():%Y_%m_%d_%H_%M_%S_%f}.csv"
    print(path, flush=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        workers = min(args.workers, len(jobs))
        with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
            rows = pool.map(evaluate, jobs) if pool else map(evaluate, jobs)
            for row in rows:
                row["base_seed"] = args.seed
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(
                    f"{row['encoding']} {row['gate_rate']:.5%}   "
                    f"Stim {row['stim']:.4%}   Pauli {row['pauli']:.4%}   "
                    f"Interrupted {row['interrupted']:.4%}   difference {row['delta']:+.4%}",
                    flush=True,
                )
    for figure in plot_results(path, OUTPUTS):
        print(figure)
    return path


if __name__ == "__main__":
    main()
