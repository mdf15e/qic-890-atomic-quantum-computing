"""Run calcium-43 logical Z memories at matched two-ion fault rates."""

import argparse
import csv
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

from ion_erasure.atomic_rates import match_gate_rate
from ion_erasure.decode import count_failures
from ion_erasure.gate_noise import cnot_noise
from ion_erasure.memory_circuit import memory_circuit

OUTPUTS = Path(__file__).resolve().parent / "outputs" / "ion_erasure"


def main(argv: list[str] | None = None) -> Path:
    """Run the requested sweep and save counts and physical inputs for each point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoding", nargs="+", choices=["ground", "metastable"], default=["ground", "metastable"]
    )
    parser.add_argument(
        "--code",
        choices=["surface", "bb", "mitten", "all"],
        help="select one code family or use all for the seven-code BP-OSD comparison and figures",
    )
    parser.add_argument("--distance", nargs="+", type=int)
    parser.add_argument(
        "--instance",
        nargs="+",
        help="BB: 72_12_6, 144_12_12. Mitten: 150_30_10, 200_40_12, 300_60_14",
    )
    parser.add_argument(
        "--rounds", type=int, help="default is 12 for all, otherwise the nominal distance"
    )
    parser.add_argument("--analysis", choices=["memory", "bound"], default="memory")
    parser.add_argument(
        "--decoder",
        choices=["mwpm", "bp-osd"],
        help="without --code the legacy MWPM sweep is the default",
    )
    parser.add_argument("--iterations", type=int, help="maximum BP iterations (default 20)")
    parser.add_argument(
        "--osd-order", type=int, help="0 for OSD-0, positive for a combination sweep"
    )
    parser.add_argument(
        "--flag-prior",
        type=float,
        nargs="+",
        help="conditional decoder prior per erased output (default 0.499)",
    )
    parser.add_argument("--plot", type=Path, nargs="+", help="compare saved BP-OSD sweeps")
    parser.add_argument(
        "--gate-rate",
        nargs="+",
        type=float,
        help="probability of a scattering fault on at least one ion (default 0.01 or eight rates from 0.003 to 0.04 with --code all)",
    )
    parser.add_argument("--shots", type=int, default=1000, help="shots per parameter point")
    parser.add_argument("--seed", type=int, default=768)
    args = parser.parse_args(argv)
    if args.plot:
        from ion_erasure.analysis.plot_comparison import plot_sweeps

        try:
            return plot_sweeps(args.plot, OUTPUTS)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    tuned = any(x is not None for x in (args.iterations, args.osd_order, args.flag_prior))
    args.iterations = 20 if args.iterations is None else args.iterations
    args.osd_order = 0 if args.osd_order is None else args.osd_order
    args.flag_prior = args.flag_prior or [0.499]
    if args.iterations < 1 or args.osd_order < 0 or any(not 0 < x <= 0.5 for x in args.flag_prior):
        parser.error("invalid BP iterations, OSD order or flag prior")
    if args.decoder == "mwpm" and tuned:
        parser.error("BP-OSD parameters cannot be used with MWPM")
    if args.shots <= 0 or args.seed < 0:
        parser.error("shots must be positive and seed nonnegative")
    if any(d < 3 or d % 2 == 0 for d in (args.distance or [])):
        parser.error("choose odd distances of at least three")
    if args.code == "all":
        from ion_erasure.benchmark import GATE_RATES, benchmark

        args.gate_rate = args.gate_rate or GATE_RATES
        try:
            return benchmark(args, OUTPUTS)
        except ValueError as exc:
            parser.error(str(exc))
    args.gate_rate = args.gate_rate or [0.01]
    extended = (
        tuned
        or args.code
        or args.decoder == "bp-osd"
        or args.analysis == "bound"
        or args.rounds is not None
        or args.instance
    )
    if extended and args.decoder != "mwpm":
        from ion_erasure.experiment import sweep

        args.code = args.code or "surface"
        try:
            return sweep(args, OUTPUTS)
        except ValueError as exc:
            parser.error(str(exc))
    if (
        args.code not in (None, "surface")
        or args.rounds is not None
        or args.instance
        or args.analysis == "bound"
    ):
        parser.error("MWPM supports only surface-code memories with d rounds")
    args.distance = args.distance or [3]
    try:
        parameters = {
            (e, p): match_gate_rate(e, p) for e, p in product(args.encoding, args.gate_rate)
        }
    except ValueError as exc:
        parser.error(str(exc))
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    path = OUTPUTS / f"memory_{stamp}.csv"
    seeds = np.random.SeedSequence(args.seed)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "encoding",
                "gate_rate",
                "distance",
                "shots",
                "failures",
                "seed",
                "detuning_ratio",
                "ion_bit",
                "ion_phase",
                "ion_leakage",
                "ion_erasure",
                "gate_flag",
            )
        )
        for (encoding, gate_rate), (ratio, rates) in parameters.items():
            noise = cnot_noise(rates)
            for distance in args.distance:
                seed = int(seeds.spawn(1)[0].generate_state(1, dtype=np.uint64)[0])
                memory = memory_circuit(distance, noise)
                failures = count_failures(memory, noise.flag, args.shots, seed)
                writer.writerow(
                    (
                        encoding,
                        gate_rate,
                        distance,
                        args.shots,
                        failures,
                        seed,
                        ratio,
                        rates.bit,
                        rates.phase,
                        rates.leakage,
                        rates.erasure,
                        noise.flag,
                    )
                )
                stream.flush()
                print(f"{encoding}  d={distance}  gate={gate_rate:g}  {failures}/{args.shots}")
    print(path)
    return path


if __name__ == "__main__":
    main()
