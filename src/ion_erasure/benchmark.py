"""Repeat the matched surface, BB and mitten comparison from the main program."""

from argparse import Namespace
from pathlib import Path

from .analysis.plot_comparison import plot_sweeps
from .codes import bb, mitten
from .experiment import sweep

GATE_RATES = [0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04]


def benchmark(args: Namespace, outputs: Path) -> Path:
    """Use the same round count and separate reproducible seeds for all seven codes."""
    if args.distance or args.instance or args.decoder == "mwpm" or args.analysis != "memory":
        raise ValueError("the benchmark uses all seven BP-OSD memories")
    if len(args.flag_prior) != 1:
        raise ValueError("choose one decoder prior for the benchmark")
    runs = []
    for code, ids in [
        ("surface", ["25_1_5", "121_1_11"]),
        ("bb", list(bb.INSTANCES)),
        ("mitten", list(mitten.INSTANCES)),
    ]:
        for name in ids:
            n, _, d = map(int, name.split("_"))
            single = Namespace(**vars(args))
            single.code = code
            single.rounds = args.rounds if args.rounds is not None else 12
            single.seed = 1000 * args.seed + (d if code == "surface" else n)
            single.distance = [d] if code == "surface" else None
            single.instance = [name] if code != "surface" else None
            runs.append(sweep(single, outputs))
    return plot_sweeps(runs, outputs)
