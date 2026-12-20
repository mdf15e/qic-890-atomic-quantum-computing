"""Run matched trapped-ion Z-memory experiments and preserve raw outcome counts."""

import csv
from argparse import Namespace
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import stim

from .analysis.logical_bound import ranks, sample_bounds
from .analysis.statistics import bound_stats, failure_stats
from .atomic_rates import match_gate_rate
from .circuits.fault_matrix import fault_matrix
from .circuits.sampling import sample
from .circuits.syndrome import css_memory
from .codes import bb, mitten
from .decoders.bp_osd import Decoder
from .gate_noise import cnot_noise


def instances(args: Namespace) -> list[str]:
    """Resolve the requested family and validate each code identifier."""
    if args.code == "surface":
        if args.instance:
            raise ValueError("use --distance for a surface code")
        return [f"{d * d}_1_{d}" for d in (args.distance or [3])]
    if args.distance:
        raise ValueError("use --instance for qLDPC codes")
    choices = bb.INSTANCES if args.code == "bb" else mitten.INSTANCES
    names = args.instance or list(choices)
    if not set(names) <= set(choices):
        raise ValueError(f"choose {args.code} instances from {list(choices)}")
    return names


def ideal_memory(family: str, name: str, rounds: int) -> stim.Circuit:
    """Build the scheduled memory with perfect preparation and readout."""
    if family == "surface":
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=int(name.split("_")[-1]), rounds=rounds
        ).flattened()
    code = bb.bicycle(name) if family == "bb" else mitten.mitten(name)
    return css_memory(code, rounds)


def run_point(args: Namespace, name: str, encoding: str, prob: float, seed: int) -> list[dict]:
    """Decode the same physical shots with all requested erasure priors."""
    n, k, d = map(int, name.split("_"))
    rounds = args.rounds or d
    c = ideal_memory(args.code, name, rounds)
    f = fault_matrix(c)
    ratio, rates = match_gate_rate(encoding, prob)
    noise = cnot_noise(rates)
    ions = len({t.value for op in c if op.name == "CX" for t in op.targets_copy()})
    info = dict(
        code=args.code,
        instance=name,
        distance=d,
        logical_bits=k,
        data_ions=n,
        ions=ions,
        rounds=rounds,
        gates=len(f.columns),
        encoding=encoding,
        gate_rate=prob,
        seed=seed,
        shots=args.shots,
        detuning_ratio=ratio,
        ion_bit=rates.bit,
        ion_phase=rates.phase,
        ion_leakage=rates.leakage,
        ion_erasure=rates.erasure,
        gate_flag=noise.flag,
    )
    if args.analysis == "bound":
        rs = sample_bounds(f, noise.flag, args.shots, seed)
        return [dict(info, decoder="none", **bound_stats(rs, k))]
    priors = args.flag_prior if encoding == "metastable" else args.flag_prior[:1]
    engines = [Decoder(f, noise, p, args.iterations, args.osd_order) for p in priors]
    errors = np.zeros((len(engines), args.shots, k), bool)
    rs = np.zeros(args.shots, dtype=int)
    start = 0
    flags_seen = 0
    for batch in sample(c, f, noise, args.shots, seed):
        stop = start + len(batch.flags)
        flags_seen += int(batch.flags.sum())
        rs[start:stop] = ranks(f, batch.flags)
        for j, engine in enumerate(engines):
            for i, (syn, flags) in enumerate(zip(batch.syndrome, batch.flags, strict=True)):
                errors[j, start + i] = engine.predict(syn, flags) ^ batch.logical[i]
        start = stop
    return [
        dict(
            info,
            decoder="bp-osd",
            flag_prior=p,
            iterations=args.iterations,
            osd_order=args.osd_order,
            osd_calls=engine.fallbacks,
            flags_seen=flags_seen,
            **bound_stats(rs, k),
            **failure_stats(err),
        )
        for p, engine, err in zip(priors, engines, errors, strict=True)
    ]


def sweep(args: Namespace, outputs: Path) -> Path:
    """Save each parameter point immediately and retain deterministic child seeds."""
    names = instances(args)
    if args.rounds is not None and args.rounds < 1:
        raise ValueError("rounds must be positive")
    for e, p in product(args.encoding, args.gate_rate):
        match_gate_rate(e, p)
    folder = outputs / args.code / "data"
    folder.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    path = folder / f"{args.analysis}_{stamp}.csv"
    seeds = np.random.SeedSequence(args.seed)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for name, e, p in product(names, args.encoding, args.gate_rate):
            seed = int(seeds.spawn(1)[0].generate_state(1, dtype=np.uint64)[0])
            for row in run_point(args, name, e, p, seed):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(name, e, p, "bound", row["bound"], "block", row.get("block"), flush=True)
    print(path)
    return path
