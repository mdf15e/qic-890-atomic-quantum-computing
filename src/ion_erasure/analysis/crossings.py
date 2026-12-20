"""Estimate pairwise crossings for 12 rounds of storage from independent BP-OSD trials."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

# Local fit ranges in basis points of gate error probability (100 bp = 1%).
WINDOWS = {
    ("bb", "ground"): (160, 190),
    ("bb", "metastable"): (330, 380),
    ("mitten", "ground"): (60, 90),
    ("mitten", "metastable"): (190, 225),
}
Key = tuple[str, str, int, int]
Row = dict[str, str | int | float]


def pool(files: list[Path]) -> dict[Key, np.ndarray]:
    """Merge only independent trials of the same code, decoder, encoding and gate rate."""
    counts: dict[Key, np.ndarray] = {}
    seen: set[int] = set()
    for file in files:
        with file.open(newline="") as f:
            for r in csv.DictReader(f):
                family, enc = r["code"], r["encoding"]
                n, k, d = map(int, r["instance"].split("_"))
                if (family, enc) not in WINDOWS or (n, k, d) != (
                    int(r["data_ions"]),
                    int(r["logical_bits"]),
                    int(r["distance"]),
                ):
                    raise ValueError("inconsistent code or encoding")
                if (
                    r["rounds"],
                    r["decoder"],
                    r["iterations"],
                    r["osd_order"],
                    float(r["flag_prior"]),
                ) != ("12", "bp-osd", "20", "0", 0.499):
                    raise ValueError("incompatible experiment settings")
                seed = int(r["seed"])
                if seed in seen:
                    raise ValueError(f"duplicate stream: {seed}")
                seen.add(seed)
                x = 10000 * float(r["gate_rate"])
                if not 0 < x < 10000 or abs(x - round(x)) > 1e-8:
                    raise ValueError("gate rates must be integer basis points")
                h = np.array(r["error_histogram"].split(), dtype=np.int64)
                if len(h) != k + 1 or (h < 0).any() or h.sum() != int(r["shots"]) or h.sum() < 2:
                    raise ValueError("invalid shot histogram")
                if h[1:].sum() != int(r["failures"]) or h @ np.arange(k + 1) != sum(
                    map(int, r["bit_failures"].split())
                ):
                    raise ValueError("inconsistent block or bit totals")
                key = (family, enc, n, round(x))
                counts.setdefault(key, np.zeros_like(h))
                counts[key] += h
    return counts


def rates(hist: np.ndarray) -> np.ndarray:
    """Calculate block and bit error rates from counts of incorrect bits per trial."""
    k = hist.shape[-1] - 1
    return np.stack((hist[..., 1:].sum(axis=-1), hist @ np.arange(k + 1) / k), axis=-1) / hist.sum(
        axis=-1, keepdims=True
    )


def resample(h: np.ndarray, rng: np.random.Generator, repeats: int) -> np.ndarray:
    """Resample whole trials so correlations between logical bits survive."""
    draws = rng.multinomial(h.sum(), h / h.sum(), size=repeats)
    return rates(np.vstack((h, draws)))


def roots(x: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Find where the larger code loses its advantage by local least squares."""
    centered = x - x.mean()
    slope = (delta @ centered) / (centered @ centered)
    with np.errstate(divide="ignore", invalid="ignore"):
        root = x.mean() - delta.mean(axis=-1) / slope
    return np.where((slope > 0) & (x[0] < root) & (root < x[-1]), root, np.nan)


def summarize(x: np.ndarray, delta: np.ndarray) -> Row:
    """Bound bootstrap uncertainty conservatively when some fits have no crossing."""
    r = roots(x, delta)
    boot = r[1:]
    valid = np.isfinite(boot)
    # Count every missing root against either endpoint. Never extrapolate.
    lo = np.quantile(np.where(valid, boot, -np.inf), 0.025, method="lower")
    hi = np.quantile(np.where(valid, boot, np.inf), 0.975, method="higher")
    supported = bool(np.isfinite([r[0], lo, hi]).all() and delta[0, 0] < 0 < delta[0, -1])
    inside = roots(x[1:-1], delta[0, 1:-1]) if len(x) >= 5 else np.nan
    return dict(
        fit_low_pct=x[0],
        fit_high_pct=x[-1],
        crossing_pct=r[0] if supported else "",
        low95_pct=lo if supported else "",
        high95_pct=hi if supported else "",
        in_range_share=valid.mean(),
        trimmed_pct=float(inside) if np.isfinite(inside) else "",
        status="resolved" if supported else "unresolved",
    )


def analyze(
    counts: dict[Key, np.ndarray], repeats: int = 10000, seed: int = 768
) -> tuple[list[Row], list[Row]]:
    """Estimate risks at each point, then compare code sizes within each encoding."""
    if repeats < 100:
        raise ValueError("use at least 100 bootstrap samples")
    rng = np.random.default_rng(seed)
    sampled = {}
    points: list[Row] = []
    estimates: list[Row] = []
    for key, h in sorted(counts.items()):
        family, enc, n, bp = key
        samples = resample(h, rng, repeats)
        sampled[key] = samples
        record: Row = dict(
            family=family,
            encoding=enc,
            n=n,
            k=len(h) - 1,
            gate_pct=bp / 100,
            shots=int(h.sum()),
            block_errors=int(h[1:].sum()),
            bit_errors=int(h @ np.arange(len(h))),
        )
        for j, metric in enumerate(("block", "bit")):
            record[metric] = samples[0, j]
            record[metric + "_se"] = samples[1:, j].std(ddof=1)
        points.append(record)
    for (family, enc), common in WINDOWS.items():
        sizes = sorted({n for f, e, n, _ in counts if (f, e) == (family, enc)})
        fits = [(a, b, common) for a, b in combinations(sizes, 2)]
        if (family, enc) == ("mitten", "ground") and {150, 200} <= set(sizes):
            # Check sensitivity to saturation on the higher-statistics grid.
            fits.append((150, 200, (80, 100)))
        for a, b, (lo, hi) in fits:
            grids = [
                sorted(
                    bp
                    for f, e, n, bp in counts
                    if (f, e, n) == (family, enc, size) and lo <= bp <= hi
                )
                for size in (a, b)
            ]
            grid = grids[0]
            if grids[1] != grid or len(grid) < 5 or grid[0] != lo or grid[-1] != hi:
                raise ValueError(f"missing common points for {family} {enc} {a} {b}")
            delta = np.stack(
                [sampled[family, enc, b, p] - sampled[family, enc, a, p] for p in grid], axis=-1
            )
            for j, metric in enumerate(("block", "bit")):
                estimates.append(
                    dict(
                        family=family,
                        encoding=enc,
                        n_small=a,
                        n_large=b,
                        metric=metric,
                        window="common" if (lo, hi) == common else "follow_up",
                        **summarize(np.array(grid) / 100, delta[:, j, :]),
                    )
                )
    return points, estimates


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write one rectangular table of estimates."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
