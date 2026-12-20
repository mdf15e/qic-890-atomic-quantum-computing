"""Plot Z-memory failures and estimate crossings from saved simulation counts."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import binomtest


@dataclass
class Counts:
    """Numbers of logical failures and independent trials at one parameter point."""

    failures: int = 0
    shots: int = 0

    @property
    def probability(self) -> float:
        """Return the observed logical failure frequency."""
        return self.failures / self.shots


def read_counts(paths: list[Path]) -> dict[tuple[str, int], dict[float, Counts]]:
    """Pool independent runs by encoding, distance and physical gate probability."""
    curves: dict[tuple[str, int], dict[float, Counts]] = defaultdict(dict)
    seen = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                group = row["encoding"], int(row["distance"])
                rate = float(row["gate_rate"])
                key = (group, rate, row["seed"])
                if key in seen:
                    raise ValueError(f"repeated random stream at {key}")
                seen.add(key)
                counts = curves[group].setdefault(rate, Counts())
                failures, shots = int(row["failures"]), int(row["shots"])
                if not 0 <= failures <= shots or shots <= 0:
                    raise ValueError("invalid binomial counts")
                counts.failures += failures
                counts.shots += shots
    if not curves:
        raise ValueError("no simulation counts found")
    return curves


def crossings(low: dict[float, Counts], high: dict[float, Counts]) -> list[float]:
    """Interpolate upward sign changes of the larger-distance excess failure rate."""
    result = []
    grid = sorted(low.keys() & high.keys())
    for a, b in zip(grid, grid[1:]):
        left = high[a].probability - low[a].probability
        right = high[b].probability - low[b].probability
        if left < 0 <= right and high[b].failures > 0:
            result.append(a - left * (b - a) / (right - left))
    return result


def plot(paths: list[Path], destination: Path) -> None:
    """Draw failure rates with exact 95% intervals and report empirical crossings."""
    curves = read_counts(paths)
    # Digitized calcium curves from https://doi.org/10.1103/PRXQuantum.4.020358.
    # Values are approximate coordinates of the vector paths on the logarithmic axes.
    reference: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    with Path(__file__).with_name("calcium_reference.csv").open() as stream:
        for row in csv.DictReader(stream):
            reference[row["encoding"], int(row["distance"])].append(
                (float(row["gate_rate"]), float(row["logical_rate"]))
            )
    encodings = sorted({e for e, _ in curves})
    fig, panels = plt.subplots(
        1,
        len(encodings),
        squeeze=False,
        sharey=True,
        figsize=(4.6 * len(encodings), 4.6),
        layout="constrained",
    )
    for encoding, ax in zip(encodings, panels[0], strict=True):
        distances = sorted(d for e, d in curves if e == encoding)
        all_rates = [p for d in distances for p in curves[encoding, d]]
        for i, distance in enumerate(distances):
            data = curves[encoding, distance]
            color = f"C{i % 10}"
            points = reference[encoding, distance]
            if points:
                ax.plot(*zip(*points), color=color, linewidth=1, alpha=0.75)
            for rate, count in sorted(data.items()):
                interval = binomtest(count.failures, count.shots).proportion_ci()
                if count.failures == 0:
                    ax.plot(rate, interval.high, "v", mfc="none", color=color)
                else:
                    estimate = count.probability
                    ax.errorbar(
                        rate,
                        estimate,
                        yerr=[
                            [max(0, estimate - interval.low)],
                            [max(0, interval.high - estimate)],
                        ],
                        fmt="o",
                        color=color,
                        markersize=4,
                        capsize=2,
                    )
            ax.plot([], [], "o", color=color, label=f"d={distance}")
        for a, b in zip(distances, distances[1:]):
            for rate in crossings(curves[encoding, a], curves[encoding, b]):
                print(f"{encoding} d={a},{b}: interpolated crossing at {rate:.4%}")
        ax.set(title=encoding.capitalize(), xlabel="Two-ion gate fault probability", yscale="log")
        if min(all_rates) > 0:
            ax.set_xscale("log")
            ax.set_xlim(min(all_rates) / 1.25, max(all_rates) * 1.25)
        ax.legend(fontsize="small")
    panels[0, 0].set_ylabel("Logical Z-memory failure probability")
    fig.legend(
        handles=[
            Line2D([], [], color="0.4", label="Published curve"),
            Line2D([], [], color="0.2", marker="o", ls="none", label="Simulation (95% CI)"),
            Line2D(
                [],
                [],
                color="0.2",
                marker="v",
                mfc="none",
                ls="none",
                label="Zero failures: 95% upper limit",
            ),
        ],
        loc="outside lower center",
        ncols=1 if len(encodings) == 1 else 3,
        fontsize="small",
    )
    fig.savefig(destination)
    plt.close(fig)


def main() -> None:
    """Plot one or more CSV runs without starting a simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1] / "outputs" / "ion_erasure"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (args.csv[0].stem + "_threshold.pdf")
    plot(args.csv, destination)
    print(destination)


if __name__ == "__main__":
    main()
