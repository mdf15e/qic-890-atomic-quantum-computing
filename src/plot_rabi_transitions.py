"""Plot ideal two-level Rabi transition probabilities versus detuning and time.

Run: uv run python src/plot_rabi_transitions.py
Requires numpy and matplotlib. Saves a two-panel PDF under src/outputs.
These are ideal probabilities, without finite-shot measurement noise.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
import numpy as np
from numpy.typing import ArrayLike, NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Number of equally spaced plotting points in EACH sweep, including endpoints.
NUM_POINTS = 300
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def transition_probability(x: ArrayLike, tau: ArrayLike) -> NDArray[np.float64]:
    """Compute the Rabi transition probability for x = Delta/Omega and tau = Omega*t.

    Assume Omega > 0. Scalar and array inputs are supported.
    """
    x_array = np.asarray(x, dtype=np.float64)
    tau_array = np.asarray(tau, dtype=np.float64)
    return np.asarray(
        np.sin(0.5 * tau_array * np.sqrt(1.0 + x_array**2)) ** 2 / (1.0 + x_array**2),
        dtype=np.float64,
    )


def main() -> None:
    """Plot both probability sweeps and save a timestamped PDF in OUTPUT_DIR."""
    if not isinstance(NUM_POINTS, int) or NUM_POINTS < 2:
        raise ValueError("NUM_POINTS must be an integer of at least 2.")

    x = np.linspace(-5.0, 5.0, NUM_POINTS)
    tau = np.linspace(0.0, 6.0 * np.pi, NUM_POINTS)
    p_detuning = transition_probability(x, np.pi)
    p_time = transition_probability(0.0, tau)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    axes[0].plot(x, p_detuning, ".", markersize=3.5, color="tab:blue")
    axes[0].set(
        xlabel=r"Detuning $x = \Delta/\Omega$",
        title=r"Detuning sweep: $t = \pi/\Omega$",
        xlim=(-5, 5),
        xticks=np.arange(-5, 6),
    )

    axes[1].plot(tau, p_time, ".", markersize=3.5, color="tab:orange")
    axes[1].set(
        xlabel=r"Dimensionless time $\Omega t$",
        title=r"Time sweep: $\Delta = 0$",
        xlim=(0, 6 * np.pi),
        xticks=np.arange(7) * np.pi,
        xticklabels=[r"$0$", r"$\pi$", r"$2\pi$", r"$3\pi$", r"$4\pi$", r"$5\pi$", r"$6\pi$"],
    )

    for ax in axes:
        ax.set_ylabel(r"Transition probability $P_{0\rightarrow 1}$")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle(f"Rabi transitions ({NUM_POINTS} points per sweep)")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(ZoneInfo("America/Toronto")).strftime("%Y_%m_%d_%H_%M_%S")
    output_path = OUTPUT_DIR / f"rabi_transitions_{timestamp}.pdf"
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")
    print(f"Detuning spacing: {x[1] - x[0]:.6g} in Delta/Omega")
    print(f"Time spacing: {(tau[1] - tau[0]) / np.pi:.6g} pi/Omega")


if __name__ == "__main__":
    main()
