"""Compare physical ion counts with block and mean logical-bit failures."""

from pathlib import Path

from matplotlib.figure import Figure

from .plot_common import GRAY, INK, RUST, TEAL, Row, description, header, label, save


def plot_resources(rows: list[Row], root: Path, stamp: str) -> Path:
    """Show a paired comparison at the common gate fault rate nearest one percent."""
    p = min({float(r["gate_rate"]) for r in rows}, key=lambda x: (abs(x - 0.01), x))
    data = [r for r in rows if float(r["gate_rate"]) == p]
    pairs: dict[str, dict[str, Row]] = {}
    for r in data:
        pairs.setdefault(label(r), {})[r["encoding"]] = r
    fig = Figure(figsize=(11.6, 5.8))
    header(
        fig,
        f"Ion counts and logical errors at {100 * p:g}% gate fault probability",
        description(data[0]),
    )
    ax = fig.add_axes((0.055, 0.224, 0.89, 0.49))
    ax.set(xlim=(0, 1), ylim=(-0.5, len(pairs) - 0.5))
    ax.set_axis_off()
    for x, title in [
        (0.01, "Code"),
        (0.285, "Ions"),
        (0.433, "Ions per logical qubit"),
        (0.636, "Block failure"),
        (0.875, "Mean bit failure"),
    ]:
        ax.text(
            x,
            1.145,
            title,
            weight="bold",
            fontsize=10,
            transform=ax.transAxes,
            color=INK,
            ha="left" if x == 0.01 else "center",
        )
    for x, text, c in [
        (0.285, "total", GRAY),
        (0.433, "data + checks", GRAY),
        (0.58, "Ground", RUST),
        (0.692, "Metastable", TEAL),
        (0.82, "Ground", RUST),
        (0.93, "Metastable", TEAL),
    ]:
        ax.text(x, 1.05, text, transform=ax.transAxes, ha="center", color=c, fontsize=9)
    for i, (name, pair) in enumerate(pairs.items()):
        y = len(pairs) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#EFF4F7", lw=0)
        r = pair["ground"]
        cost = int(r["ions"]) / int(r["logical_bits"])
        ax.text(0.01, y, name, va="center", color=INK, weight="bold", fontsize=10)
        ax.text(0.285, y, r["ions"], ha="center", va="center", color=INK)
        ax.text(0.433, y, f"{cost:g}", ha="center", va="center", color=INK)
        for field, x in [("block", 0.58), ("marginal", 0.82)]:
            for enc, offset, col in [("ground", 0, RUST), ("metastable", 0.112, TEAL)]:
                v = float(pair[enc][field])
                value = f"{100 * v:.3g}%" if v else "0 observed"
                ax.text(x + offset, y, value, ha="center", va="center", color=col, fontsize=10)
    fig.text(
        0.065,
        0.145,
        "A block fails if any logical bit is wrong. Mean bit failure is the average fraction of wrong bits per shot in the chosen logical basis.",
        color=INK,
        fontsize=9,
    )
    fig.text(
        0.065,
        0.096,
        "Counts include one ancilla per measured check. Each row describes a single block with its own number of logical qubits.",
        color=GRAY,
        fontsize=9,
    )
    fig.text(
        0.065,
        0.047,
        "Zero observed failures give a finite upper confidence limit. The individual code figures show the 95% block intervals.",
        color=GRAY,
        fontsize=9,
    )
    return save(fig, root, "comparison", "physical_resources", stamp)
