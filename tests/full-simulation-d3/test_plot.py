"""Check the units, sign and interval display of the comparison plots."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

plot = import_module("src.full-simulation-d3.plot")


def test_units_and_negative_difference() -> None:
    """Preserve a signed change in percentage points and display all three models."""
    row = dict(encoding="ground", shots="1000", stim_shots="3000", gate_rate=".02")
    for key, value in [("stim", 0.1), ("pauli", 0.09), ("interrupted", 0.08), ("delta", -0.01)]:
        row[key] = str(value)
        row[key + "_low95"] = str(value - 0.02)
        row[key + "_high95"] = str(value + 0.02)
    figure = plot.comparison([row])
    assert len(figure.axes[0].containers) == 3
    np.testing.assert_allclose(plot.values([row], "delta").ravel(), [-1, -3, 1])
    assert figure.axes[1].get_ylim()[0] < 0 < figure.axes[1].get_ylim()[1]


def test_empty_input(tmp_path: Path) -> None:
    """Reject an empty comparison instead of saving an empty PDF."""
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(ValueError):
        plot.plot_results(path, tmp_path)
