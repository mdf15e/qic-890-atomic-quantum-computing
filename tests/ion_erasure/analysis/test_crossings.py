"""Regression tests for block and bit crossings from independent memory experiments."""

import csv
from pathlib import Path

import numpy as np
import pytest

from ion_erasure.analysis.crossings import analyze, pool, rates, resample, roots, summarize


def test_histogram() -> None:
    """Keep errors on bits belonging to the same block together."""
    h = np.array([4, 0, 3, 3])
    np.testing.assert_allclose(rates(h), [0.6, 0.5])
    values = resample(np.array([5, 0, 0, 5]), np.random.default_rng(12), 500)
    np.testing.assert_allclose(values[:, 0], values[:, 1])
    assert values[1:, 1].std() == pytest.approx(0.158, abs=0.02)


def test_no_extrapolation() -> None:
    """Reject saturation, downward crossings and roots outside the measured interval."""
    x = np.arange(5.0)
    results = roots(x, np.array([x - 1.25, 1.25 - x, x * 0, x - 6]))
    assert results[0] == pytest.approx(1.25)
    assert np.isnan(results[1:]).all()
    y = np.tile(x - 2, (101, 1))
    y[2:12] = 2
    assert summarize(x, y)["status"] == "unresolved"


def test_crossing() -> None:
    """Recover a known crossing for both metrics and reject a missing point."""
    counts = {}
    for p in range(160, 191, 5):
        for n in [72, 144]:
            errors = 50000 + (p - 175) * (1000 if n == 72 else 2000)
            counts["bb", "ground", n, p] = np.array([100000 - errors, errors] + [0] * 11)
    points, results = analyze(counts, repeats=500)
    assert len(points) == 14 and len(results) == 2
    for row in results:
        assert row["status"] == "resolved"
        assert row["crossing_pct"] == pytest.approx(1.75)
        assert float(row["low95_pct"]) < 1.75 < float(row["high95_pct"])
    counts.pop(("bb", "ground", 72, 175))
    with pytest.raises(ValueError, match="missing"):
        analyze(counts, repeats=100)


def test_pooling(tmp_path: Path) -> None:
    """Reject reused seeds and runs with other round counts."""
    path = tmp_path / "test.csv"
    row = dict(
        code="bb",
        encoding="ground",
        instance="72_12_6",
        data_ions=72,
        logical_bits=12,
        distance=6,
        rounds=12,
        decoder="bp-osd",
        iterations=20,
        osd_order=0,
        flag_prior=0.499,
        seed=5,
        gate_rate=0.018,
        error_histogram="8 2" + " 0" * 11,
        shots=10,
        failures=2,
        bit_failures="2" + " 0" * 11,
    )
    for rounds in [12, 6]:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(dict(row, rounds=rounds))
            writer.writerow(dict(row, rounds=rounds, seed=6))
        if rounds == 12:
            assert pool([path])["bb", "ground", 72, 180][1] == 4
            with pytest.raises(ValueError, match="duplicate"):
                pool([path, path])
        else:
            with pytest.raises(ValueError, match="incompatible"):
                pool([path])


def test_followup_grid() -> None:
    """Use the targeted 150 vs 200 grid without changing the 300-ion fits."""
    counts = {}
    for n in (150, 200, 300):
        for p in range(60, 91 if n == 300 else 101, 5):
            e = 1000 + (p - 90) * (n // 20)
            counts["mitten", "ground", n, p] = np.array([2000 - e, e] + [0] * (n // 5 - 1))
    _, rows = analyze(counts, 500)
    assert len(rows) == 8
    assert sum(r["window"] == "follow_up" for r in rows) == 2
    for r in rows:
        limits = (r["fit_low_pct"], r["fit_high_pct"])
        assert limits == ((0.8, 1) if r["window"] == "follow_up" else (0.6, 0.9))
