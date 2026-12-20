"""Check that comparisons reuse the same physical samples and valid schedules."""

from argparse import Namespace

import pytest

from ion_erasure.experiment import instances, run_point


def test_shared_flags() -> None:
    """Hold the physical draws fixed across prior changes and flag-only sampling."""
    args = Namespace(
        code="surface",
        shots=150,
        rounds=3,
        iterations=10,
        osd_order=0,
        flag_prior=[0.49, 0.499, 0.5],
        analysis="memory",
    )
    results = run_point(args, "9_1_3", "metastable", 0.07, 23)
    assert [r["flag_prior"] for r in results] == args.flag_prior
    assert len({r["flags_seen"] for r in results}) == 1
    args.analysis = "bound"
    bound = run_point(args, "9_1_3", "metastable", 0.07, 23)[0]
    assert bound["bound"] > 0
    assert all(r["rank_histogram"] == bound["rank_histogram"] for r in results)


def test_names() -> None:
    """Reject ambiguous family names and retain the requested qLDPC instances."""
    args = Namespace(code="bb", distance=None, instance=["72_12_6"])
    assert instances(args) == ["72_12_6"]
    args.code = "mitten"
    with pytest.raises(ValueError, match="choose"):
        instances(args)
