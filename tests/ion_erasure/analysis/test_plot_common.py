"""Check the probability axes and the treatment of zero failures."""

from ion_erasure.analysis.plot_common import family_figure


def test_upper_limit() -> None:
    """Even a noiseless point is drawn at its positive upper limit on the log y-axis."""
    row = dict(
        code="surface",
        distance="3",
        instance="9_1_3",
        shots="12",
        rounds="3",
        iterations="20",
        osd_order="0",
        encoding="ground",
        gate_rate="0",
        block="0",
        low95="0",
        high95=".26",
    )
    fig = family_figure([row], "Surface", "One logical qubit")
    assert fig.axes[0].get_yscale() == "log"
    assert fig.axes[0].texts[0].get_text() == "▼"
