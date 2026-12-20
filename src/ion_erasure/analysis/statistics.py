"""Estimate finite-memory failure probabilities without assuming independent logical bits."""

import numpy as np
from scipy.stats import binomtest


def histogram(values: np.ndarray, k: int) -> str:
    """Encode counts of outcomes 0 through k in one CSV field."""
    return " ".join(map(str, np.bincount(values, minlength=k + 1)))


def standard_error(values: np.ndarray) -> float:
    """Use independent shots as the sampling units."""
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def bound_stats(ambiguity: np.ndarray, k: int) -> dict:
    """Average the conditional bound over gate flags, retaining the full rank histogram."""
    risks = 1.0 - np.exp2(-ambiguity.astype(float))
    return dict(
        bound=float(risks.mean()),
        bound_se=standard_error(risks),
        rank_histogram=histogram(ambiguity, k),
    )


def failure_stats(residuals: np.ndarray) -> dict:
    """Estimate block risk, exact binomial intervals and mean failed fraction per shot."""
    counts = residuals.sum(axis=1, dtype=int)
    k = residuals.shape[1]
    failures = int(np.count_nonzero(counts))
    interval = binomtest(failures, len(counts)).proportion_ci(confidence_level=0.95, method="exact")
    return dict(
        failures=failures,
        block=failures / len(counts),
        low95=interval.low,
        high95=interval.high,
        marginal=float(counts.mean() / k),
        marginal_se=standard_error(counts / k),
        error_histogram=histogram(counts, k),
        bit_failures=" ".join(map(str, residuals.sum(axis=0))),
    )
