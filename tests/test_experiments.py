"""Tests for experiment summary statistics."""

import numpy as np

from src.experiments import summarize_gradients


def test_summarize_gradients_variance_and_confidence_interval() -> None:
    """The unbiased variance lies inside its 95% bootstrap interval."""
    gradients = np.arange(20, dtype=np.float64)
    summary = summarize_gradients(gradients, np.random.default_rng(42))

    assert summary["mean_grad"] == np.mean(gradients)
    assert summary["var_grad"] == np.var(gradients, ddof=1)
    assert summary["ci_low"] <= summary["var_grad"] <= summary["ci_high"]
    assert np.isfinite(
        [
            summary["mean_grad"],
            summary["var_grad"],
            summary["ci_low"],
            summary["ci_high"],
        ]
    ).all()
