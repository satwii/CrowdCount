"""Shared metrics for direct multi-horizon crowd forecasting."""

from __future__ import annotations

import numpy as np


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    valid = np.isfinite(truth) & np.isfinite(prediction)
    truth = truth[valid]
    prediction = prediction[valid]
    error = truth - prediction
    denominator = np.abs(truth) + np.abs(prediction)
    smape_terms = np.divide(
        200.0 * np.abs(error),
        denominator,
        out=np.zeros_like(error),
        where=denominator != 0,
    )
    return {
        "samples": int(len(truth)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "smape": float(np.mean(smape_terms)),
    }

