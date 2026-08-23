"""Evaluate an expanding-history ARIMA baseline without test-set refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from forecasting_metrics import regression_metrics


BASE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequence", type=Path, default=BASE / "artifacts" / "forecasting" / "sequence.csv"
    )
    parser.add_argument("--order", type=int, nargs=3, default=(2, 1, 1))
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "forecasting" / "arima"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.sequence).reset_index(drop=True)
    test_indices = data.index[data["split"] == "test"].tolist()
    first_test = test_indices[0]

    # At the first test origin the current observation is known; future test
    # observations are revealed one at a time through append without refitting.
    initial = data.loc[:first_test, "ground_truth_count"].to_numpy(dtype=float)
    fitted = ARIMA(initial, order=tuple(args.order)).fit()
    rows: list[dict[str, float | int]] = []
    truth_by_horizon: dict[int, list[float]] = {1: [], 2: [], 3: []}
    pred_by_horizon: dict[int, list[float]] = {1: [], 2: [], 3: []}

    for position, index in enumerate(test_indices):
        forecast = np.asarray(fitted.forecast(steps=3), dtype=float)
        row: dict[str, float | int] = {"interval_id": int(data.loc[index, "interval_id"])}
        for horizon in (1, 2, 3):
            target = data.loc[index, f"target_t_plus_{horizon}"]
            row[f"prediction_t_plus_{horizon}"] = float(forecast[horizon - 1])
            if np.isfinite(target):
                truth_by_horizon[horizon].append(float(target))
                pred_by_horizon[horizon].append(float(forecast[horizon - 1]))
        rows.append(row)
        if position + 1 < len(test_indices):
            next_value = float(data.loc[test_indices[position + 1], "ground_truth_count"])
            fitted = fitted.append([next_value], refit=False)

    summary: dict[str, object] = {
        "model": "ARIMA expanding history",
        "order": list(args.order),
        "horizons": {
            f"t_plus_{horizon}": regression_metrics(
                np.asarray(truth_by_horizon[horizon]), np.asarray(pred_by_horizon[horizon])
            )
            for horizon in (1, 2, 3)
        },
    }
    metrics = list(summary["horizons"].values())
    summary["mean_horizon_mae"] = float(np.mean([item["mae"] for item in metrics]))
    summary["mean_horizon_rmse"] = float(np.mean([item["rmse"] for item in metrics]))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.output / "predictions.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

