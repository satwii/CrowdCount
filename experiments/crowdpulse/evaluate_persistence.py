"""Evaluate the mandatory multi-horizon persistence forecasting baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequence", type=Path, default=BASE / "artifacts" / "forecasting" / "sequence.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "forecasting" / "persistence.json"
    )
    args = parser.parse_args()
    data = pd.read_csv(args.sequence)
    test = data[data["split"] == "test"].copy()
    prediction = test["predicted_count"]
    metrics: dict[str, object] = {"model": "persistence", "test_intervals": len(test)}
    all_squared: list[float] = []
    for horizon in (1, 2, 3):
        truth = test[f"target_t_plus_{horizon}"]
        valid = truth.notna() & prediction.notna()
        error = truth[valid] - prediction[valid]
        denominator = (truth[valid].abs() + prediction[valid].abs()).replace(0, np.nan)
        metrics[f"t_plus_{horizon}_mae"] = float(error.abs().mean())
        metrics[f"t_plus_{horizon}_smape"] = float((200 * error.abs() / denominator).mean())
        all_squared.extend((error**2).tolist())
    metrics["rmse_all_horizons"] = float(np.sqrt(np.mean(all_squared)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

