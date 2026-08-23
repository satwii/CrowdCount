"""Create one report-ready table from all completed forecasting experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts" / "forecasting"


def main() -> None:
    rows: list[dict[str, object]] = []
    persistence = json.loads((ARTIFACTS / "persistence.json").read_text(encoding="utf-8"))
    rows.append(
        {
            "model": "Persistence",
            "t_plus_1_mae": persistence["t_plus_1_mae"],
            "t_plus_2_mae": persistence["t_plus_2_mae"],
            "t_plus_3_mae": persistence["t_plus_3_mae"],
            "mean_horizon_mae": sum(persistence[f"t_plus_{h}_mae"] for h in (1, 2, 3)) / 3,
            "mean_horizon_rmse": persistence["rmse_all_horizons"],
        }
    )
    for folder, label in (("arima", "ARIMA"), ("lightgbm", "LightGBM"), ("gru", "GRU")):
        summary = json.loads((ARTIFACTS / folder / "summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "model": label,
                "t_plus_1_mae": summary["horizons"]["t_plus_1"]["mae"],
                "t_plus_2_mae": summary["horizons"]["t_plus_2"]["mae"],
                "t_plus_3_mae": summary["horizons"]["t_plus_3"]["mae"],
                "mean_horizon_mae": summary["mean_horizon_mae"],
                "mean_horizon_rmse": summary["mean_horizon_rmse"],
            }
        )
    comparison = pd.DataFrame(rows).sort_values("mean_horizon_mae")
    comparison.to_csv(ARTIFACTS / "model_comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

