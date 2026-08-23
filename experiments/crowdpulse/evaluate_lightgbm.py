"""Train three direct LightGBM crowd-count forecasters (T+1 through T+3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from forecasting_metrics import regression_metrics


BASE = Path(__file__).resolve().parent
FEATURES = [
    "count_lag_1",
    "count_lag_2",
    "count_lag_3",
    "count_lag_6",
    "rolling_mean_3",
    "rolling_std_3",
    "count_change",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequence", type=Path, default=BASE / "artifacts" / "forecasting" / "sequence.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "forecasting" / "lightgbm"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.sequence)
    summary: dict[str, object] = {
        "model": "LightGBM direct multi-horizon",
        "features": FEATURES,
        "horizons": {},
    }
    predictions = data[["interval_id", "split"]].copy()

    for horizon in (1, 2, 3):
        target = f"target_t_plus_{horizon}"
        usable = data.dropna(subset=FEATURES + [target])
        train = usable[usable["split"] == "train"]
        validation = usable[usable["split"] == "validation"]
        test = usable[usable["split"] == "test"]
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=10,
            reg_lambda=0.5,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            train[FEATURES],
            train[target],
            eval_set=[(validation[FEATURES], validation[target])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        predicted = model.predict(test[FEATURES], num_iteration=model.best_iteration_)
        metrics = regression_metrics(test[target].to_numpy(), predicted)
        metrics["best_iteration"] = int(model.best_iteration_)
        summary["horizons"][f"t_plus_{horizon}"] = metrics
        joblib.dump(model, args.output / f"t_plus_{horizon}.joblib")
        predictions.loc[test.index, f"prediction_t_plus_{horizon}"] = predicted

    horizon_metrics = list(summary["horizons"].values())
    summary["mean_horizon_mae"] = float(np.mean([item["mae"] for item in horizon_metrics]))
    summary["mean_horizon_rmse"] = float(np.mean([item["rmse"] for item in horizon_metrics]))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    predictions.to_csv(args.output / "predictions.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

