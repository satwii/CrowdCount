"""Train a compact GRU for direct T+1/T+2/T+3 crowd forecasting."""

from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from forecasting_metrics import regression_metrics


BASE = Path(__file__).resolve().parent


class CrowdGRU(nn.Module):
    def __init__(self, input_size: int = 2, hidden_size: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden_size, 3))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(inputs)
        return self.head(hidden[-1])


def make_samples(data: pd.DataFrame, lookback: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    counts = data["ground_truth_count"].to_numpy(dtype=np.float32)
    changes = np.diff(counts, prepend=counts[0]).astype(np.float32)
    splits = data["split"].tolist()
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sample_splits: list[str] = []
    for origin in range(lookback - 1, len(data) - 3):
        split = splits[origin]
        # Targets must remain entirely inside their assigned split.
        if any(splits[index] != split for index in range(origin + 1, origin + 4)):
            continue
        inputs.append(
            np.column_stack(
                [counts[origin - lookback + 1 : origin + 1], changes[origin - lookback + 1 : origin + 1]]
            )
        )
        targets.append(counts[origin + 1 : origin + 4])
        sample_splits.append(split)
    return np.asarray(inputs), np.asarray(targets), sample_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequence", type=Path, default=BASE / "artifacts" / "forecasting" / "sequence.csv"
    )
    parser.add_argument("--lookback", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "forecasting" / "gru"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    data = pd.read_csv(args.sequence)
    inputs, targets, sample_splits = make_samples(data, args.lookback)
    split_array = np.asarray(sample_splits)
    train_mask = split_array == "train"
    validation_mask = split_array == "validation"
    test_mask = split_array == "test"

    feature_scaler = StandardScaler().fit(inputs[train_mask].reshape(-1, inputs.shape[-1]))
    target_scaler = StandardScaler().fit(targets[train_mask].reshape(-1, 1))
    scaled_inputs = feature_scaler.transform(inputs.reshape(-1, inputs.shape[-1])).reshape(inputs.shape)
    scaled_targets = target_scaler.transform(targets.reshape(-1, 1)).reshape(targets.shape)

    def tensors(mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(scaled_inputs[mask], dtype=torch.float32),
            torch.tensor(scaled_targets[mask], dtype=torch.float32),
        )

    train_x, train_y = tensors(train_mask)
    validation_x, validation_y = tensors(validation_mask)
    test_x, _ = tensors(test_mask)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=16, shuffle=True)
    model = CrowdGRU(input_size=inputs.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    loss_function = nn.SmoothL1Loss()
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_function(model(validation_x), validation_y))
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scaled_predictions = model(test_x).numpy()
    predictions = target_scaler.inverse_transform(scaled_predictions.reshape(-1, 1)).reshape(-1, 3)
    test_truth = targets[test_mask]
    horizon_metrics = {
        f"t_plus_{horizon}": regression_metrics(test_truth[:, horizon - 1], predictions[:, horizon - 1])
        for horizon in (1, 2, 3)
    }
    summary = {
        "model": "GRU direct multi-horizon",
        "lookback": args.lookback,
        "input_features": ["ground_truth_count", "count_change"],
        "train_samples": int(train_mask.sum()),
        "validation_samples": int(validation_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "best_epoch": best_epoch,
        "validation_loss_scaled": best_loss,
        "horizons": horizon_metrics,
        "mean_horizon_mae": float(np.mean([value["mae"] for value in horizon_metrics.values()])),
        "mean_horizon_rmse": float(np.mean([value["rmse"] for value in horizon_metrics.values()])),
    }
    torch.save(
        {"model_state": model.state_dict(), "lookback": args.lookback, "input_size": inputs.shape[-1]},
        args.output / "model.pt",
    )
    joblib.dump(feature_scaler, args.output / "feature_scaler.joblib")
    joblib.dump(target_scaler, args.output / "target_scaler.joblib")
    pd.DataFrame(
        predictions,
        columns=["prediction_t_plus_1", "prediction_t_plus_2", "prediction_t_plus_3"],
    ).to_csv(args.output / "predictions.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

