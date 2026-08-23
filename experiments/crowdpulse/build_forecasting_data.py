"""Aggregate sequential Mall counts and construct leakage-safe forecast features."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, default=BASE / "artifacts" / "mall" / "frames.csv")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "forecasting" / "sequence.csv"
    )
    args = parser.parse_args()
    if args.window < 1:
        raise ValueError("--window must be positive")

    frames = pd.read_csv(args.frames).sort_values("frame_number")
    if args.predictions:
        predictions = pd.read_csv(args.predictions)[["frame_id", "predicted_count"]]
        frames = frames.merge(predictions, on="frame_id", how="left")
    else:
        frames["predicted_count"] = frames["ground_truth_count"]

    frames["interval_id"] = (frames["frame_number"] - 1) // args.window
    sequence = frames.groupby("interval_id", as_index=False).agg(
        start_frame=("frame_number", "min"),
        end_frame=("frame_number", "max"),
        ground_truth_count=("ground_truth_count", "mean"),
        predicted_count=("predicted_count", "mean"),
    )
    total = len(sequence)
    sequence["split"] = "test"
    sequence.loc[sequence.index < int(total * 0.70), "split"] = "train"
    sequence.loc[
        (sequence.index >= int(total * 0.70)) & (sequence.index < int(total * 0.85)),
        "split",
    ] = "validation"

    source = sequence["predicted_count"]
    for lag in (1, 2, 3, 6):
        sequence[f"count_lag_{lag}"] = source.shift(lag)
    sequence["rolling_mean_3"] = source.shift(1).rolling(3).mean()
    sequence["rolling_std_3"] = source.shift(1).rolling(3).std()
    sequence["count_change"] = source.diff()
    for horizon in (1, 2, 3):
        sequence[f"target_t_plus_{horizon}"] = sequence["ground_truth_count"].shift(-horizon)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sequence.to_csv(args.output, index=False)
    print(f"Wrote {len(sequence)} chronological intervals to {args.output}")


if __name__ == "__main__":
    main()

