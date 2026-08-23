"""Evaluate the repository's existing CSRNet checkpoint on the Mall test split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"
sys.path.insert(0, str(WORKSPACE))

from crowd_count import CrowdCounter  # noqa: E402


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).parent / "artifacts" / "mall" / "frames.csv",
    )
    parser.add_argument("--weights", type=Path, default=WORKSPACE / "CSRNet.pth")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "artifacts" / "csrnet"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="test",
        help="Use test for evaluation; use all only to generate a forecasting sequence.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional smoke-test limit; omit for reportable evaluation.",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    args.output.mkdir(parents=True, exist_ok=True)

    with args.manifest.open(encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
        rows = source_rows if args.split == "all" else [
            row for row in source_rows if row["split"] == args.split
        ]
    if args.max_frames is not None:
        if args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        rows = rows[: args.max_frames]
    counter = CrowdCounter(str(args.weights), device=device)

    results: list[dict[str, object]] = []
    latencies: list[float] = []
    errors: list[float] = []
    squared_errors: list[float] = []
    total_rows = len(rows)
    for index, row in enumerate(rows, start=1):
        image_bytes = (ROOT / row["image_path"]).read_bytes()
        started = time.perf_counter()
        prediction = counter.predict(image_bytes)
        if device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000
        truth = int(row["ground_truth_count"])
        error = abs(truth - prediction)
        results.append(
            {
                "frame_id": row["frame_id"],
                "frame_number": row["frame_number"],
                "ground_truth_count": truth,
                "predicted_count": prediction,
                "absolute_error": error,
                "latency_ms": latency_ms,
            }
        )
        latencies.append(latency_ms)
        errors.append(error)
        squared_errors.append((truth - prediction) ** 2)
        if index == 1 or index % 10 == 0 or index == total_rows:
            print(
                f"Processed {index}/{total_rows} frames "
                f"({latency_ms:.1f} ms latest, prediction={prediction}, truth={truth})",
                flush=True,
            )

    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    parameters = sum(parameter.numel() for parameter in counter.model.parameters())
    summary = {
        "model": "CSRNet fine-tuned checkpoint" if "finetuned" in str(args.weights).lower() else "CSRNet repository checkpoint",
        "split": args.split,
        "frames": len(results),
        "smoke_test_limited": args.max_frames is not None,
        "device": device,
        "mae": float(np.mean(errors)),
        "rmse": float(np.sqrt(np.mean(squared_errors))),
        "average_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": percentile(latencies, 95),
        "fps": 1000.0 / float(np.mean(latencies)),
        "parameter_count": parameters,
        "model_size_mb": args.weights.stat().st_size / (1024 * 1024),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
