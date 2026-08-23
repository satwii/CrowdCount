"""Evaluate an official P2PNet checkpoint on the shared Mall split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[2]
P2PNET = ROOT / "third_party" / "p2pnet"
sys.path.insert(0, str(P2PNET))
from models import build_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).parent / "artifacts" / "mall" / "frames.csv"
    )
    parser.add_argument("--weights", type=Path, default=P2PNET / "weights" / "SHTechA.pth")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="test")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "artifacts" / "p2pnet"
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_args = SimpleNamespace(
        backbone="vgg16_bn", row=2, line=2, pretrained_backbone=False
    )
    model = build_model(model_args, training=False)
    checkpoint = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    model.to(device).eval()
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with args.manifest.open(encoding="utf-8") as handle:
        source = list(csv.DictReader(handle))
    rows = source if args.split == "all" else [row for row in source if row["split"] == args.split]
    if args.max_frames:
        rows = rows[: args.max_frames]
    results = []
    latencies = []
    errors = []
    for index, row in enumerate(rows, start=1):
        image = Image.open(ROOT / row["image_path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        started = time.perf_counter()
        with torch.no_grad():
            output = model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency = (time.perf_counter() - started) * 1000
        scores = torch.softmax(output["pred_logits"], dim=-1)[0, :, 1]
        prediction = int((scores > args.threshold).sum().item())
        truth = int(row["ground_truth_count"])
        results.append(
            {
                "frame_id": row["frame_id"],
                "frame_number": row["frame_number"],
                "ground_truth_count": truth,
                "predicted_count": prediction,
                "absolute_error": abs(truth - prediction),
                "latency_ms": latency,
            }
        )
        latencies.append(latency)
        errors.append(truth - prediction)
        if index == 1 or index % 10 == 0 or index == len(rows):
            print(f"Processed {index}/{len(rows)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    errors_array = np.asarray(errors, dtype=float)
    summary = {
        "model": "P2PNet official SHTechA checkpoint",
        "split": args.split,
        "frames": len(results),
        "device": str(device),
        "confidence_threshold": args.threshold,
        "mae": float(np.mean(np.abs(errors_array))),
        "rmse": float(np.sqrt(np.mean(errors_array**2))),
        "average_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "fps": 1000.0 / float(np.mean(latencies)),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_size_mb": args.weights.stat().st_size / (1024 * 1024),
        "smoke_test_limited": args.max_frames is not None,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

