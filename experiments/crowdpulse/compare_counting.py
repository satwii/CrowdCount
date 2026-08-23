"""Create the report-ready CSRNet versus P2PNet transfer comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent / "artifacts"


def main() -> None:
    rows = []
    for folder, model in (("csrnet", "CSRNet"), ("p2pnet", "P2PNet")):
        summary = json.loads((BASE / folder / "summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "model": model,
                "checkpoint_domain": "repository pretrained" if model == "CSRNet" else "ShanghaiTech Part A",
                "test_frames": summary["frames"],
                "mae": summary["mae"],
                "rmse": summary["rmse"],
                "fps": summary["fps"],
                "p95_latency_ms": summary["p95_latency_ms"],
                "parameters": summary["parameter_count"],
                "model_size_mb": summary["model_size_mb"],
            }
        )
    comparison = pd.DataFrame(rows).sort_values("mae")
    comparison.to_csv(BASE / "counting_model_comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

