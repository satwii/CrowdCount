"""Export Mall head annotations and leakage-safe chronological splits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "dataset" / "mall_dataset"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts" / "mall"


def extract_locations(item: object) -> np.ndarray:
    """Handle both scipy mat_struct and NumPy structured-array representations."""
    if hasattr(item, "loc"):
        locations = getattr(item, "loc")
    elif isinstance(item, np.void) and item.dtype.names and "loc" in item.dtype.names:
        locations = item["loc"]
    elif isinstance(item, np.ndarray) and item.dtype.names and "loc" in item.dtype.names:
        locations = item["loc"]
    else:
        raise ValueError("Mall annotation does not contain the expected 'loc' field")
    locations = np.asarray(locations, dtype=float).reshape(-1, 2)
    return locations


def split_for(frame_number: int, total: int) -> str:
    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)
    if frame_number <= train_end:
        return "train"
    if frame_number <= validation_end:
        return "validation"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    frames_dir = args.dataset / "frames"
    mat_path = args.dataset / "mall_gt.mat"
    image_paths = sorted(frames_dir.glob("seq_*.jpg"))
    if len(image_paths) != 2000:
        raise RuntimeError(f"Expected 2000 Mall frames, found {len(image_paths)}")
    if not mat_path.exists():
        raise FileNotFoundError(mat_path)

    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    annotations = np.atleast_1d(mat["frame"]).reshape(-1)
    if len(annotations) != len(image_paths):
        raise RuntimeError(
            f"Annotation/frame mismatch: {len(annotations)} vs {len(image_paths)}"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    frame_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []

    for frame_number, (image_path, annotation) in enumerate(
        zip(image_paths, annotations), start=1
    ):
        locations = extract_locations(annotation)
        split = split_for(frame_number, len(image_paths))
        frame_id = image_path.stem
        relative_path = image_path.relative_to(ROOT).as_posix()
        frame_rows.append(
            {
                "frame_id": frame_id,
                "frame_number": frame_number,
                "image_path": relative_path,
                "ground_truth_count": len(locations),
                "split": split,
            }
        )
        for point_id, (x, y) in enumerate(locations, start=1):
            point_rows.append(
                {
                    "frame_id": frame_id,
                    "point_id": point_id,
                    "x": float(x),
                    "y": float(y),
                    "split": split,
                }
            )

    def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output / "frames.csv", frame_rows)
    write_csv(args.output / "annotations.csv", point_rows)

    counts = np.asarray([row["ground_truth_count"] for row in frame_rows], dtype=float)
    summary = {
        "frames": len(frame_rows),
        "head_annotations": len(point_rows),
        "count_min": int(counts.min()),
        "count_max": int(counts.max()),
        "count_mean": float(counts.mean()),
        "splits": {
            name: sum(row["split"] == name for row in frame_rows)
            for name in ("train", "validation", "test")
        },
    }
    (args.output / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

