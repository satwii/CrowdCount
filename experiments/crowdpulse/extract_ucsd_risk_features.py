"""Extract interpretable motion/density features and frame labels from UCSD Ped2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent


def assigned_split(source: str, clip_number: int) -> str:
    if source == "Train":
        return "train"
    # Whole-clip stratification keeps adjacent frames together while ensuring
    # validation/test each contain several clips with both normal and abnormal
    # frames. UCSD Ped2's final three clips are nearly all anomalous, making a
    # purely chronological split unsuitable for false-alarm evaluation.
    if clip_number in {1, 5, 7}:
        return "validation"
    if clip_number in {2, 6, 12}:
        return "test"
    return "train"


def direction_variance(flow: np.ndarray, magnitude: np.ndarray) -> float:
    active = magnitude > 0.25
    if not np.any(active):
        return 0.0
    angles = np.arctan2(flow[..., 1][active], flow[..., 0][active])
    resultant = np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles)))
    return float(1.0 - resultant)


def grid_concentration(mask: np.ndarray, rows: int = 4, columns: int = 4) -> tuple[float, float]:
    occupancies = []
    for row in np.array_split(mask, rows, axis=0):
        for cell in np.array_split(row, columns, axis=1):
            occupancies.append(float(np.mean(cell > 0)))
    values = np.asarray(occupancies)
    return float(values.max()), float(values.var())


def spatial_hog(frame: np.ndarray, rows: int = 4, columns: int = 4, bins: int = 9) -> np.ndarray:
    """Compact appearance descriptor: normalized orientation histograms per grid cell."""
    gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle %= 180.0
    descriptors: list[float] = []
    row_magnitudes = np.array_split(magnitude, rows, axis=0)
    row_angles = np.array_split(angle, rows, axis=0)
    for magnitude_row, angle_row in zip(row_magnitudes, row_angles):
        for magnitude_cell, angle_cell in zip(
            np.array_split(magnitude_row, columns, axis=1),
            np.array_split(angle_row, columns, axis=1),
        ):
            histogram, _ = np.histogram(
                angle_cell, bins=bins, range=(0.0, 180.0), weights=magnitude_cell
            )
            histogram = histogram.astype(float)
            histogram /= np.linalg.norm(histogram) + 1e-8
            descriptors.extend(histogram.tolist())
    return np.asarray(descriptors, dtype=float)


def process_clip(clip_dir: Path, source: str, dataset: Path) -> tuple[list[dict[str, object]], int]:
    clip_number = int(clip_dir.name.replace(source, ""))
    split = assigned_split(source, clip_number)
    ground_truth_dir = dataset / "Test" / f"{clip_dir.name}_gt" if source == "Test" else None
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=120, varThreshold=20, detectShadows=True
    )
    previous_gray: np.ndarray | None = None
    rows: list[dict[str, object]] = []
    missing_labels = 0

    for frame_index, frame_path in enumerate(sorted(clip_dir.glob("*.tif")), start=1):
        frame = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        foreground = subtractor.apply(frame)
        foreground = cv2.threshold(foreground, 200, 255, cv2.THRESH_BINARY)[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
        occupancy = float(np.mean(foreground > 0))
        grid_max, grid_variance = grid_concentration(foreground)
        components, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
        component_areas = stats[1:, cv2.CC_STAT_AREA] if components > 1 else np.asarray([])
        significant_components = int(np.sum(component_areas >= 8))

        if previous_gray is None:
            flow_mean = flow_std = flow_p95 = flow_direction_variance = 0.0
        else:
            flow = cv2.calcOpticalFlowFarneback(
                previous_gray, frame, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
            flow_mean = float(np.mean(magnitude))
            flow_std = float(np.std(magnitude))
            flow_p95 = float(np.percentile(magnitude, 95))
            flow_direction_variance = direction_variance(flow, magnitude)
        previous_gray = frame
        edges = cv2.Canny(frame, 50, 150)
        hog = spatial_hog(frame)

        if source == "Train":
            label = 0
        else:
            mask_path = ground_truth_dir / f"{frame_path.stem}.bmp"
            if not mask_path.exists():
                mask_path = ground_truth_dir / f"frame{frame_path.stem}.bmp"
            if not mask_path.exists():
                missing_labels += 1
                continue
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            label = int(mask is not None and np.any(mask > 0))

        row = {
                "frame_id": f"{clip_dir.name}_{frame_path.stem}",
                "source": source,
                "clip": clip_dir.name,
                "frame_number": frame_index,
                "split": split,
                "label": label,
                "foreground_occupancy": occupancy,
                "grid_max_occupancy": grid_max,
                "grid_occupancy_variance": grid_variance,
                "significant_components": significant_components,
                "flow_mean": flow_mean,
                "flow_std": flow_std,
                "flow_p95": flow_p95,
                "flow_direction_variance": flow_direction_variance,
                "intensity_mean": float(np.mean(frame)),
                "intensity_std": float(np.std(frame)),
                "edge_density": float(np.mean(edges > 0)),
            }
        row.update({f"hog_{index:03d}": float(value) for index, value in enumerate(hog)})
        rows.append(row)
    return rows, missing_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "UCSDped2")
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "risk" / "ucsd_features.csv"
    )
    args = parser.parse_args()
    all_rows: list[dict[str, object]] = []
    missing_labels = 0
    for source in ("Train", "Test"):
        source_dir = args.dataset / source
        for clip_dir in sorted(path for path in source_dir.iterdir() if path.is_dir() and "_gt" not in path.name):
            clip_rows, missing = process_clip(clip_dir, source, args.dataset)
            all_rows.extend(clip_rows)
            missing_labels += missing
            print(f"Processed {clip_dir.name}: {len(clip_rows)} labelled frames", flush=True)

    output = pd.DataFrame(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    summary = {
        "frames": len(output),
        "missing_test_labels_skipped": missing_labels,
        "split_frames": output.groupby("split").size().to_dict(),
        "split_anomalies": output.groupby("split")["label"].sum().to_dict(),
        "clips": output.groupby("split")["clip"].nunique().to_dict(),
    }
    (args.output.parent / "feature_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
