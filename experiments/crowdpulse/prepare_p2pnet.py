"""Convert Mall annotations into the official P2PNet list/text format."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frames", type=Path, default=BASE / "artifacts" / "mall" / "frames.csv"
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=BASE / "artifacts" / "mall" / "annotations.csv",
    )
    parser.add_argument(
        "--output", type=Path, default=BASE / "artifacts" / "p2pnet_mall"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels_dir = args.output / "annotations"
    labels_dir.mkdir(exist_ok=True)

    frames = pd.read_csv(args.frames)
    annotations = pd.read_csv(args.annotations)
    grouped = {key: value for key, value in annotations.groupby("frame_id")}
    lists: dict[str, list[str]] = {"train": [], "validation": [], "test": []}

    for row in frames.itertuples(index=False):
        points = grouped.get(row.frame_id)
        if points is None or len(points) != row.ground_truth_count:
            raise RuntimeError(f"Annotation count mismatch for {row.frame_id}")
        label_path = labels_dir / f"{row.frame_id}.txt"
        with label_path.open("w", encoding="utf-8") as handle:
            for point in points.itertuples(index=False):
                handle.write(f"{point.x:.6f} {point.y:.6f}\n")

        # Paths in P2PNet list files are relative to --data_root.
        # args.output is experiments/crowdpulse/artifacts/p2pnet_mall; reaching
        # the repository root requires four parents.
        image_for_list = f"../../../../{row.image_path}"
        label_for_list = f"annotations/{row.frame_id}.txt"
        lists[row.split].append(f"{image_for_list} {label_for_list}")

    for split, lines in lists.items():
        (args.output / f"mall_{split}.list").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    # Compatibility aliases used by the official loader. Training sees only
    # train frames; periodic evaluation sees validation, never the test split.
    (args.output / "shanghai_tech_part_a_train.list").write_text(
        "\n".join(lists["train"]) + "\n", encoding="utf-8"
    )
    (args.output / "shanghai_tech_part_a_test.list").write_text(
        "\n".join(lists["validation"]) + "\n", encoding="utf-8"
    )
    print(
        "Prepared P2PNet Mall data: "
        + ", ".join(f"{name}={len(lines)}" for name, lines in lists.items())
    )


if __name__ == "__main__":
    main()
