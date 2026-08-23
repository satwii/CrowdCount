"""Fine-tune the repository CSRNet checkpoint on Mall point annotations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "workspace"))
from model import CSRNet  # noqa: E402


class MallDensityDataset(Dataset):
    def __init__(self, manifest: Path, annotations: Path, split: str) -> None:
        with manifest.open(encoding="utf-8") as handle:
            self.frames = [row for row in csv.DictReader(handle) if row["split"] == split]
        with annotations.open(encoding="utf-8") as handle:
            points = list(csv.DictReader(handle))
        self.points: dict[str, list[tuple[float, float]]] = {}
        for point in points:
            self.points.setdefault(point["frame_id"], []).append((float(point["x"]), float(point["y"])))
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.frames[index]
        image = Image.open(ROOT / row["image_path"]).convert("RGB")
        original_width, original_height = image.size
        image = image.resize((1024, 768), Image.Resampling.BILINEAR)
        density = np.zeros((96, 128), dtype=np.float32)
        for x, y in self.points[row["frame_id"]]:
            output_x = int(np.clip(x / original_width * 128, 0, 127))
            output_y = int(np.clip(y / original_height * 96, 0, 95))
            density[output_y, output_x] += 1.0
        density = cv2.GaussianBlur(density, (0, 0), sigmaX=1.5, sigmaY=1.5)
        # OpenCV preserves mass except for small border loss; restore exact count.
        if density.sum() > 0:
            density *= len(self.points[row["frame_id"]]) / density.sum()
        return (
            self.transform(image),
            torch.from_numpy(density).unsqueeze(0),
            torch.tensor(float(row["ground_truth_count"]), dtype=torch.float32),
        )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    errors = []
    with torch.no_grad():
        for images, _, counts in loader:
            prediction = model(images.to(device)).sum(dim=(1, 2, 3)).cpu()
            errors.extend(torch.abs(prediction - counts).tolist())
    return float(np.mean(errors))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--weights", type=Path, default=ROOT / "workspace" / "CSRNet.pth")
    parser.add_argument("--output", type=Path, default=BASE / "artifacts" / "csrnet_finetuned")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CSRNet fine-tuning requires a CUDA-visible host environment")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = BASE / "artifacts" / "mall" / "frames.csv"
    annotations = BASE / "artifacts" / "mall" / "annotations.csv"
    train_data = MallDensityDataset(manifest, annotations, "train")
    validation_data = MallDensityDataset(manifest, annotations, "validation")
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True
    )
    validation_loader = DataLoader(
        validation_data, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    model = CSRNet(load_weights=True)
    checkpoint = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=False)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    map_loss = nn.MSELoss()
    best_mae = float("inf")
    history = []
    print(
        f"Starting CSRNet fine-tuning on {device}: "
        f"{len(train_data)} train / {len(validation_data)} validation frames, "
        f"batch size {args.batch_size}, {args.epochs} epochs",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for batch_index, (images, targets, counts) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            counts = counts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images)
            density_loss = map_loss(prediction, targets) * 1000.0
            count_loss = map_loss(prediction.sum(dim=(1, 2, 3)), counts) * 0.01
            loss = density_loss + count_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            if batch_index == 1 or batch_index % args.log_interval == 0 or batch_index == len(train_loader):
                allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                print(
                    f"epoch {epoch}/{args.epochs} batch {batch_index}/{len(train_loader)} "
                    f"loss={epoch_losses[-1]:.6f} gpu_memory={allocated:.2f}GiB",
                    flush=True,
                )
        print(f"epoch {epoch}: running validation...", flush=True)
        validation_mae = evaluate(model, validation_loader, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(epoch_losses)), "validation_mae": validation_mae}
        history.append(record)
        print(json.dumps(record), flush=True)
        torch.save(model.state_dict(), args.output / "latest.pth")
        if validation_mae < best_mae:
            best_mae = validation_mae
            torch.save(model.state_dict(), args.output / "best.pth")
    (args.output / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation MAE: {best_mae:.4f}")


if __name__ == "__main__":
    main()
