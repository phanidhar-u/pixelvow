"""Training pipeline for PixelVow Dual-Stream U-Net with MLflow experiment tracking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mlflow
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from pixelvow.forensics import prepare_model_inputs
from pixelvow.model import DualStreamUNet, FocalDiceLoss
from pixelvow.synthetic_data import generate_synthetic_split


class TamperDataset(Dataset):
    """PyTorch Dataset returning (rgb_tensor, forensic_tensor, mask_tensor)."""

    def __init__(self, records: List[Tuple[str, str, str]], input_size: int = 384) -> None:
        self.records = records
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path, mask_path, _ = self.records[idx]
        rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)

        rgb_t, for_t, _, _ = prepare_model_inputs(rgb, input_size=self.input_size)
        mask_resized = cv2.resize(mask, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask_resized > 127).astype(np.float32)[None, ...]

        return (
            torch.from_numpy(rgb_t[0]),
            torch.from_numpy(for_t[0]),
            torch.from_numpy(mask_bin),
        )


def compute_segmentation_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    preds = (torch.sigmoid(logits) > threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1.0 - targets)).sum().item()
    fn = ((1.0 - preds) * targets).sum().item()

    iou = tp / (tp + fp + fn + 1e-6)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-6)
    return {"iou": iou, "f1": f1}


def train(
    data_dir: str = "data/synthetic",
    output_dir: str = "artifacts",
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 1e-3,
    input_size: int = 384,
    num_train: int = 96,
    num_val: int = 24,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_records = generate_synthetic_split(Path(data_dir) / "train", num_samples=num_train, seed=42)
    val_records = generate_synthetic_split(Path(data_dir) / "val", num_samples=num_val, seed=101)

    train_loader = DataLoader(TamperDataset(train_records, input_size=input_size), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TamperDataset(val_records, input_size=input_size), batch_size=batch_size, shuffle=False)

    model = DualStreamUNet(pretrained_rgb=False).to(device)
    criterion = FocalDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    mlflow.set_tracking_uri(f"sqlite:///{(out_path / 'mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment("PixelVow-DualStream-Segmentation")

    best_score = -1.0
    best_ckpt = out_path / "best_model.pt"
    history: List[Dict[str, float]] = []

    with mlflow.start_run(run_name="dual_stream_mobilenetv3_srm_ela"):
        mlflow.log_params(
            {
                "architecture": "DualStreamUNet(MobileNetV3-Small + ForensicELA/SRM)",
                "loss": "FocalDiceLoss(alpha=0.75, gamma=2.0)",
                "input_size": input_size,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "num_train": num_train,
                "num_val": num_val,
                "device": str(device),
            }
        )

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            train_loss = 0.0
            for rgb_b, for_b, mask_b in train_loader:
                rgb_b, for_b, mask_b = rgb_b.to(device), for_b.to(device), mask_b.to(device)
                optimizer.zero_grad()
                mask_logits, cls_logit = model(rgb_b, for_b)
                loss = criterion(mask_logits, cls_logit, mask_b)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * rgb_b.size(0)
            scheduler.step()
            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0
            all_logits, all_targets = [], []
            with torch.no_grad():
                for rgb_b, for_b, mask_b in val_loader:
                    rgb_b, for_b, mask_b = rgb_b.to(device), for_b.to(device), mask_b.to(device)
                    mask_logits, cls_logit = model(rgb_b, for_b)
                    loss = criterion(mask_logits, cls_logit, mask_b)
                    val_loss += loss.item() * rgb_b.size(0)
                    all_logits.append(mask_logits.cpu())
                    all_targets.append(mask_b.cpu())
            val_loss /= len(val_loader.dataset)
            metrics = compute_segmentation_metrics(torch.cat(all_logits), torch.cat(all_targets))
            elapsed = time.perf_counter() - t0

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_iou": round(metrics["iou"], 4),
                "val_f1": round(metrics["f1"], 4),
                "epoch_sec": round(elapsed, 2),
            }
            history.append(row)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_iou": metrics["iou"],
                    "val_f1": metrics["f1"],
                },
                step=epoch,
            )
            print(f"[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} IoU={metrics['iou']:.4f} F1={metrics['f1']:.4f} ({elapsed:.1f}s)")

            if metrics["f1"] >= best_score:
                best_score = metrics["f1"]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "input_size": input_size,
                        "val_iou": metrics["iou"],
                        "val_f1": metrics["f1"],
                    },
                    best_ckpt,
                )

        mlflow.log_metric("best_val_f1", best_score)

    (out_path / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PixelVow Dual-Stream Forgery Localization Model")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--num-train", type=int, default=96)
    parser.add_argument("--num-val", type=int, default=24)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()

    ckpt = train(
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        input_size=args.input_size,
        num_train=args.num_train,
        num_val=args.num_val,
    )
    print(f"Saved best checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
