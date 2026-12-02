"""3B SwinUNETR Akciğer Nodülü Segmentasyonu Eğitim Modülü.

Sıfırdan 3B SwinUNETR (feature_size=48) modelini DiceFocalLoss, AdamW,
CosineAnnealingLR ve FP16 AMP (Automatic Mixed Precision) kullanarak eğitir;
en iyi ağırlıkları (best_swinunetr.pth) ve eğitim geçmişini (history.json) kaydeder.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from monai.losses import DiceFocalLoss
from monai.networks.nets import SwinUNETR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LunaPatchDataset


def build_model(device: torch.device, use_checkpoint: bool = True) -> SwinUNETR:
    """Sıfırdan 3B SwinUNETR (feature_size=48) modelini oluşturur."""
    model = SwinUNETR(
        in_channels=1,
        out_channels=1,
        feature_size=48,
        spatial_dims=3,
        use_checkpoint=use_checkpoint,
    ).to(device)
    return model


def train(
    patch_dir: str,
    ckpt_dir: str,
    epochs: int = 40,
    batch_size: int = 4,
    lr: float = 1e-4,
    num_workers: int = 2,
) -> None:
    """3B SwinUNETR modelini AMP destekli döngü ile eğitir ve metrikleri kaydeder."""
    os.makedirs(ckpt_dir, exist_ok=True)

    train_files = sorted(glob.glob(os.path.join(patch_dir, "train", "*.npz")))
    val_files = sorted(glob.glob(os.path.join(patch_dir, "val", "*.npz")))
    print(f"Eğitim yaması: {len(train_files)} | Doğrulama yaması: {len(val_files)}")

    train_loader = DataLoader(
        LunaPatchDataset(train_files, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        LunaPatchDataset(val_files, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_model(device, use_checkpoint=True)

    criterion = DiceFocalLoss(
        sigmoid=True, squared_pred=True, lambda_dice=1.0, lambda_focal=1.0
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_dice = 0.0
    history = {"train_loss": [], "val_loss": [], "val_pos_dice": []}

    print(f"\n3B SwinUNETR Eğitimi Başlıyor ({epochs} Epoch, AMP={use_amp})...\n")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        train_bar = tqdm(
            train_loader, desc=f"Epoch {epoch:02d}/{epochs} [Train]", leave=False
        )
        for imgs, msks in train_bar:
            imgs = imgs.to(device, non_blocking=True)
            msks = msks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs)
                loss = criterion(preds, msks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_val = loss.item()
            train_loss += loss_val
            train_bar.set_postfix(loss=f"{loss_val:.4f}")

        scheduler.step()
        train_loss /= len(train_loader)

        # Doğrulama (Validation)
        model.eval()
        val_loss = 0.0
        pos_dices = []

        val_bar = tqdm(
            val_loader, desc=f"Epoch {epoch:02d}/{epochs} [Val]  ", leave=False
        )
        with torch.no_grad():
            for imgs, msks in val_bar:
                imgs = imgs.to(device, non_blocking=True)
                msks = msks.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    preds = model(imgs)
                    loss = criterion(preds, msks)

                loss_val = loss.item()
                val_loss += loss_val
                val_bar.set_postfix(loss=f"{loss_val:.4f}")

                probs = torch.sigmoid(preds)
                pred_bin = (probs > 0.5).float()

                for b in range(msks.shape[0]):
                    if msks[b].sum() > 0:
                        inter = (pred_bin[b] * msks[b]).sum().item()
                        denom = pred_bin[b].sum().item() + msks[b].sum().item()
                        pos_dices.append((2.0 * inter + 1e-5) / (denom + 1e-5))

        val_loss /= len(val_loader)
        mean_pos_dice = float(np.mean(pos_dices)) if pos_dices else 0.0
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_pos_dice"].append(mean_pos_dice)

        saved_tag = ""
        if mean_pos_dice > best_val_dice:
            best_val_dice = mean_pos_dice
            torch.save(
                model.state_dict(), os.path.join(ckpt_dir, "best_swinunetr.pth")
            )
            saved_tag = "  <-- [EN İYİ MODEL KAYDEDİLDİ]"

        with open(os.path.join(ckpt_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"Epoch [{epoch:02d}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Dice (Pozitif): {mean_pos_dice:.4f} | Süre: {elapsed:.1f}s{saved_tag}"
        )

    print(f"\nEğitim tamamlandı! En yüksek doğrulama Dice skoru: {best_val_dice:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3B SwinUNETR Eğitim Betiği")
    parser.add_argument("--patch_dir", type=str, default="data/patches")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        patch_dir=args.patch_dir,
        ckpt_dir=args.ckpt_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
    )
