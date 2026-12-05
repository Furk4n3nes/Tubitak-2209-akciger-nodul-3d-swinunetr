"""Subset4 Doğrulama Seti Değerlendirme, Eşik Taraması ve Görselleştirme Modülü."""

import argparse
import glob
import json
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from monai.networks.nets import SwinUNETR
from tqdm import tqdm


def plot_training_curves(history_path: str, output_dir: str) -> None:
    """Eğitim/doğrulama kaybı ve doğrulama Dice skoru eğrilerini çizer."""
    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Eğitim ve Doğrulama Kaybı (DiceFocalLoss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    best_ep = int(np.argmax(history["val_pos_dice"])) + 1
    best_dc = max(history["val_pos_dice"])
    axes[1].plot(
        epochs, history["val_pos_dice"], color="green", linewidth=2, label="Val Pos Dice"
    )
    axes[1].scatter(
        [best_ep],
        [best_dc],
        color="red",
        zorder=5,
        label=f"En İyi: {best_dc:.4f} (Ep {best_ep})",
    )
    axes[1].set_title("Doğrulama Hacimsel Dice Skoru (subset4)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Skoru")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close(fig)


def evaluate_thresholds(
    model: SwinUNETR,
    val_dir: str,
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7),
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Subset4 üzerinde çoklu eşik değerleri için Dice, Sensitivity ve Specificity hesaplar."""
    val_files = sorted(glob.glob(os.path.join(val_dir, "*.npz")))
    stats = {t: {"dices": [], "tp": 0, "fn": 0, "tn": 0, "fp": 0} for t in thresholds}
    vis_samples = []

    with torch.no_grad():
        for fpath in tqdm(val_files, desc="Subset4 Değerlendiriliyor"):
            data = np.load(fpath)
            img = data["image"].astype(np.float32)
            msk = data["label"].astype(np.uint8)

            inp = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()

            is_pos = msk.sum() > 0

            for t in thresholds:
                pred = (prob > t).astype(np.uint8)
                if is_pos:
                    inter = (pred & msk).sum()
                    denom = pred.sum() + msk.sum()
                    dice = (2.0 * inter + 1e-5) / (denom + 1e-5)
                    stats[t]["dices"].append(dice)
                    if inter > 0:
                        stats[t]["tp"] += 1
                    else:
                        stats[t]["fn"] += 1
                else:
                    if pred.sum() < 10:
                        stats[t]["tn"] += 1
                    else:
                        stats[t]["fp"] += 1

            if is_pos and msk.sum() > 150 and len(vis_samples) < 4:
                vis_samples.append((os.path.basename(fpath), img, msk, prob))

    print("\n" + "=" * 78)
    print(
        f"{'Eşik':<6} | {'Ort. Dice':<10} | {'Yakalama (Sensitivity)':<24} | {'Negatif Doğruluk (Specificity)':<30}"
    )
    print("-" * 78)
    for t in thresholds:
        s = stats[t]
        mean_d = float(np.mean(s["dices"])) if s["dices"] else 0.0
        sens = s["tp"] / (s["tp"] + s["fn"] + 1e-8) * 100
        spec = s["tn"] / (s["tn"] + s["fp"] + 1e-8) * 100
        print(
            f"{t:<6.1f} | {mean_d:<10.4f} | %{sens:5.1f} ({s['tp']}/{s['tp']+s['fn']} nodül)     | "
            f"%{spec:5.1f} ({s['tn']}/{s['tn']+s['fp']} temiz yama)"
        )
    print("=" * 78)
    return vis_samples


def plot_predictions_vivid(
    vis_samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    output_dir: str,
    threshold: float = 0.5,
) -> None:
    """Seçili doğrulama yamalarında canlı renkli ve konturlu 3B tahmin karşılaştırması çizer."""
    if not vis_samples:
        return

    cmap_gt = ListedColormap(["none", "#00FF66"])    # Parlak Yeşil (Gerçek Maske)
    cmap_pred = ListedColormap(["none", "#FF2A2A"])  # Parlak Kırmızı (Model Tahmini)

    fig, axes = plt.subplots(len(vis_samples), 4, figsize=(16, 4 * len(vis_samples)))
    axes = np.atleast_2d(axes)

    for i, (_, img, msk, prob) in enumerate(vis_samples):
        z = int(np.argmax(msk.sum(axis=(1, 2))))
        pred_bin = (prob > threshold).astype(np.uint8)

        inter = (pred_bin & msk).sum()
        dice = (2.0 * inter + 1e-5) / (pred_bin.sum() + msk.sum() + 1e-5)

        axes[i, 0].imshow(img[z], cmap="gray")
        axes[i, 0].set_title(f"BT Kesiti (Z={z})", fontsize=11, fontweight="bold")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(img[z], cmap="gray")
        axes[i, 1].imshow(msk[z], cmap=cmap_gt, vmin=0, vmax=1, alpha=0.45)
        axes[i, 1].contour(msk[z], levels=[0.5], colors="#00FF66", linewidths=1.5)
        axes[i, 1].set_title("Gerçek Maske (Ground Truth)", fontsize=11, fontweight="bold")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(img[z], cmap="gray")
        axes[i, 2].imshow(pred_bin[z], cmap=cmap_pred, vmin=0, vmax=1, alpha=0.45)
        axes[i, 2].contour(pred_bin[z], levels=[0.5], colors="#FF2A2A", linewidths=1.5)
        axes[i, 2].set_title(
            f"Model Tahmini (Dice: {dice:.2f})", fontsize=11, fontweight="bold"
        )
        axes[i, 2].axis("off")

        axes[i, 3].imshow(img[z], cmap="gray")
        axes[i, 3].imshow(pred_bin[z], cmap=cmap_pred, vmin=0, vmax=1, alpha=0.35)
        axes[i, 3].contour(msk[z], levels=[0.5], colors="#00FF66", linewidths=1.8)
        axes[i, 3].contour(
            pred_bin[z], levels=[0.5], colors="#FF2A2A", linewidths=1.2, linestyles="--"
        )
        axes[i, 3].set_title(
            "Karşılaştırma (Yeşil: Gerçek / Kırmızı: Tahmin)",
            fontsize=10,
            fontweight="bold",
        )
        axes[i, 3].axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "subset4_predictions_vivid.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def load_model(ckpt_path: str, device: torch.device) -> SwinUNETR:
    """Eğitilmiş 3B SwinUNETR ağırlıklarını yükler."""
    model = SwinUNETR(
        in_channels=1,
        out_channels=1,
        feature_size=48,
        spatial_dims=3,
        use_checkpoint=False,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Subset4 Doğrulama ve Metrik Analizi")
    parser.add_argument("--val_dir", type=str, default="data/patches/val")
    parser.add_argument("--ckpt_path", type=str, default="checkpoints/best_swinunetr.pth")
    parser.add_argument("--history_path", type=str, default="checkpoints/history.json")
    parser.add_argument("--output_dir", type=str, default="results")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if os.path.exists(args.history_path):
        plot_training_curves(args.history_path, args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt_path, device)
    vis_samples = evaluate_thresholds(model, args.val_dir, device)
    plot_predictions_vivid(vis_samples, args.output_dir, threshold=0.5)
