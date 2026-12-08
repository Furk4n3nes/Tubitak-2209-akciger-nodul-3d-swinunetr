"""Subset4 Doğrulama Seti Değerlendirme, Eşik Taraması ve Görselleştirme Modülü."""

import argparse
import glob
import json
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import seaborn as sns
from scipy.ndimage import label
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


def compute_confusion_matrices(
    model: SwinUNETR,
    val_dir: str,
    output_dir: str,
    device: torch.device,
    threshold: float = 0.70,
    min_voxels: int = 15,
) -> None:
    """Subset4 üzerinde yama (tespit) ve voksel bazlı karmaşıklık matrislerini hesaplar ve çizer."""
    val_files = sorted(glob.glob(os.path.join(val_dir, "*.npz")))
    p_tp = p_fp = p_fn = p_tn = 0
    v_tp = v_fp = v_fn = v_tn = 0

    with torch.no_grad():
        for fpath in tqdm(
            val_files, desc=f"Karmaşıklık Matrisi Hesaplanıyor (Eşik={threshold})"
        ):
            data = np.load(fpath)
            img = data["image"].astype(np.float32)
            msk = (data["label"] > 0).astype(np.uint8)

            inp = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()

            raw_pred = (prob > threshold).astype(np.uint8)

            labeled_arr, num_comp = label(raw_pred)
            pred = np.zeros_like(raw_pred)
            for c in range(1, num_comp + 1):
                if (labeled_arr == c).sum() >= min_voxels:
                    pred[labeled_arr == c] = 1

            if msk.sum() > 0:
                if (pred & msk).sum() > 0:
                    p_tp += 1
                else:
                    p_fn += 1
            else:
                if pred.sum() == 0:
                    p_tn += 1
                else:
                    p_fp += 1

            v_tp += int((pred & msk).sum())
            v_fp += int((pred & (1 - msk)).sum())
            v_fn += int(((1 - pred) & msk).sum())
            v_tn += int(((1 - pred) & (1 - msk)).sum())

    acc = (p_tp + p_tn) / (p_tp + p_tn + p_fp + p_fn + 1e-8)
    prec = p_tp / (p_tp + p_fp + 1e-8)
    rec = p_tp / (p_tp + p_fn + 1e-8)
    spec = p_tn / (p_tn + p_fp + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    v_dice = (2 * v_tp) / (2 * v_tp + v_fp + v_fn + 1e-8)

    print("\n" + "=" * 55)
    print(f"DOĞRULAMA SETİ (subset4) PERFORMANS ÖZETİ (Eşik: {threshold})")
    print("=" * 55)
    print(f"Doğruluk (Accuracy)        : %{acc * 100:.2f}")
    print(f"Duyarlılık (Sensitivity)   : %{rec * 100:.2f}  ({p_tp}/{p_tp + p_fn} nodül)")
    print(f"Özgüllük (Specificity)     : %{spec * 100:.2f}  ({p_tn}/{p_tn + p_fp} temiz yama)")
    print(f"Kesinlik (Precision)       : %{prec * 100:.2f}")
    print(f"F1-Skoru (Tespit Bazlı)    : %{f1 * 100:.2f}")
    print(f"Global Voksel Dice Skoru   : {v_dice:.4f}")
    print("=" * 55)

    cm_patch = np.array([[p_tn, p_fp], [p_fn, p_tp]])
    cm_patch_pct = cm_patch / cm_patch.sum(axis=1, keepdims=True) * 100

    cm_voxel = np.array([[v_tn, v_fp], [v_fn, v_tp]], dtype=np.float64)
    cm_voxel_pct = cm_voxel / cm_voxel.sum(axis=1, keepdims=True) * 100

    labels_patch = np.array(
        [
            [
                f"TN\n{p_tn}\n(%{cm_patch_pct[0, 0]:.1f})",
                f"FP\n{p_fp}\n(%{cm_patch_pct[0, 1]:.1f})",
            ],
            [
                f"FN\n{p_fn}\n(%{cm_patch_pct[1, 0]:.1f})",
                f"TP\n{p_tp}\n(%{cm_patch_pct[1, 1]:.1f})",
            ],
        ]
    )

    labels_voxel = np.array(
        [
            [
                f"TN\n{int(v_tn):,}\n(%{cm_voxel_pct[0, 0]:.2f})",
                f"FP\n{int(v_fp):,}\n(%{cm_voxel_pct[0, 1]:.2f})",
            ],
            [
                f"FN\n{int(v_fn):,}\n(%{cm_voxel_pct[1, 0]:.2f})",
                f"TP\n{int(v_tp):,}\n(%{cm_voxel_pct[1, 1]:.2f})",
            ],
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    class_names = ["Negatif (Temiz)", "Pozitif (Nodül)"]

    sns.heatmap(
        cm_patch_pct,
        annot=labels_patch,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 12, "weight": "bold"},
        linewidths=1.5,
        linecolor="white",
        ax=axes[0],
    )
    axes[0].set_title(
        f"Yama / Tespit Bazlı Karmaşıklık Matrisi\n(N={len(val_files)} Yama | Eşik={threshold})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    axes[0].set_xlabel("Model Tahmini", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Gerçek Etiket (Ground Truth)", fontsize=11, fontweight="bold")

    sns.heatmap(
        cm_voxel_pct,
        annot=labels_voxel,
        fmt="",
        cmap="Greens",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 11, "weight": "bold"},
        linewidths=1.5,
        linecolor="white",
        ax=axes[1],
    )
    axes[1].set_title(
        f"Voksel Bazlı Karmaşıklık Matrisi\n(Global Dice={v_dice:.3f} | Eşik={threshold})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    axes[1].set_xlabel("Model Tahmini", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Gerçek Etiket (Ground Truth)", fontsize=11, fontweight="bold")

    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrix_subset4.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Karmaşıklık matrisi kaydedildi: {save_path}")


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
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--min_voxels", type=int, default=15)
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
    compute_confusion_matrices(
        model,
        args.val_dir,
        args.output_dir,
        device,
        threshold=args.threshold,
        min_voxels=args.min_voxels,
    )
