"""Tam Boy 3B Göğüs BT Üzerinde Sliding Window Çıkarım (Inference) Modülü.

MONAI sliding_window_inference (roi_size=96x96x96, overlap=0.5, mode="gaussian"),
akciğer maskeleme (binary_dilation) ve bağlı bileşen (connected component)
gürültü temizleme adımlarıyla tam boy 3B BT taramalarında nodül segmentasyonu yapar.
"""

import argparse
import os
from typing import Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from matplotlib.colors import ListedColormap
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR
from scipy.ndimage import binary_dilation, label

from preprocess import apply_hu_window, resample_image


def clean_connected_components(pred_mask: np.ndarray, min_voxels: int = 15) -> np.ndarray:
    """Belirtilen minimum voksel eşiğinin altındaki izole gürültü bileşenlerini temizler."""
    labeled_arr, num_comp = label(pred_mask)
    clean_pred = np.zeros_like(pred_mask, dtype=np.uint8)
    for comp_id in range(1, num_comp + 1):
        if (labeled_arr == comp_id).sum() >= min_voxels:
            clean_pred[labeled_arr == comp_id] = 1
    return clean_pred


def run_sliding_window(
    model: SwinUNETR,
    vol: np.ndarray,
    device: torch.device,
    roi_size: Tuple[int, int, int] = (96, 96, 96),
    sw_batch_size: int = 4,
    overlap: float = 0.5,
) -> np.ndarray:
    """Tam boy 3B BT hacmi üzerinde Gaussian ağırlıklı sliding window çıkarımı yapar."""
    inp = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
    use_amp = device.type == "cuda"

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        logits = sliding_window_inference(
            inputs=inp,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
            sw_device=device,
            device=torch.device("cpu"),
            progress=True,
        )
        prob_vol = torch.sigmoid(logits).squeeze().numpy()
    return prob_vol


def build_gt_mask(
    itk_img: sitk.Image,
    vol_shape: Tuple[int, int, int],
    patient_anns: pd.DataFrame,
) -> Tuple[np.ndarray, list]:
    """LUNA16 annotations.csv kayıtlarından 3B küresel ground-truth maskesi üretir."""
    gt_mask = np.zeros(vol_shape, dtype=np.uint8)
    nodule_coords = []

    for _, row in patient_anns.iterrows():
        world_pt = (float(row["coordX"]), float(row["coordY"]), float(row["coordZ"]))
        idx_xyz = itk_img.TransformPhysicalPointToIndex(world_pt)
        cz, cy, cx = idx_xyz[2], idx_xyz[1], idx_xyz[0]
        diam = float(row["diameter_mm"])
        nodule_coords.append((cz, cy, cx, diam))

        radius = max(1.5, diam / 2.0)
        r_int = int(np.ceil(radius)) + 1
        z0, z1 = max(0, cz - r_int), min(vol_shape[0], cz + r_int + 1)
        y0, y1 = max(0, cy - r_int), min(vol_shape[1], cy + r_int + 1)
        x0, x1 = max(0, cx - r_int), min(vol_shape[2], cx + r_int + 1)

        gz, gy, gx = np.ogrid[z0:z1, y0:y1, x0:x1]
        sphere = ((gz - cz) ** 2 + (gy - cy) ** 2 + (gx - cx) ** 2) <= (radius**2)
        gt_mask[z0:z1, y0:y1, x0:x1][sphere] = 1

    return gt_mask, nodule_coords


def visualize_full_ct(
    vol: np.ndarray,
    pred_mask: np.ndarray,
    save_path: str,
    gt_mask: Optional[np.ndarray] = None,
    target_nodule: Optional[Tuple[int, int, int, float]] = None,
) -> None:
    """Tam boy göğüs BT kesitinde canlı konturlu tahmin görselleştirmesi kaydeder."""
    cmap_gt = ListedColormap(["none", "#00FF66"])    # Parlak Yeşil
    cmap_pred = ListedColormap(["none", "#FF2A2A"])  # Parlak Kırmızı

    if target_nodule is not None:
        z_slice, cy, cx, diam = target_nodule
    elif pred_mask.sum() > 0:
        z_slice = int(np.argmax(pred_mask.sum(axis=(1, 2))))
        cy, cx, diam = vol.shape[1] // 2, vol.shape[2] // 2, 0.0
    else:
        z_slice = vol.shape[0] // 2
        cy, cx, diam = vol.shape[1] // 2, vol.shape[2] // 2, 0.0

    n_cols = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 6))

    axes[0].imshow(vol[z_slice], cmap="gray")
    axes[0].set_title(f"Tam Boy Göğüs BT (Z={z_slice})", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    pred_ax_idx = 2 if gt_mask is not None else 1
    if gt_mask is not None:
        axes[1].imshow(vol[z_slice], cmap="gray")
        axes[1].imshow(gt_mask[z_slice], cmap=cmap_gt, vmin=0, vmax=1, alpha=0.55)
        axes[1].contour(gt_mask[z_slice], levels=[0.5], colors="#00FF66", linewidths=1.5)
        axes[1].add_patch(
            patches.Rectangle(
                (cx - 22, cy - 22),
                44,
                44,
                linewidth=1.5,
                edgecolor="#00FF66",
                facecolor="none",
                linestyle="--",
            )
        )
        axes[1].set_title(
            f"Gerçek Nodül (Yeşil | {diam:.1f} mm)", fontsize=12, fontweight="bold"
        )
        axes[1].axis("off")

    axes[pred_ax_idx].imshow(vol[z_slice], cmap="gray")
    axes[pred_ax_idx].imshow(
        pred_mask[z_slice], cmap=cmap_pred, vmin=0, vmax=1, alpha=0.55
    )
    if pred_mask[z_slice].sum() > 0:
        axes[pred_ax_idx].contour(
            pred_mask[z_slice], levels=[0.5], colors="#FF2A2A", linewidths=1.5
        )
    if target_nodule is not None:
        axes[pred_ax_idx].add_patch(
            patches.Rectangle(
                (cx - 22, cy - 22),
                44,
                44,
                linewidth=1.5,
                edgecolor="#FF2A2A",
                facecolor="none",
                linestyle="--",
            )
        )

    title = "3B SwinUNETR Tahmini (Kırmızı)"
    if gt_mask is not None:
        inter = (pred_mask & gt_mask).sum()
        dice_3d = (2.0 * inter + 1e-5) / (pred_mask.sum() + gt_mask.sum() + 1e-5)
        title = f"3B SwinUNETR Tahmini (3B Dice: {dice_3d:.2f})"

    axes[pred_ax_idx].set_title(title, fontsize=12, fontweight="bold")
    axes[pred_ax_idx].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Görsel kaydedildi: {save_path}")


def infer_scan(
    mhd_path: str,
    ckpt_path: str,
    output_path: str,
    lung_mask_path: Optional[str] = None,
    annotations_csv: Optional[str] = None,
    threshold: float = 0.5,
    min_voxels: int = 15,
    overlap: float = 0.5,
    dilation_iters: int = 10,
) -> None:
    """Tek bir tam boy .mhd göğüs BT taraması üzerinde uçtan uca 3B çıkarım yapar."""
    uid = os.path.splitext(os.path.basename(mhd_path))[0]
    itk_img = resample_image(sitk.ReadImage(mhd_path), is_label=False)
    vol = sitk.GetArrayFromImage(itk_img).astype(np.float32)
    vol = apply_hu_window(vol, hu_min=-1000.0, hu_max=400.0)

    lung_mask = None
    if lung_mask_path and os.path.exists(lung_mask_path):
        itk_lung = resample_image(sitk.ReadImage(lung_mask_path), is_label=True)
        lung_mask = binary_dilation(
            sitk.GetArrayFromImage(itk_lung) > 0, iterations=dilation_iters
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinUNETR(
        in_channels=1,
        out_channels=1,
        feature_size=48,
        spatial_dims=3,
        use_checkpoint=False,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    prob_vol = run_sliding_window(model, vol, device=device, overlap=overlap)
    if lung_mask is not None:
        prob_vol = prob_vol * lung_mask

    raw_pred = (prob_vol > threshold).astype(np.uint8)
    pred_mask = clean_connected_components(raw_pred, min_voxels=min_voxels)

    gt_mask = None
    target_nodule = None
    if annotations_csv and os.path.exists(annotations_csv):
        ann_df = pd.read_csv(annotations_csv)
        patient_anns = ann_df[ann_df["seriesuid"] == uid]
        if len(patient_anns) > 0:
            gt_mask, nodule_coords = build_gt_mask(itk_img, vol.shape, patient_anns)
            target_nodule = max(nodule_coords, key=lambda x: x[3])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    visualize_full_ct(
        vol=vol,
        pred_mask=pred_mask,
        save_path=output_path,
        gt_mask=gt_mask,
        target_nodule=target_nodule,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tam Boy 3B Göğüs BT Sliding Window Çıkarım Betiği"
    )
    parser.add_argument("--mhd_path", type=str, required=True, help="BT .mhd dosya yolu")
    parser.add_argument(
        "--ckpt_path", type=str, default="checkpoints/best_swinunetr.pth"
    )
    parser.add_argument(
        "--output_path", type=str, default="results/full_ct_prediction.png"
    )
    parser.add_argument("--lung_mask_path", type=str, default=None)
    parser.add_argument("--annotations_csv", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min_voxels", type=int, default=15)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--dilation_iters", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    infer_scan(
        mhd_path=args.mhd_path,
        ckpt_path=args.ckpt_path,
        output_path=args.output_path,
        lung_mask_path=args.lung_mask_path,
        annotations_csv=args.annotations_csv,
        threshold=args.threshold,
        min_voxels=args.min_voxels,
        overlap=args.overlap,
        dilation_iters=args.dilation_iters,
    )
