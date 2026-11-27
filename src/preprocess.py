"""LUNA16 3B BT Ön İşleme ve Yama (Patch) Üretim Modülü.

Bu modül LUNA16 veri setindeki .mhd/.raw akciğer BT taramalarını okur,
1x1x1 mm izotropik çözünürlüğe yeniden örnekler, [-1000, 400] HU aralığında
pencereleyip [0, 1] aralığına normalize eder ve eğitim/doğrulama için
96x96x96 boyutunda pozitif (nodüllü) ve negatif (temiz) 3B yamalar üretir.
"""

import argparse
import glob
import os
from typing import Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm


PATCH_SIZE = 96
HALF_PATCH = PATCH_SIZE // 2
TARGET_SPACING = (1.0, 1.0, 1.0)


def resample_image(
    itk_image: sitk.Image,
    target_spacing: Tuple[float, float, float] = TARGET_SPACING,
    is_label: bool = False,
) -> sitk.Image:
    """SimpleITK görüntüsünü hedef izotropik voksel aralığına yeniden örnekler."""
    original_spacing = itk_image.GetSpacing()
    original_size = itk_image.GetSize()
    new_size = [
        int(round(osz * ospc / tspc))
        for osz, ospc, tspc in zip(original_size, original_spacing, target_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(itk_image.GetDirection())
    resampler.SetOutputOrigin(itk_image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(-1000 if not is_label else 0)
    resampler.SetInterpolator(
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    )
    return resampler.Execute(itk_image)


def apply_hu_window(
    volume: np.ndarray,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
) -> np.ndarray:
    """BT hacmini [-1000, 400] HU akciğer penceresinde kırpar ve [0, 1] aralığına ölçekler."""
    clipped = np.clip(volume, hu_min, hu_max)
    return (clipped - hu_min) / (hu_max - hu_min)


def extract_cube(
    vol: np.ndarray,
    center_zyx: Tuple[int, int, int],
    patch_size: int = PATCH_SIZE,
    pad_val: float = 0.0,
) -> np.ndarray:
    """Verilen (z, y, x) merkezinden patch_size^3 boyutunda 3B yama keser (gerekirse pad uygular)."""
    half = patch_size // 2
    z, y, x = center_zyx
    z0, z1 = z - half, z + half
    y0, y1 = y - half, y + half
    x0, x1 = x - half, x + half

    pad_z0, pad_z1 = max(0, -z0), max(0, z1 - vol.shape[0])
    pad_y0, pad_y1 = max(0, -y0), max(0, y1 - vol.shape[1])
    pad_x0, pad_x1 = max(0, -x0), max(0, x1 - vol.shape[2])

    sub = vol[
        max(0, z0) : min(vol.shape[0], z1),
        max(0, y0) : min(vol.shape[1], y1),
        max(0, x0) : min(vol.shape[2], x1),
    ]
    if any([pad_z0, pad_z1, pad_y0, pad_y1, pad_x0, pad_x1]):
        sub = np.pad(
            sub,
            ((pad_z0, pad_z1), (pad_y0, pad_y1), (pad_x0, pad_x1)),
            mode="constant",
            constant_values=pad_val,
        )
    return sub


def generate_patches(
    data_dir: str,
    output_dir: str,
    val_subset: str = "subset4",
    seed: int = 42,
) -> None:
    """LUNA16 taramalarından eğitim (subset0-3) ve doğrulama (subset4) 3B yamalarını üretir."""
    os.makedirs(os.path.join(output_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "val"), exist_ok=True)

    ann_df = pd.read_csv(os.path.join(data_dir, "annotations.csv"))
    all_mhd = glob.glob(os.path.join(data_dir, "**", "*.mhd"), recursive=True)
    mhd_files = [p for p in all_mhd if "seg-lungs-LUNA16" not in p]
    lung_seg_files = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in all_mhd
        if "seg-lungs-LUNA16" in p
    }

    np.random.seed(seed)
    saved_train, saved_val = 0, 0

    for mhd_path in tqdm(mhd_files, desc="3B BT Taramaları İşleniyor"):
        uid = os.path.splitext(os.path.basename(mhd_path))[0]
        patient_anns = ann_df[ann_df["seriesuid"] == uid]
        if len(patient_anns) == 0:
            continue

        subset = next(
            (part for part in mhd_path.split(os.sep) if part.startswith("subset")),
            "subset0",
        )
        split = "val" if subset == val_subset else "train"
        out_dir = os.path.join(output_dir, split)

        if os.path.exists(os.path.join(out_dir, f"{uid}_pos_0.npz")):
            continue

        try:
            itk_img = resample_image(sitk.ReadImage(mhd_path), is_label=False)
            vol = sitk.GetArrayFromImage(itk_img).astype(np.float32)  # (Z, Y, X)
            vol = apply_hu_window(vol, hu_min=-1000.0, hu_max=400.0)

            full_mask = np.zeros_like(vol, dtype=np.uint8)
            nodule_centers = []

            for _, row in patient_anns.iterrows():
                world_pt = (
                    float(row["coordX"]),
                    float(row["coordY"]),
                    float(row["coordZ"]),
                )
                idx_xyz = itk_img.TransformPhysicalPointToIndex(world_pt)
                cz, cy, cx = idx_xyz[2], idx_xyz[1], idx_xyz[0]
                nodule_centers.append((cz, cy, cx))

                radius = max(1.5, float(row["diameter_mm"]) / 2.0)
                r_int = int(np.ceil(radius)) + 1

                z_min, z_max = max(0, cz - r_int), min(vol.shape[0], cz + r_int + 1)
                y_min, y_max = max(0, cy - r_int), min(vol.shape[1], cy + r_int + 1)
                x_min, x_max = max(0, cx - r_int), min(vol.shape[2], cx + r_int + 1)

                gz, gy, gx = np.ogrid[z_min:z_max, y_min:y_max, x_min:x_max]
                sphere = ((gz - cz) ** 2 + (gy - cy) ** 2 + (gx - cx) ** 2) <= (
                    radius**2
                )
                full_mask[z_min:z_max, y_min:y_max, x_min:x_max][sphere] = 1

            lung_vol = None
            if uid in lung_seg_files:
                itk_lung = resample_image(
                    sitk.ReadImage(lung_seg_files[uid]), is_label=True
                )
                lung_vol = sitk.GetArrayFromImage(itk_lung)

            for i, (cz, cy, cx) in enumerate(nodule_centers):
                # 1. Pozitif Yama (+-12 mm rastgele merkez kaydırma)
                jz = cz + np.random.randint(-12, 13)
                jy = cy + np.random.randint(-12, 13)
                jx = cx + np.random.randint(-12, 13)

                pos_img = extract_cube(vol, (jz, jy, jx), pad_val=0.0).astype(
                    np.float16
                )
                pos_msk = extract_cube(full_mask, (jz, jy, jx), pad_val=0).astype(
                    np.uint8
                )
                np.savez_compressed(
                    os.path.join(out_dir, f"{uid}_pos_{i}.npz"),
                    image=pos_img,
                    label=pos_msk,
                )

                # 2. Negatif Yama (akciğer içinde, nodüllere en az 48 mm uzak)
                neg_center = None
                if lung_vol is not None:
                    lung_coords = np.argwhere(lung_vol > 0)
                    if len(lung_coords) > 0:
                        for _ in range(30):
                            cand = lung_coords[np.random.randint(0, len(lung_coords))]
                            if all(
                                np.linalg.norm(cand - np.array(nc)) > 48
                                for nc in nodule_centers
                            ):
                                neg_center = tuple(cand)
                                break

                if neg_center is None:
                    neg_center = (
                        np.random.randint(
                            HALF_PATCH, max(HALF_PATCH + 1, vol.shape[0] - HALF_PATCH)
                        ),
                        np.random.randint(
                            HALF_PATCH, max(HALF_PATCH + 1, vol.shape[1] - HALF_PATCH)
                        ),
                        np.random.randint(
                            HALF_PATCH, max(HALF_PATCH + 1, vol.shape[2] - HALF_PATCH)
                        ),
                    )

                neg_img = extract_cube(vol, neg_center, pad_val=0.0).astype(np.float16)
                neg_msk = extract_cube(full_mask, neg_center, pad_val=0).astype(
                    np.uint8
                )
                np.savez_compressed(
                    os.path.join(out_dir, f"{uid}_neg_{i}.npz"),
                    image=neg_img,
                    label=neg_msk,
                )

                if split == "train":
                    saved_train += 2
                else:
                    saved_val += 2

        except Exception as exc:
            print(f"Hata ({uid}): {exc}")

    print(
        f"\nİşlem tamamlandı! Yeni eğitim yaması: {saved_train}, doğrulama yaması: {saved_val}"
    )
    print(f"Toplam Train dosyası: {len(os.listdir(os.path.join(output_dir, 'train')))}")
    print(f"Toplam Val dosyası: {len(os.listdir(os.path.join(output_dir, 'val')))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LUNA16 3B BT ön işleme ve 96x96x96 yama üretici"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True, help="LUNA16 veri seti kök dizini"
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/patches", help="Çıktı yama klasörü"
    )
    parser.add_argument(
        "--val_subset", type=str, default="subset4", help="Doğrulama alt kümesi"
    )
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_patches(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        val_subset=args.val_subset,
        seed=args.seed,
    )
