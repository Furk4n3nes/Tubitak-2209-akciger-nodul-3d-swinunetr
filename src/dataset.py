"""3B Akciğer BT Yamaları için PyTorch Dataset ve Veri Artırma (Augmentation) Modülü."""

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class LunaPatchDataset(Dataset):
    """Sıkıştırılmış .npz 3B BT yamalarını yükleyen PyTorch Dataset sınıfı.

    Eğitim modunda (augment=True) üç eksende rastgele yansıtma (flip) ve
    aksiyel düzlemde 90 derece katlarında rastgele döndürme (rot90) uygular.
    """

    def __init__(self, file_list: List[str], augment: bool = False) -> None:
        self.file_list = file_list
        self.augment = augment

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data = np.load(self.file_list[idx])
        img = data["image"].astype(np.float32)
        msk = data["label"].astype(np.float32)

        if self.augment:
            # 3B eksenlerde (Z, Y, X) rastgele yansıtma
            for axis in (0, 1, 2):
                if np.random.rand() < 0.5:
                    img = np.flip(img, axis=axis).copy()
                    msk = np.flip(msk, axis=axis).copy()

            # Aksiyel düzlemde (Y, X) rastgele 90° döndürme
            k = np.random.randint(0, 4)
            if k > 0:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
                msk = np.rot90(msk, k=k, axes=(1, 2)).copy()

        img_tensor = torch.from_numpy(img).unsqueeze(0)
        msk_tensor = torch.from_numpy(msk).unsqueeze(0)
        return img_tensor, msk_tensor
