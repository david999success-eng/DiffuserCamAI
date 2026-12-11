import cv2
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset


class DiffuserDataset(Dataset):

    def __init__(
        self,
        root,
        image_size=256,
        scene_ids=None
    ):
        self.root = Path(root)
        self.original_dir = self.root / "original"
        self.distorted_dir = self.root / "distorted"

        self.image_size = image_size

        files = sorted(self.original_dir.glob("scene_*.png"))

        self.pairs = []

        for original in files:
            distorted = self.distorted_dir / original.name

            if distorted.exists():
                scene_id = original.stem

                if scene_ids is None or scene_id in scene_ids:
                    self.pairs.append((original, distorted))

        if not self.pairs:
            raise RuntimeError("No valid image pairs found.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        original_path, distorted_path = self.pairs[index]

        target = cv2.imread(
            str(original_path),
            cv2.IMREAD_GRAYSCALE
        )

        source = cv2.imread(
            str(distorted_path),
            cv2.IMREAD_GRAYSCALE
        )

        if target is None or source is None:
            raise RuntimeError("Image loading failed.")

        target = cv2.resize(
            target,
            (self.image_size, self.image_size)
        )

        source = cv2.resize(
            source,
            (self.image_size, self.image_size)
        )

        source = source.astype(np.float32) / 255.0
        target = target.astype(np.float32) / 255.0

        source = torch.from_numpy(source).unsqueeze(0)
        target = torch.from_numpy(target).unsqueeze(0)

        return source, target
