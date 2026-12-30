import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class SignaturePairDataset(Dataset):
    """Load labelled signature pairs for Siamese training."""

    def __init__(self, root, split="train"):

        self.root = Path(root).resolve()

        if split not in ("train", "validation", "test"):
            raise ValueError("Invalid dataset split.")

        self.split = split
        self.split_root = (self.root / split).resolve()

        csv_path = self.split_root / "pairs.csv"

        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            self.pairs = list(csv.DictReader(f))

        if not self.pairs:
            raise ValueError("Dataset is empty.")

    def __len__(self):
        return len(self.pairs)

    def load_tensor(self, relative_path):

        path = (self.root / relative_path).resolve()

        if not path.is_relative_to(self.split_root):
            raise ValueError("Image outside selected split.")

        with Image.open(path) as img:

            if img.size != (256, 128):
                raise ValueError(f"Invalid dimensions: {img.size}")

            image = np.array(
                img.convert("L"),
                dtype=np.float32
            )

        image = image / 255.0

        tensor = torch.from_numpy(image)

        return tensor.unsqueeze(0)

    def __getitem__(self, index):

        pair = self.pairs[index]

        image_a = self.load_tensor(pair["left"])
        image_b = self.load_tensor(pair["right"])

        label = float(pair["label"])

        if label not in (0.0, 1.0):
            raise ValueError("Invalid pair label.")

        return (
            image_a,
            image_b,
            torch.tensor(label, dtype=torch.float32)
        )
