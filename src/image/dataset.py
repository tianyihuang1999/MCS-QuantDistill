"""
Image dataset for sensitive content recognition.
Classes: 0=face, 1=screen, 2=ID, 3=non-sensitive.
Expect directory structure: root/face/, root/screen/, root/ID/, root/non_sensitive/
Or a single folder with structure root/class_name/img.jpg
"""
import os
from pathlib import Path
from typing import List, Optional, Tuple
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T


CLASS_NAMES = ("face", "screen", "ID", "non_sensitive")
NUM_CLASSES = 4


def default_transform(input_size: int = 224, train: bool = True):
    if train:
        return T.Compose([
            T.Resize((input_size, input_size)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class SensitiveImageDataset(Dataset):
    def __init__(
        self,
        root: str,
        transform: Optional[T.Compose] = None,
        input_size: int = 224,
        train: bool = True,
    ):
        self.root = Path(root)
        self.transform = transform or default_transform(input_size, train)
        self.samples: List[Tuple[str, int]] = []
        for i, name in enumerate(CLASS_NAMES):
            folder = self.root / name
            if not folder.exists():
                folder = self.root / name.replace("_", "-")
            if folder.exists():
                for p in folder.iterdir():
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                        self.samples.append((str(p), i))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
