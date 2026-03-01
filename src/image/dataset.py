"""
Image dataset for sensitive content recognition.
Classes: 0=face, 1=screen, 2=ID, 3=non-sensitive.
Expect directory structure: root/face/, root/screen/, root/ID/, root/non_sensitive/
"""
import random
from pathlib import Path
from typing import List, Optional, Tuple
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T


CLASS_NAMES = ("face", "screen", "ID", "non_sensitive")
NUM_CLASSES = 4
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def default_transform(input_size: int = 224, train: bool = True) -> T.Compose:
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


def _collect_samples(root: Path) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    for i, name in enumerate(CLASS_NAMES):
        folder = root / name
        if not folder.exists():
            folder = root / name.replace("_", "-")
        if folder.exists():
            for p in folder.iterdir():
                if p.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append((str(p), i))
    return samples


class SensitiveImageDataset(Dataset):
    """Image dataset with optional train/val split from the same root."""

    def __init__(
        self,
        root: str,
        transform: Optional[T.Compose] = None,
        input_size: int = 224,
        train: bool = True,
        val_ratio: float = 0.0,
        seed: int = 42,
    ):
        self.root = Path(root)
        self.transform = transform or default_transform(input_size, train)
        all_samples = _collect_samples(self.root)
        if val_ratio > 0 and val_ratio < 1:
            # Stratified split: split per class then merge
            rng = random.Random(seed)
            train_samples: List[Tuple[str, int]] = []
            val_samples: List[Tuple[str, int]] = []
            for c in range(NUM_CLASSES):
                class_samples = [(p, l) for p, l in all_samples if l == c]
                rng.shuffle(class_samples)
                n_val = max(0, int(len(class_samples) * val_ratio))
                train_samples.extend(class_samples[n_val:])
                val_samples.extend(class_samples[:n_val])
            self.samples = train_samples if train else val_samples
        else:
            self.samples = all_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
