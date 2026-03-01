"""
Train Tiny CNN for image sensitive content recognition (Section 3.1).
Steps: 1) Train base model (cross-entropy), 2) Channel pruning, 3) Fine-tune, 4) Optional INT8 quantization.
"""
import argparse
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from ..models.tiny_cnn import TinyCNN
from .dataset import SensitiveImageDataset, NUM_CLASSES
from .pruning import prune_tiny_cnn
from .quantization import quantize_tiny_cnn_simple

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total if total else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="./data/images", help="Image dataset root (class subdirs)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--prune_ratio", type=float, default=0.4, help="Channel prune ratio (e.g. 0.4 = 40%)")
    p.add_argument("--finetune_epochs", type=int, default=10, help="Epochs after pruning")
    p.add_argument("--quantize", action="store_true", help="Apply INT8 PTQ after pruning")
    p.add_argument("--save_dir", type=str, default="./checkpoints/image")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--input_size", type=int, default=224)
    p.add_argument("--val_ratio", type=float, default=0.2, help="Fraction of data for validation (0 = use same as train)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SensitiveImageDataset(
        args.data_root, train=True, input_size=args.input_size, val_ratio=args.val_ratio
    )
    val_ds = SensitiveImageDataset(
        args.data_root, train=False, input_size=args.input_size, val_ratio=args.val_ratio
    )
    if len(train_ds) == 0:
        logger.error("No images found. Create data_root with subdirs: face/, screen/, ID/, non_sensitive/")
        return
    if len(val_ds) == 0:
        logger.warning("Validation set is empty; using train set for validation.")
        val_ds = train_ds
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = TinyCNN(num_classes=NUM_CLASSES, input_size=args.input_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(args.epochs):
        loss = train_epoch(model, train_loader, opt, device)
        acc = evaluate(model, val_loader, device)
        logger.info("Epoch %d/%d loss=%.4f val_acc=%.4f", ep + 1, args.epochs, loss, acc)
    torch.save(model.state_dict(), save_dir / "tiny_cnn_fp32.pt")
    logger.info("Saved tiny_cnn_fp32.pt")

    # Pruning
    model = prune_tiny_cnn(model, args.prune_ratio)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr * 0.1)
    for ep in range(args.finetune_epochs):
        loss = train_epoch(model, train_loader, opt, device)
        acc = evaluate(model, val_loader, device)
        logger.info("Pruned finetune %d/%d loss=%.4f val_acc=%.4f", ep + 1, args.finetune_epochs, loss, acc)
    torch.save(model.state_dict(), save_dir / "tiny_cnn_pruned.pt")
    logger.info("Saved tiny_cnn_pruned.pt")

    if args.quantize:
        calib_loader = DataLoader(train_ds, batch_size=32, shuffle=False)
        calib_batch = next(iter(calib_loader))[0]
        qmodel = quantize_tiny_cnn_simple(model, calib_batch)
        torch.save(qmodel.state_dict(), save_dir / "tiny_cnn_int8.pt")
        logger.info("Saved tiny_cnn_int8.pt")


if __name__ == "__main__":
    main()
