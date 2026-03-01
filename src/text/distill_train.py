"""
PII recognition: knowledge distillation from BERT teacher to micro Transformer student (Section 3.2.2).
L_student = α * L_KD + (1-α) * L_CE
Soft labels with temperature τ.
"""
import argparse
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path

from transformers import AutoModelForTokenClassification, AutoTokenizer

from ..models.micro_transformer import MicroTransformerForTokenClassification

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.5,
    num_labels: int = 9,
) -> torch.Tensor:
    """
    L_KD = (1/L) * Σ τ² * D_KL(p_T || p_S)
    p_T(c) = exp(z_T,c/τ) / Z_T, p_S(c) = exp(z_S,c/τ) / Z_S
    L_CE = cross-entropy(student, hard labels)
    L = α * L_KD + (1-α) * L_CE
    """
    # Ignore padding: labels == -100
    mask = (labels >= 0).float()
    L = mask.sum(dim=1).clamp(min=1)
    B, seq_len, C = student_logits.shape

    # Softmax with temperature
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    p_student = F.softmax(student_logits / temperature, dim=-1)
    # KL per position, then mean over non-padding
    kl = F.kl_div(
        (p_student + 1e-8).log(),
        p_teacher,
        reduction="none",
    ).sum(dim=-1)
    kl = (kl * mask).sum(dim=1) / L
    L_KD = (temperature ** 2) * kl.mean()

    # Hard label CE (ignore_index=-100)
    flat_logits = student_logits.view(-1, C)
    flat_labels = labels.view(-1)
    L_CE = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100)

    return alpha * L_KD + (1 - alpha) * L_CE


@torch.no_grad()
def evaluate_token_accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_labels: int) -> float:
    """Token-level accuracy (excluding padding)."""
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids, attention_mask)
        pred = logits.argmax(dim=-1)
        mask = labels >= 0
        correct += ((pred == labels) & mask).sum().item()
        total += mask.sum().item()
    return correct / total if total else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_file", type=str, default="data/conll2003/train.txt", help="CoNLL train path")
    p.add_argument("--eval_file", type=str, default="data/conll2003/valid.txt")
    p.add_argument("--teacher_model", type=str, default="bert-base-uncased")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--temperature", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.5, help="KD weight")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--save_dir", type=str, default="./checkpoints/text")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.train_file).exists():
        logger.error("No CoNLL data. Place train.txt (CoNLL-2003 format) at e.g. data/conll2003/train.txt and re-run.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    from .dataset_bert import get_bert_tokenized_dataloaders
    train_loader, eval_loader, num_labels, vocab_size, label2id = get_bert_tokenized_dataloaders(
        args.train_file, args.eval_file, tokenizer, args.batch_size, args.max_len
    )
    teacher = AutoModelForTokenClassification.from_pretrained(
        args.teacher_model,
        num_labels=num_labels,
    ).to(device)
    teacher.eval()

    # Student: micro Transformer (BERT vocab size for same input_ids)
    student = MicroTransformerForTokenClassification(
        vocab_size=vocab_size,
        num_labels=num_labels,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        max_len=args.max_len,
    ).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)

    for ep in range(args.epochs):
        student.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.no_grad():
                teacher_out = teacher(input_ids=input_ids, attention_mask=attention_mask)
                teacher_logits = teacher_out.logits
            opt.zero_grad()
            student_logits = student(input_ids, attention_mask)
            loss = distillation_loss(
                student_logits, teacher_logits, labels,
                temperature=args.temperature, alpha=args.alpha, num_labels=num_labels,
            )
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / n_batches if n_batches else 0.0
        eval_acc = evaluate_token_accuracy(student, eval_loader, device, num_labels)
        logger.info("Epoch %d/%d loss=%.4f eval_token_acc=%.4f", ep + 1, args.epochs, avg_loss, eval_acc)
    torch.save({"student": student.state_dict(), "label2id": label2id}, save_dir / "student_distill.pt")
    logger.info("Saved student_distill.pt")


if __name__ == "__main__":
    main()
