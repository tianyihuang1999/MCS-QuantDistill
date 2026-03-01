"""
CoNLL-2003 data tokenized with BERT tokenizer for teacher/student distillation.
Word labels are expanded to subword level (first subword gets the label, rest get -100).
"""
from pathlib import Path
from typing import List, Tuple, Dict
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer

from .dataset import read_conll, DEFAULT_LABELS


def build_label_vocab_from_sentences(sentences: List[List[Tuple[str, str]]]) -> Dict[str, int]:
    label2id = {"O": 0}
    for sent in sentences:
        for _, lb in sent:
            if lb not in label2id:
                label2id[lb] = len(label2id)
    return label2id


class CoNLLBertDataset(Dataset):
    """Tokenize with BERT; one label per word (first subword gets label, rest -100)."""

    def __init__(
        self,
        sentences: List[List[Tuple[str, str]]],
        tokenizer: PreTrainedTokenizer,
        label2id: Dict[str, int],
        max_len: int = 128,
    ):
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> dict:
        sent = self.sentences[idx]
        words = [t for t, _ in sent]
        word_labels = [self.label2id.get(lb, 0) for _, lb in sent]
        input_ids = []
        labels = []
        for w, wlab in zip(words, word_labels):
            tok_ids = self.tokenizer.encode(w, add_special_tokens=False)
            input_ids.extend(tok_ids)
            labels.extend([wlab] + [-100] * (len(tok_ids) - 1))
        input_ids = [self.tokenizer.cls_token_id] + input_ids[: self.max_len - 2] + [self.tokenizer.sep_token_id]
        labels = [-100] + labels[: self.max_len - 2] + [-100]
        seq_len = len(input_ids)
        pad_len = self.max_len - seq_len
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = input_ids + [pad_id] * pad_len
        labels = labels + [-100] * pad_len
        attention_mask = [1] * seq_len + [0] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def get_bert_tokenized_dataloaders(
    train_path: str,
    eval_path: str,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 16,
    max_len: int = 128,
):
    train_sentences = read_conll(train_path) if Path(train_path).exists() else []
    eval_sentences = read_conll(eval_path) if Path(eval_path).exists() else []
    if not train_sentences:
        raise FileNotFoundError(f"No data at {train_path}")
    label2id = build_label_vocab_from_sentences(train_sentences)
    num_labels = len(label2id)
    vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
    train_ds = CoNLLBertDataset(train_sentences, tokenizer, label2id, max_len)
    eval_ds = CoNLLBertDataset(eval_sentences, tokenizer, label2id, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size)
    return train_loader, eval_loader, num_labels, vocab_size, label2id
