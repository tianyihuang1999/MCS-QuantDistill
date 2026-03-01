"""
CoNLL-2003 style NER/PII dataset loader.
Format: one token per line, empty line = new sentence, columns separated by space, last column = label.
"""
from pathlib import Path
from typing import List, Tuple, Optional
import torch
from torch.utils.data import Dataset


# Common BIO / B-I-O style labels for PII
DEFAULT_LABELS = (
    "O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"
)


def read_conll(file_path: str, label_col: int = -1) -> List[List[Tuple[str, str]]]:
    """
    Read CoNLL format file. Returns list of sentences, each sentence = list of (token, label).
    """
    sentences = []
    current = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if current:
                    sentences.append(current)
                    current = []
                continue
            parts = line.split()
            if len(parts) <= label_col:
                continue
            token, label = " ".join(parts[:label_col]), parts[label_col]
            current.append((token, label))
        if current:
            sentences.append(current)
    return sentences


def build_vocab(sentences: List[List[Tuple[str, str]]], special_tokens: Tuple[str, ...] = ("[PAD]", "[UNK]", "[CLS]", "[SEP]")):
    from collections import Counter
    tok2id = {t: i for i, t in enumerate(special_tokens)}
    c = Counter()
    for sent in sentences:
        for token, _ in sent:
            c[token] += 1
    for w, _ in c.most_common(50000):
        if w not in tok2id:
            tok2id[w] = len(tok2id)
    return tok2id


def build_label_vocab(sentences: List[List[Tuple[str, str]]], labels: Tuple[str, ...] = DEFAULT_LABELS):
    label2id = {lb: i for i, lb in enumerate(labels)}
    for sent in sentences:
        for _, lb in sent:
            if lb not in label2id:
                label2id[lb] = len(label2id)
    return label2id


class PIISequenceDataset(Dataset):
    def __init__(
        self,
        sentences: List[List[Tuple[str, str]]],
        token2id: dict,
        label2id: dict,
        max_len: int = 128,
        pad_token_id: int = 0,
    ):
        self.sentences = sentences
        self.token2id = token2id
        self.label2id = label2id
        self.max_len = max_len
        self.pad_token_id = pad_token_id

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> dict:
        sent = self.sentences[idx]
        unk = self.token2id.get("[UNK]", 1)
        ids = [self.token2id.get(t, unk) for t, _ in sent]
        labels = [self.label2id.get(lb, 0) for _, lb in sent]
        if len(ids) > self.max_len:
            ids, labels = ids[: self.max_len], labels[: self.max_len]
        pad_len = self.max_len - len(ids)
        attention_mask = [1] * len(ids) + [0] * pad_len
        ids = ids + [self.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len  # ignore_index for CE
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
