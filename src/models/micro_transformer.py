"""
Micro Transformer for PII sequence labeling (Section 3.2.1).
Few layers, small hidden size, few heads - suitable for on-device inference.
"""
import math
import torch
import torch.nn as nn
from typing import Optional


class MicroTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x, _ = self.self_attn(src, src, src, key_padding_mask=mask)
        src = self.norm1(src + self.dropout(x))
        x = self.linear2(self.dropout(torch.relu(self.linear1(src))))
        return self.norm2(src + self.dropout(x))


class MicroTransformerForTokenClassification(nn.Module):
    """
    Micro Transformer for token-level classification (e.g. PII / NER).
    Input: token ids (B, L), output: logits (B, L, num_labels).
    """

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        max_len: int = 512,
        padding_idx: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.layers = nn.ModuleList([
            MicroTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # input_ids: (B, L)
        x = self.embed(input_ids) + self.pos[:, : input_ids.size(1)]
        x = self.dropout(x)
        # attention_mask: 1 = ignore (padding). MHA key_padding_mask: True = ignore
        mask = None if attention_mask is None else (attention_mask == 0)  # (B, L)
        for layer in self.layers:
            x = layer(x, mask)
        logits = self.classifier(x)
        return logits  # (B, L, num_labels)
