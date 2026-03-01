"""
Channel pruning based on L1-norm of filters (Section 3.1.2).
Γ_i = ||W_i||_1; prune the fraction of filters with smallest Γ_i.
Tailored for TinyCNN: prune pointwise conv output channels in each block.
"""
import torch
import torch.nn as nn
import copy
from typing import List, Optional

from ..models.tiny_cnn import TinyCNN, DepthwiseSeparableConv2d


def compute_filter_l1(weight: torch.Tensor) -> torch.Tensor:
    """Weight shape (C_out, C_in, K, K). Return L1 per filter, shape (C_out,)."""
    return weight.abs().sum(dim=(1, 2, 3))


def prune_tiny_cnn(model: TinyCNN, prune_ratio: float) -> TinyCNN:
    """
    Prune TinyCNN by L1-norm channel pruning (Section 3.1.2).
    Prunes output channels of each DepthwiseSeparableConv2d pointwise layer.
    Returns a new model; run fine-tuning after.
    """
    assert 0 < prune_ratio < 1
    model = copy.deepcopy(model)
    # Work on features: blocks of (DepthwiseSeparableConv2d, BatchNorm2d, ReLU)
    new_modules: List[nn.Module] = []
    prev_keep: Optional[List[int]] = None  # indices to keep from previous block output
    feats = list(model.features)
    idx = 0
    while idx < len(feats):
        m = feats[idx]
        if isinstance(m, DepthwiseSeparableConv2d):
            # Prune pointwise output channels by L1
            pw = m.pointwise
            gamma = compute_filter_l1(pw.weight.data)
            n_out = pw.weight.size(0)
            k_remove = max(1, int(n_out * prune_ratio))
            _, remove_idx = torch.topk(gamma, k_remove, largest=False)
            keep_idx = [i for i in range(n_out) if i not in remove_idx.tolist()]

            dw = m.depthwise
            if prev_keep is not None:
                w = dw.weight.data.clone()
                keep = torch.as_tensor(prev_keep, device=w.device)
                new_dw = nn.Conv2d(
                    len(prev_keep), len(prev_keep), dw.kernel_size,
                    stride=dw.stride, padding=dw.padding, groups=len(prev_keep)
                ).to(w.device)
                new_dw.weight.data = w[keep][:, keep].clone()
                new_dw.bias.data = dw.bias.data[keep].clone() if dw.bias is not None else None
                m.depthwise = new_dw
                new_pw = nn.Conv2d(len(prev_keep), len(keep_idx), 1).to(pw.weight.device)
                keep_t = torch.as_tensor(keep_idx, device=pw.weight.device)
                prev_t = torch.as_tensor(prev_keep, device=pw.weight.device)
                new_pw.weight.data = pw.weight.data[keep_t][:, prev_t].clone()
                new_pw.bias.data = pw.bias.data[keep_idx].clone() if pw.bias is not None else None
                m.pointwise = new_pw
            else:
                new_pw = nn.Conv2d(pw.in_channels, len(keep_idx), 1).to(pw.weight.device)
                new_pw.weight.data = pw.weight.data[keep_idx].clone()
                new_pw.bias.data = pw.bias.data[keep_idx].clone() if pw.bias is not None else None
                m.pointwise = new_pw

            bn = feats[idx + 1]
            if isinstance(bn, nn.BatchNorm2d):
                new_bn = nn.BatchNorm2d(len(keep_idx)).to(bn.weight.device)
                new_bn.weight.data = bn.weight.data[keep_idx].clone()
                new_bn.bias.data = bn.bias.data[keep_idx].clone()
                new_bn.running_mean = bn.running_mean[keep_idx].clone()
                new_bn.running_var = bn.running_var[keep_idx].clone()
                new_modules.append(m)
                new_modules.append(new_bn)
                new_modules.append(feats[idx + 2])
                idx += 3
            else:
                new_modules.append(m)
                idx += 1
            prev_keep = keep_idx
            continue
        idx += 1

    model.features = nn.Sequential(*new_modules)
    last_c = len(prev_keep) if prev_keep is not None else 128
    old_fc = model.classifier[2]  # original Linear
    model.classifier = nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(last_c, model.num_classes),
    ).to(next(model.parameters()).device)
    model.classifier[2].weight.data = old_fc.weight.data[:, prev_keep].clone()
    model.classifier[2].bias.data = old_fc.bias.data.clone()
    return model
