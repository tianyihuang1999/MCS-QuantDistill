#!/usr/bin/env python3
"""Measure inference time and estimated energy for image/text models (Section 3.3)."""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.effort.measure import run_and_measure_time, estimate_energy_mj
from src.models.tiny_cnn import TinyCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_type", choices=["image", "text"], default="image")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--p_cpu_watts", type=float, default=2.0)
    p.add_argument("--repeat", type=int, default=100)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_sec = 0.0

    if args.model_type == "image":
        model = TinyCNN(num_classes=4, input_size=224).to(device)
        if args.checkpoint and Path(args.checkpoint).exists():
            state = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(state, strict=False)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224).to(device)
        def run():
            with torch.no_grad():
                model(dummy)
        times = [run_and_measure_time(run, baseline_sec)[0] for _ in range(args.repeat)]
    else:
        from src.models.micro_transformer import MicroTransformerForTokenClassification
        model = MicroTransformerForTokenClassification(
            vocab_size=30522, num_labels=9, d_model=256, nhead=4, num_layers=3, max_len=128
        ).to(device)
        if args.checkpoint and Path(args.checkpoint).exists():
            ckpt = torch.load(args.checkpoint, map_location=device)
            if "student" in ckpt:
                model.load_state_dict(ckpt["student"], strict=False)
            else:
                model.load_state_dict(ckpt, strict=False)
        model.eval()
        dummy_ids = torch.randint(0, 30000, (1, 128)).to(device)
        dummy_mask = torch.ones(1, 128).long().to(device)
        def run():
            with torch.no_grad():
                model(dummy_ids, dummy_mask)
        times = [run_and_measure_time(run, baseline_sec)[0] for _ in range(args.repeat)]

    t_avg_sec = sum(times) / len(times)
    t_avg_ms = t_avg_sec * 1000
    e_mj = estimate_energy_mj(t_avg_sec, args.p_cpu_watts)
    print(f"Model: {args.model_type}")
    print(f"T_process (avg): {t_avg_ms:.2f} ms")
    print(f"T_overhead: {t_avg_ms:.2f} ms (baseline=0)")
    print(f"E_overhead (est): {e_mj:.1f} mJ (P_cpu={args.p_cpu_watts} W)")


if __name__ == "__main__":
    main()
