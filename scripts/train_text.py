#!/usr/bin/env python3
"""Train text PII model: BERT teacher -> micro Transformer student (knowledge distillation)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.text.distill_train import main
if __name__ == "__main__":
    main()
