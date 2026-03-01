#!/usr/bin/env python3
"""Train image privacy model: Tiny CNN -> prune -> fine-tune -> optional INT8."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.image.train_image import main
if __name__ == "__main__":
    main()
