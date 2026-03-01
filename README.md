# MCS Quantitative Distillation

**Source code** for the paper *Research on Privacy Filtering and Effort Balance of Mobile Crowd Sensing Data Based on Quantitative Distillation Algorithm* (Mobile Crowd Sensing: Balancing Privacy and Effort via Quantitative Distillation). This repository contains the lightweight privacy-filtering framework supporting **image sensitive-content recognition** and **text PII recognition** in mobile crowd sensing (MCS), and the **effort balance** evaluation described in the paper.

## Overview

1. **Image privacy filtering (§3.1)**
   - **Tiny CNN**: Lightweight convolutional network (depthwise separable convolutions), 4 classes: face / screen / ID / non-sensitive.
   - **Channel pruning**: Remove a fraction of channels with smallest L1 norm Γ_i = ‖W_i‖_1, then fine-tune.
   - **8-bit integer quantization**: Post-training static quantization (INT8) to reduce latency and storage.

2. **Text PII recognition (§3.2)**
   - **Teacher**: BERT (e.g. `bert-base-uncased`) for sequence labeling.
   - **Student**: Micro Transformer (few layers, small hidden size, few heads).
   - **Knowledge distillation**: Soft labels with temperature τ; loss L = α·L_KD + (1−α)·L_CE.

3. **Effort balance (§3.3)**
   - T_overhead = T_process − T_baseline
   - E_overhead ≈ P_cpu · T_process − E_baseline
   - Use `src/effort/measure.py` to measure inference time and estimate energy.

## Project structure

```
MCS-QuantDistill/
├── config/
│   └── default.yaml       # Default hyperparameters
├── scripts/
│   ├── train_image.py     # Train image model (Tiny CNN → prune → fine-tune → optional INT8)
│   ├── train_text.py      # Train text model (BERT teacher → student distillation)
│   └── measure_effort.py  # Measure inference time and energy
├── src/
│   ├── config.py          # YAML config loader
│   ├── models/
│   │   ├── tiny_cnn.py
│   │   └── micro_transformer.py
│   ├── image/
│   │   ├── dataset.py     # Image dataset (class subdirs, optional train/val split)
│   │   ├── pruning.py     # L1 channel pruning
│   │   ├── quantization.py
│   │   └── train_image.py
│   ├── text/
│   │   ├── dataset.py     # CoNLL-format loader
│   │   ├── dataset_bert.py
│   │   └── distill_train.py
│   └── effort/
│       └── measure.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

From the repo root:

```bash
pip install -r requirements.txt
```

Or install the package in editable mode (so `src` is on the path):

```bash
pip install -e .
```

Main dependencies: `torch`, `torchvision`, `transformers`, `pyyaml`, `Pillow`.

## Data

### Image

- Directory layout: `data/images/face/`, `data/images/screen/`, `data/images/ID/`, `data/images/non_sensitive/`, with images in the corresponding class folder.
- Compatible with a PASCAL VOC subset or custom 4-class labeled data.

### Text (CoNLL-2003 style)

- One token per line; blank line = end of sentence; last column = label (e.g. B-PER, I-PER, O).
- Place `train.txt` and `valid.txt` under e.g. `data/conll2003/`.

## Usage

### Train image model

```bash
python scripts/train_image.py --data_root ./data/images --epochs 30 --prune_ratio 0.4 --val_ratio 0.2 --quantize
```

- Use `--val_ratio 0.2` for an 80/20 train/validation split from the same directory (default). Use `--val_ratio 0` to use all data for both train and val.
- Outputs: `checkpoints/image/tiny_cnn_fp32.pt`, `tiny_cnn_pruned.pt`, and with `--quantize` also INT8 weights.

### Train text PII model (distillation)

```bash
python scripts/train_text.py --train_file data/conll2003/train.txt --eval_file data/conll2003/valid.txt --teacher_model bert-base-uncased
```

- BERT teacher + Micro Transformer student (knowledge distillation); checkpoint saved to `checkpoints/text/student_distill.pt`.

### Measure effort (time and energy)

```bash
python scripts/measure_effort.py --model_type image --checkpoint checkpoints/image/tiny_cnn_pruned.pt --p_cpu_watts 2.0
python scripts/measure_effort.py --model_type text --checkpoint checkpoints/text/student_distill.pt
```

- Reports average inference time (ms) and estimated energy (mJ) from P_cpu.

## Citation

If you use this code, please cite our paper:

*Mobile Crowd Sensing: Balancing Privacy and Effort via Quantitative Distillation* (Research on Privacy Filtering and Effort Balance of Mobile Crowd Sensing Data Based on Quantitative Distillation Algorithm).

## License

See the license file or the paper for terms (e.g. CC BY 4.0).
