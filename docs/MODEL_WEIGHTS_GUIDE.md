# Model Weights & Checkpoint Integration Guide

This platform strictly separates **network architecture**, **ImageNet pretraining**, **fine-tuned Chest X-ray weights**, and **integration test doubles**.

When no trained Chest X-ray checkpoint exists, the backend defaults to `MODEL_RUNTIME_MODE=strict`, marks AI inference as **UNAVAILABLE**, and refuses to emit fabricated clinical predictions.

---

## 1. Expected Checkpoint Locations

- **Primary Model (DenseNet-121)**: `./checkpoints/densenet121_cxr.pt` (configured via `MODEL_CHECKPOINT_PATH`)
- **Comparison Model (Swin Transformer)**: `./checkpoints/swin_t_cxr.pt` (configured via `SWIN_CHECKPOINT_PATH`)

---

## 2. Required Checkpoint Payload Format

Checkpoints saved by `ml/train.py` (or converted from an external fine-tuned run) must be a PyTorch dictionary containing explicit verification metadata so the loader can distinguish genuine fine-tuned CXR checkpoints from random or ImageNet-only backbones:

```python
checkpoint = {
    "architecture": "densenet121",           # or "swin_t"
    "model_version": "densenet121-cxr-v1.0.0",
    "trained_for_cxr": True,                 # MUST be True for strict mode acceptance
    "pretrained_imagenet_only": False,       # MUST be False
    "training_dataset": "NIH-ChestXray14",   # e.g., NIH-ChestXray14 / CheXpert
    "labels": [
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
        "Mass", "Nodule", "Pneumonia", "Pneumothorax",
        "Consolidation", "Edema", "Emphysema", "Fibrosis",
        "Pleural_Thickening", "Hernia"
    ],
    "thresholds": {
        "Atelectasis": 0.42,
        "...": 0.50
    },
    "validation_metrics": {
        "macro_auroc": 0.84
    },
    "state_dict": model.state_dict(),
}
torch.save(checkpoint, "checkpoints/densenet121_cxr.pt")
```

---

## 3. Stanford CheXpert Dataset Manifest Preparation (No Redistribution)

CheXpert (`https://stanfordmlgroup.github.io/competitions/chexpert/`) is hosted on Stanford AIMI Redivis (`https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x`) and requires accepting Stanford's Research Use Agreement. Raw radiographs are **never** stored in or redistributed through Git.

After downloading `CheXpert-v1.0-small` locally, convert its official `train.csv` and `valid.csv` into platform manifests using `backend/ml/prepare_chexpert.py`:

```bash
backend/.venv/bin/python backend/ml/prepare_chexpert.py \
  --input-csv /path/to/CheXpert-v1.0-small/train.csv \
  --output-csv /path/to/manifests/chexpert_train.csv \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --label-schema chexpert14 \
  --uncertainty-policy u-mixed

backend/.venv/bin/python backend/ml/prepare_chexpert.py \
  --input-csv /path/to/CheXpert-v1.0-small/valid.csv \
  --output-csv /path/to/manifests/chexpert_val.csv \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --label-schema chexpert14 \
  --uncertainty-policy u-mixed
```

Official CheXpert test-set labels are published separately by Stanford ML Group at `https://github.com/rajpurkarlab/cheXpert-test-set-labels`.

---

## 4. Training & Evaluation Scripts

Prepare a manifest CSV with `image_path` and binary columns for the 14 pathology labels (with explicit `train`, `val`, `test` splits so thresholds are tuned strictly on `val` and evaluated once on untouched `test`):

```bash
# Train DenseNet-121
backend/.venv/bin/python ml/train.py \
  --model densenet121 \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --output checkpoints/densenet121_cxr.pt

# Train Swin Transformer comparison model
backend/.venv/bin/python ml/train.py \
  --model swin_t \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --output checkpoints/swin_t_cxr.pt

# Evaluate on untouched test set (using thresholds tuned on val)
backend/.venv/bin/python ml/evaluate.py \
  --model densenet121 \
  --checkpoint checkpoints/densenet121_cxr.pt \
  --val-csv /path/to/val.csv \
  --test-csv /path/to/test.csv \
  --output-dir reports/eval_densenet121
```

---

## 5. Integration Test Mode (Software Testing Only)

When real trained weights are unavailable and you need to verify software integration or run automated E2E tests:

- Set `MODEL_RUNTIME_MODE=integration_test`.
- The backend initializes a deterministic fixed-seed `DenseNet121` test double (`densenet121-test-double-v1`).
- Every prediction, Grad-CAM artifact, structured draft report, and UI panel is explicitly labeled as **INTEGRATION TEST MODE — NOT A REAL CLINICAL PREDICTION**.
