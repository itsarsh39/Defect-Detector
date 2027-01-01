# Industrial Metal Surface Defect Detector

A computer vision project that classifies 6 types of industrial metal surface defects using transfer learning with PyTorch and ResNet18, served through an interactive Gradio web interface.

## Defect Classes

- **Crazing** (`Crazing`)
- **Inclusion** (`Inclusion`)
- **Patches** (`Patches`)
- **Pitted** (`Pitted`)
- **Rolled-in Scale** (`Rolled`)
- **Scratches** (`Scratches`)

## Results

| Metric | Score |
| --- | --- |
| Validation Accuracy | **100.0%** |
| Unseen Test Accuracy | **95.83%** (69/72) |

- **Training Hardware:** NVIDIA RTX 4050 Laptop GPU
- **Precision:** Automatic Mixed Precision (`FP16`) via `torch.amp`
- **Model Weights:** Tracked directly in this repository (`best_defect_resnet18.pth`)

## Project Structure

```text
defect_detector/
├── app.py                     # Gradio web UI for interactive defect classification
├── best_defect_resnet18.pth   # Best trained ResNet18 model weights
├── evaluate_test.py           # Evaluates overall and per-class accuracy on the test set
├── train_transfer.py          # Transfer learning training script (ResNet18 + AMP)
├── requirements.txt           # Python dependencies
└── .gitignore
```

## Overview of Scripts

- **`train_transfer.py`**: Loads `data/train` and `data/valid` with `ImageFolder`, applies geometric augmentations (random horizontal/vertical flips and ±15° rotation) and ImageNet normalization at 224×224, freezes the pretrained `ResNet18` backbone, and trains a new linear classification head for 10 epochs using Adam (`lr=1e-3`), batch size `32`, and CUDA Automatic Mixed Precision (FP16). Saves the checkpoint with the highest validation accuracy to `best_defect_resnet18.pth`.
- **`evaluate_test.py`**: Loads `best_defect_resnet18.pth` and evaluates it on the unseen `data/test` split, printing both overall accuracy and per-class accuracy breakdowns.
- **`app.py`**: Launches a Gradio web app where users can upload a metal surface image and view the top 3 predicted defect classes with softmax confidence scores.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Gradio web app:**
   ```bash
   python app.py
   ```

   Open the local URL displayed in the terminal (by default `http://127.0.0.1:7860`) and upload a metal surface image to run inference.

> **Note:** `data/` is excluded from this repository via `.gitignore`. To reproduce training (`python train_transfer.py`) or test evaluation (`python evaluate_test.py`), place the dataset under `data/train`, `data/valid`, and `data/test` with one subfolder per class. Also note that `app.py` currently infers class names from `data/train` directory names (`Crazing`, `Inclusion`, `Patches`, `Pitted`, `Rolled`, `Scratches`).
