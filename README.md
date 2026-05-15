# TinyWorld AI — Offline OCR System (PyTorch Edition)

> World-class AI that fits inside 10 MB. Fully offline text extraction from images and scanned documents.

## Overview

TinyWorld AI is a lightweight, fully offline Optical Character Recognition (OCR) system. This version uses **PyTorch** for neural network training and inference, with a **Convolutional Neural Network (CNN)** for significantly improved recognition accuracy.

### Key Specifications

| Specification | Value |
|---|---|
| **Model Size** | < 4 MB (well under 10 MB limit) |
| **Inference Latency** | < 1 second per image |
| **Hardware** | 2 CPU cores, 2 GB RAM |
| **Dependencies** | Python 3.8+, NumPy, OpenCV, PyTorch |
| **Internet** | Not required (fully offline) |
| **Architecture** | CNN (Conv→Pool→Conv→Pool→FC→FC) |

### What Changed from NumPy Version

| Component | NumPy Version | PyTorch Version |
|---|---|---|
| **Neural Network** | 2-layer MLP (784→256→62) | CNN with 2 conv layers + 2 FC layers |
| **Training** | Manual forward/backward in NumPy | PyTorch autograd + Adam optimizer |
| **Model Format** | `.npz` (NumPy arrays) | `.pt` (PyTorch state_dict) |
| **Preprocessing** | OpenCV | OpenCV (unchanged) |
| **Post-processing** | Rule-based | Rule-based (unchanged) |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Requirements:
- `numpy` — numerical operations
- `opencv-python` — image preprocessing
- `torch` — neural network inference
- `torchvision` — data utilities

### 2. Train the Model

```bash
cd core
python train_model.py
```

Training options:
```bash
python train_model.py --epochs 50 --lr 0.001 --batch 128 --samples 50000
```

### 3. Run OCR on an Image

```bash
cd core
python pipeline.py <path_to_image>
```

Examples:
```bash
# Run on a typed-text image
python pipeline.py ../image.png

# Run with debug images
python pipeline.py ../image.png --debug
```

### 4. Output

```
[Phase-1] Preprocessing...
  -> 0.023s
[Phase-2] Text region detection...
  -> 4 lines detected (0.007s)
[Phase-3] Character segmentation...
  -> 6 characters, 0 spaces (0.004s)
[Phase-4] Character recognition (PyTorch CNN)...
  [Phase-4] PyTorch CNN loaded (3542.1 KB)
  -> (0.050s)
[Phase-5] Text post-processing...
  -> (0.001s)

[TOTAL] Pipeline completed in 0.081s

========== OCR OUTPUT ==========
<extracted text here>
================================
```

## Architecture

TinyWorld AI uses a modular **5-phase pipeline**:

```
Input Image
    |
    v
Phase 1: Preprocessing (OpenCV)
    - Grayscale conversion
    - Noise removal (median filtering)
    - Adaptive thresholding
    - Deskew correction
    |
    v
Phase 2: Text Region Detection (OpenCV)
    - Connected component analysis
    - Noise/artifact filtering
    - Line grouping via vertical overlap clustering
    |
    v
Phase 3: Character Segmentation (OpenCV)
    - Per-line contour extraction
    - Broken character merging
    - 28x28 normalization
    - Word boundary detection (space insertion)
    |
    v
Phase 4: Character Recognition (PyTorch CNN)
    - 2-layer CNN: Conv(32)→Pool→Conv(64)→Pool→FC(256)→FC(62)
    - BatchNorm + Dropout for robustness
    - Batch inference for speed
    - 62 classes: A-Z, a-z, 0-9
    - Template matching fallback for low-confidence
    |
    v
Phase 5: Text Post-processing
    - OCR confusion correction (0/O, 1/l, 5/S, etc.)
    - Dictionary-based validation
    - Reverse confusion resolution
    |
    v
Output Text
```

## CNN Architecture Details

```
TinyCNN(
  (features): Sequential(
    Conv2d(1, 32, 3, padding=1)  →  BatchNorm2d(32)  →  ReLU  →  MaxPool2d(2)
    Conv2d(32, 64, 3, padding=1) →  BatchNorm2d(64)  →  ReLU  →  MaxPool2d(2)
  )
  (classifier): Sequential(
    Flatten()
    Linear(3136, 256)  →  ReLU  →  Dropout(0.3)
    Linear(256, 62)
  )
)

Total Parameters: ~900,000
Model Size:       ~3.5 MB (float32)
```

## File Structure

```
TinyWorld_AI_PyTorch/
├── model.pt                            # Trained PyTorch model weights
├── core/
│   ├── pipeline.py                       # Main OCR pipeline (entry point)
│   ├── model.py                          # PyTorch CNN model definition
│   ├── dataset_loader.py                 # PyTorch Dataset class
│   ├── train_model.py                    # PyTorch training pipeline
│   ├── phase1_preprocessing.py           # Image preprocessing (OpenCV)
│   ├── phase2_text_region.py             # Text region detection (OpenCV)
│   ├── phase3_character_segmentation.py  # Character segmentation (OpenCV)
│   ├── phase4_neural_recognizer.py       # CNN recognizer (PyTorch)
│   ├── phase5_text_post_processor.py     # Post-processing (rule-based)
│   ├── template_generator.py             # Template generation utility
│   ├── model.pt                          # Trained CNN weights
│   ├── dictionary.txt                    # Word dictionary for validation
│   └── templates/                        # Character templates (fallback)
├── dataset/
│   ├── raw/
│   │   ├── images/                       # Training character images
│   │   └── labels.txt                    # Character labels
│   ├── fonts/                            # Font files for data generation
│   ├── generate.py                       # Dataset generator
│   └── degenerate.py                     # Scanner artifact simulator
├── requirements.txt
└── README.md
```

## Training Configuration

| Parameter | Value |
|---|---|
| Architecture | CNN: 1×28×28 → 32 → 64 → 256 → 62 |
| Optimizer | Adam (lr=0.001) |
| LR Scheduler | StepLR (step=10, gamma=0.5) |
| Batch Size | 128 |
| Epochs | 30 |
| Dropout | 0.3 |
| Data Augmentation | Random rotation (±5°), Gaussian noise, erosion/dilation |
| Training Samples | 50,000 |

## Modularity

The system is designed for easy extension:

1. **New Languages/Characters**: Add to CHARSET in `model.py` and retrain.
2. **Better Architectures**: Replace `TinyCNN` in `model.py` with ResNet, EfficientNet, etc.
3. **GPU Inference**: Change `device` in `phase4_neural_recognizer.py` to `cuda`.
4. **Model Export**: Export to ONNX or TorchScript for deployment without PyTorch runtime.
5. **Larger Dictionary**: Expand `dictionary.txt` for improved post-processing.

## Limitations

- Optimized for **printed/typed text** — handwritten text recognition is limited
- Single-font-style per document works best
- No support for non-Latin scripts (expandable via retraining)
- Complex layouts (multi-column, tables) may reduce accuracy
- PyTorch runtime is larger than pure NumPy (~700 MB vs ~50 MB)

## License

Academic project — PS4 TinyWorld AI challenge.
