# ASL Classification with DenseNet121

Professional PyTorch implementation for American Sign Language classification with 52 classes.

## Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Install PyTorch CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Training
```bash
python train.py --data_dir D:/dataset --checkpoint_dir D:/checkpoints
```

### 3. Run Evaluation
```bash
python evaluate.py --data_dir D:/dataset --checkpoint D:/checkpoints/best.pt --normalize
```

## Project Structure
```
asl_classification/
├── config/          # Configuration
├── models/          # Model definitions
├── data/            # Data loading
├── utils/           # Utilities
├── train.py         # Training script (Lab 171)
├── evaluate.py      # Evaluation script (Lab 173)
└── extract_frames.py # Frame extraction (Lab 172)
```

## Features
- ✅ CPU optimized (AMD Radeon compatible)
- ✅ Early stopping with patience
- ✅ Professional logging
- ✅ Metrics export (JSON/CSV)
- ✅ Confusion matrix visualization
- ✅ Reproducible (fixed seeds)

## Configuration
Edit `config/config.py` for:
- Batch size (default: 32)
- Learning rate (default: 1e-4)
- Number of epochs (default: 100)
- Early stopping patience (default: 10)
