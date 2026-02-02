# Installation Guide for Windows

## Quick Install (Recommended)

```bash
# 1. Upgrade pip first
python -m pip install --upgrade pip

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Verify installation
python -c "import torch; import medmnist; print('✓ Installation successful!')"
```

## If You Get Errors

### Error: "Microsoft Visual C++ 14.0 or greater is required"

**Solution 1: Skip problematic packages** (Recommended)
The project works fine without fedml, syft, and spacy. They're listed as optional in the abstract but not required for core functionality.

**Solution 2: Install Build Tools** (If you really need them)
1. Download: https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. Install "Desktop development with C++"
3. Restart terminal
4. Try pip install again

## Minimal Installation (Core Features Only)

```bash
pip install torch torchvision medmnist scikit-learn numpy matplotlib opencv-python tqdm pillow pyyaml seaborn
```

This installs everything needed for:
- ✓ FedProx
- ✓ FedBN
- ✓ MAML
- ✓ Grad-CAM
- ✓ Trust-aware grouping
- ✓ Differential privacy

## Verify Your Installation

```bash
python test_all_components.py
```

## What About FedML and PySyft?

**You don't actually need them!** 

Your project implements federated learning from scratch using PyTorch. FedML and PySyft are just mentioned in the abstract as reference frameworks, but your custom implementation is better for demonstrating the concepts.

## Package Breakdown

### Essential (Must Have)
- `torch` - Deep learning framework
- `torchvision` - Image transformations
- `medmnist` - Medical dataset
- `scikit-learn` - K-Means clustering
- `numpy` - Numerical operations
- `matplotlib` - Plotting
- `opencv-python` - Image processing for Grad-CAM

### Nice to Have
- `seaborn` - Better plots
- `pandas` - Data analysis
- `tqdm` - Progress bars
- `pyyaml` - Config files

### Optional (Not Required)
- `tensorflow` - Alternative framework (not used)
- `fedml` - FL framework (you built your own)
- `syft` - Privacy framework (DP implemented manually)
- `opacus` - Differential privacy (implemented manually)

## Troubleshooting

### Issue: Slow download speeds
```bash
pip install -r requirements.txt --default-timeout=100
```

### Issue: Package conflicts
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --no-cache-dir
```

### Issue: CUDA not available
Don't worry! The code works on CPU too. It'll just be slower.

## System Requirements

- **Python**: 3.8 - 3.11 (3.9 recommended)
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 500MB for packages + datasets
- **GPU**: Optional (CUDA-capable for faster training)

## Next Steps

After installation:

```bash
# Test basic functionality
python main.py

# Test all components
python test_all_components.py

# Run enhanced pipeline
python main_enhanced.py

# Test Grad-CAM
python demo_gradcam.py
```

## Still Having Issues?

Create a fresh virtual environment:

```bash
# Remove old environment
rmdir /s venv

# Create new one
python -m venv venv
venv\Scripts\activate

# Install fresh
pip install --upgrade pip
pip install -r requirements.txt
```
