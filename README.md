# Adaptive Participant Grouping Framework for Personalized and Trust-Aware Federated Learning in IoMT

## Overview

This project implements an advanced Federated Learning framework for the Internet of Medical Things (IoMT) that addresses key challenges in healthcare AI:

- **Privacy-Preserving**: No raw medical data leaves local devices
- **Trust-Aware**: Identifies and mitigates faulty/malicious clients
- **Personalized**: Adapts global models to local patient populations
- **Explainable**: Provides visual explanations for medical predictions
- **Fair**: Ensures equitable contribution from all participants

## Key Features

### 1. **FedProx Optimizer**
- Handles heterogeneous data distributions (non-IID)
- Adds proximal term to prevent local model drift
- Improves convergence in diverse IoMT environments

### 2. **FedBN (Federated Batch Normalization)**
- Keeps BatchNorm layers local to handle feature shift
- Only aggregates convolutional and linear layers
- Better performance across different medical imaging modalities

### 3. **MAML (Model-Agnostic Meta-Learning)**
- Enables rapid personalization with few local samples
- Adapts global model to specific patient populations
- Improves accuracy for rare conditions

### 4. **Grad-CAM Explainability**
- Visual explanations for CNN predictions
- Highlights important regions in medical images
- Builds trust with healthcare professionals

### 5. **Trust-Aware Adaptive Grouping**
- Dynamically groups clients based on model similarity
- Tracks trust scores using exponential moving average
- Detects and isolates faulty/malicious devices

### 6. **Differential Privacy**
- Adds calibrated noise to clustering process
- Protects client model information
- Complies with healthcare privacy regulations

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    IoMT Devices & Hospitals                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Hospital │  │ Hospital │  │ Wearable │  │ Wearable │   │
│  │    0     │  │    1     │  │    4     │  │    5     │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
└───────┼─────────────┼─────────────┼─────────────┼──────────┘
        │             │             │             │
        └─────────────┴─────────────┴─────────────┘
                      │
        ┌─────────────▼──────────────┐
        │   Local Training (FedProx)  │
        │   • Private data stays local│
        │   • Proximal term (μ=0.01) │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Trust Score Update         │
        │  • Exponential moving avg   │
        │  • Detect faulty devices    │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Adaptive Grouping (DP)     │
        │  • K-Means clustering       │
        │  • Differential privacy     │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Aggregation (FedBN)        │
        │  • Trust-weighted           │
        │  • Fairness constraints     │
        │  • Keep BN layers local     │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Global Model Update        │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  MAML Personalization       │
        │  • Few-shot adaptation      │
        │  • Client-specific models   │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Grad-CAM Explainability    │
        │  • Visual explanations      │
        │  • Trust building           │
        └─────────────────────────────┘
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional, for faster training)

### Setup

```bash
# Clone the repository
cd Adaptive_FL_IoMT

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; import medmnist; print('Setup complete!')"
```

## Usage

### Basic Federated Learning Pipeline

```bash
# Run the original pipeline
python main.py
```

### Enhanced Pipeline with All Features

```bash
# Run the enhanced pipeline with FedProx, FedBN, MAML, and Grad-CAM
python main_enhanced.py
```

### Individual Component Testing

```bash
# Test local training
python local_train.py

# Test medical CNN architecture
python medical_cnn.py

# Test inference
python inference.py

# Test real-time predictions
python real_time_test.py
```

## Project Structure

```
Adaptive_FL_IoMT/
├── main.py                      # Original FL pipeline
├── main_enhanced.py             # Enhanced pipeline with all features
├── medical_cnn.py               # Hierarchical CNN architecture
├── local_train.py               # Local training with FedProx
├── aggregator.py                # Trust-aware aggregation with FedBN
├── grouping.py                  # Adaptive grouping with DP
├── fedprox_optimizer.py         # FedProx optimizer implementation
├── fedbn_model.py               # FedBN wrapper and utilities
├── maml_personalization.py      # MAML meta-learning
├── gradcam_explainer.py         # Grad-CAM explainability
├── inference.py                 # Model inference utilities
├── real_time_test.py            # Real-time testing
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Configuration

Edit the configuration section in `main_enhanced.py`:

```python
# Configuration
NUM_ROUNDS = 5              # Number of federated rounds
NUM_GROUPS = 3              # Number of client groups
USE_FEDPROX = True          # Enable FedProx optimizer
USE_FEDBN = True            # Enable FedBN aggregation
USE_MAML = True             # Enable MAML personalization
FEDPROX_MU = 0.01          # Proximal term coefficient
DP_NOISE = 0.01            # Differential privacy noise level
```

## Datasets

### Medical Imaging: MedMNIST
- **PathMNIST**: Colon pathology images (9 tissue types)
- **BloodMNIST**: Blood cell images
- Automatically downloaded on first run
- Non-IID partitioning simulates real-world hospital data

### Sensor Data: UCI HAR Simulation
- Simulates wearable device sensor data
- 561 features from accelerometer/gyroscope
- 6 activity classes (Walking, Sitting, Standing, etc.)

## Results

The enhanced pipeline generates:

1. **comprehensive_fl_analysis.png**: 4-panel visualization showing:
   - Trust score evolution
   - Accuracy trends
   - Trust distribution
   - MAML personalization gains

2. **gradcam_explanation.png**: Explainability visualization showing:
   - Original medical image
   - Grad-CAM heatmap
   - Overlayed explanation with prediction

3. **Console Output**: Detailed metrics including:
   - Per-client trust scores
   - Accuracy evolution
   - Group formations
   - Personalization gains

## Key Algorithms

### Trust Score Update
```
trust_score[t] = (1 - α) × trust_score[t-1] + α × accuracy[t]
where α = 0.2 (exponential moving average factor)
```

### FedProx Loss
```
L_FedProx = L_local + (μ/2) × ||w - w_global||²
where μ = 0.01 (proximal term coefficient)
```

### Differential Privacy
```
features_noisy = features + N(0, σ²)
where σ = 0.01 (noise standard deviation)
```

## Performance Metrics

- **Trust Score**: Measures client reliability (0-1)
- **Local Accuracy**: Performance on client's private data
- **Personalization Gain**: Improvement from MAML adaptation
- **Fairness**: Weight distribution across clients

## Privacy & Security

- ✅ Raw data never leaves local devices
- ✅ Only model updates are shared
- ✅ Differential privacy in clustering
- ✅ Trust-based client selection
- ✅ Faulty device detection
- ✅ Secure aggregation ready

## Citation

If you use this code in your research, please cite:

```bibtex
@article{adaptive_fl_iomt_2025,
  title={Adaptive Participant Grouping Framework for Personalized and Trust-Aware Federated Learning in IoMT},
  author={Your Name},
  journal={Conference/Journal Name},
  year={2025}
}
```

## References

1. Li et al., "Federated Optimization in Heterogeneous Networks" (MLSys 2020) - FedProx
2. Li et al., "FedBN: Federated Learning on Non-IID Features via Local Batch Normalization" (ICLR 2021)
3. Finn et al., "Model-Agnostic Meta-Learning for Fast Adaptation" (ICML 2017) - MAML
4. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks" (ICCV 2017)
5. Yang et al., "MedMNIST: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification"

## License

MIT License - See LICENSE file for details

## Contact

For questions or collaboration:
- Email: [your-email]
- GitHub: [your-github]

## Acknowledgments

- MedMNIST dataset creators
- UCI Machine Learning Repository
- PyTorch and TensorFlow communities
- FedML and PySyft frameworks
