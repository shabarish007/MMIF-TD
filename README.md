# MMIF-DDFM: Multi-Modality Image Fusion using Denoising Diffusion

A deep learning-based medical image fusion application that combines CT and MRI scans using **DDFM (Denoising Diffusion for Multi-modality Fusion)**. This project provides a Streamlit web interface for fusing multi-modality brain images with state-of-the-art diffusion-based fusion.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-green.svg)

## Overview

Medical image fusion combines complementary information from different imaging modalities (CT and MRI) into a single, more informative image. This project implements the **DDFM** approach:

- **DDFM (Denoising Diffusion for Multi-modality Fusion)**: A novel fusion method that leverages the generative power of denoising diffusion probabilistic models
- **Guided Sampling**: Uses source images (CT and MRI) as guidance during the reverse diffusion process
- **Multi-Modality Support**: Supports CT + FLAIR MRI and CT + T1GD MRI fusion
- **Interactive Web Interface**: Streamlit-based UI for patient selection and visualization

## How DDFM Works

DDFM uses a pre-trained diffusion model and guides the denoising process using information from both source modalities:

```
┌─────────────┐     ┌─────────────┐
│   CT Scan   │     │  MRI Scan   │
│     (I)     │     │     (V)     │
└──────┬──────┘     └──────┬──────┘
       │                   │
       └────────┬──────────┘
                │
                ▼
┌──────────────────────────────────┐
│        DDFM Fusion Process       │
│  ┌────────────────────────────┐  │
│  │  1. Start with noise x_T   │  │
│  │  2. Iterative denoising    │  │
│  │  3. Guided by I and V      │  │
│  │  4. λ controls blending    │  │
│  │  5. ρ controls guidance    │  │
│  └────────────────────────────┘  │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│     Fused Output Image (F)       │
│   Contains info from CT + MRI   │
└──────────────────────────────────┘
```

## Key Features

- **DDFM Fusion Algorithm**: State-of-the-art diffusion-based image fusion
- **Patient-wise Processing**: Select individual patients and brain slices
- **Tunable Parameters**: 
  - **λ (Lambda)**: Controls blending weight between CT and MRI (0.0-1.0)
  - **ρ (Rho)**: Controls diffusion guidance strength (0.0001-0.01)
- **GPU Acceleration**: Optimized for CUDA-enabled GPUs with mixed precision
- **Real-time Preview**: View source images before fusion

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended, RTX 3050 or better)

### Setup

```bash
# Clone the repository
git clone https://github.com/Pritam2k4/major-project_1.git
cd major-project_1

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install streamlit opencv-python numpy pillow pyyaml scikit-image scipy matplotlib tqdm lpips blobfile
```

### Download Pre-trained Model

Download the pre-trained diffusion model:
- **256x256_diffusion_uncond.pt** (~2GB)
- Place in the `models/` directory

## Dataset Structure

Organize CT-MRI dataset as follows:

```
input/
└── png_data/
    └── png_data/
        └── output2/
            ├── 001/
            │   ├── 001_CT/
            │   │   ├── slice_0001.png
            │   │   └── ...
            │   ├── 001_FLAIR/
            │   └── 001_T1GD/
            └── ...
```

## Usage

### Web Interface (Recommended)

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

**Steps:**
1. Select a patient from the dropdown
2. Choose MRI modality (FLAIR or T1GD)
3. Pick a brain slice using the slider
4. Adjust λ and ρ parameters (optional)
5. Click "Run Fusion"

### Command Line

```bash
python sample.py --gpu 0 --save_dir ./output
```

## DDFM Parameters

| Parameter | Symbol | Description | Default | Range |
|-----------|--------|-------------|---------|-------|
| Lambda | λ | Blending weight between modalities | 0.5 | 0.0 - 1.0 |
| Rho | ρ | Guidance strength in diffusion | 0.001 | 0.0001 - 0.01 |

- **Higher λ**: More influence from infrared/CT modality
- **Higher ρ**: Stronger guidance, more detail preservation

## Project Structure

```
├── app.py                 # Streamlit web interface
├── sample.py              # Command-line fusion script
├── configs/
│   ├── model_config_imagenet.yaml    # U-Net architecture config
│   └── diffusion_config.yaml         # DDFM sampling config
├── guided_diffusion/
│   ├── unet.py            # U-Net backbone
│   ├── gaussian_diffusion.py         # DDFM core algorithm
│   └── ...
├── util/                  # Utility functions
├── models/                # Pre-trained checkpoints
├── input/                 # Dataset directory
└── output/                # Fusion results
```

## Technical Details

### DDFM Algorithm

The fusion is performed during the reverse diffusion process:

1. **Forward Process**: Both source images I (CT) and V (MRI) are available
2. **Reverse Process**: Starting from noise x_T, iteratively denoise
3. **Guidance**: At each step, the gradient is guided by both sources
4. **Output**: Final denoised image contains fused information

### Loss Function

The guidance combines reconstruction losses from both modalities:
```
L_total = λ * L(x, I) + (1-λ) * L(x, V)
```

## Technologies Used

- **PyTorch**: Deep learning framework
- **DDFM**: Denoising Diffusion for Multi-modality Fusion
- **Streamlit**: Interactive web interface
- **OpenCV**: Image processing
- **CUDA**: GPU acceleration

## Results

The DDFM fusion model combines:
- **CT**: Bone structure, calcifications, spatial accuracy
- **MRI**: Soft tissue contrast, tumor visualization, detailed anatomy

→ **Fused Output**: Single image with complementary diagnostic information

## License

This project is for educational and research purposes.

## References

- Denoising Diffusion Probabilistic Models (DDPM)
- Multi-Modality Image Fusion techniques
- Medical image processing methodologies
