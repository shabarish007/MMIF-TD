# CT-MRI Medical Image Fusion using Guided Diffusion

A deep learning-based medical image fusion application that combines CT and MRI scans using a **Denoising Diffusion Probabilistic Model (DDPM)** with guided sampling. This project provides a Streamlit web interface for fusing multi-modality brain images.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-green.svg)

## Overview

Medical image fusion combines complementary information from different imaging modalities (CT and MRI) into a single, more informative image. This project implements:

- **Guided Diffusion Model**: Uses a pre-trained 256x256 unconditional diffusion model with guidance to fuse CT and MRI images
- **Multi-Modality Support**: Supports CT + FLAIR MRI and CT + T1GD MRI fusion
- **Interactive Web Interface**: Streamlit-based UI for easy patient selection and visualization

## Architecture

```
┌─────────────┐     ┌─────────────┐
│   CT Scan   │     │  MRI Scan   │
└──────┬──────┘     └──────┬──────┘
       │                   │
       ▼                   ▼
┌──────────────────────────────────┐
│     Preprocessing (Grayscale)    │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│   Guided Diffusion Sampling     │
│   (DDPM with λ and ρ guidance)  │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│        Fused Output Image        │
└──────────────────────────────────┘
```

## Features

- **Patient-wise Processing**: Select individual patients and brain slices
- **Adjustable Parameters**: 
  - λ (Lambda): Controls blending weight between modalities
  - ρ (Rho): Controls diffusion guidance strength
- **GPU Acceleration**: Optimized for CUDA-enabled GPUs
- **Real-time Preview**: View CT and MRI inputs before fusion

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/Pritam2k4/major-project_1.git
cd major-project_1

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install streamlit opencv-python numpy pillow pyyaml scikit-image scipy matplotlib tqdm
```

### Download Pre-trained Model

Download the pre-trained diffusion model checkpoint:
- **256x256_diffusion_uncond.pt** (~2GB)
- Place it in the `models/` directory

## Dataset Structure

Organize your CT-MRI dataset as follows:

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
            │   │   └── ...
            │   └── 001_T1GD/
            │       └── ...
            ├── 002/
            └── ...
```

## Usage

### Web Interface (Streamlit)

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

### Command Line

```bash
python sample.py --gpu 0 --save_dir ./output
```

## Parameters

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| λ (Lambda) | Blending weight between CT and MRI | 0.5 | 0.0 - 1.0 |
| ρ (Rho) | Diffusion guidance strength | 0.001 | 0.0001 - 0.01 |

## Project Structure

```
├── app.py                 # Streamlit web interface
├── sample.py              # Command-line fusion script
├── configs/
│   ├── model_config_imagenet.yaml
│   └── diffusion_config.yaml
├── guided_diffusion/
│   ├── unet.py            # U-Net architecture
│   ├── gaussian_diffusion.py
│   └── ...
├── util/
│   └── ...
├── models/                # Pre-trained checkpoints
├── input/                 # Dataset directory
└── output/                # Fusion results
```

## Results

The fusion model combines structural information from CT (bone, calcifications) with soft tissue contrast from MRI, producing images that contain complementary diagnostic information.

## Technologies Used

- **PyTorch**: Deep learning framework
- **Streamlit**: Web application interface
- **OpenCV**: Image processing
- **NumPy/SciPy**: Numerical computations

## License

This project is for educational and research purposes.

## Acknowledgments

- Diffusion model architecture based on OpenAI's guided-diffusion
- Dataset: CT-MRI brain imaging data
