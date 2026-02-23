import streamlit as st
from PIL import Image
import numpy as np
import torch
import cv2
import yaml
import os
from functools import partial

from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler

# ------------------------------------------------
# Force GPU usage
# ------------------------------------------------
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    DEVICE = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
else:
    DEVICE = torch.device("cpu")

# ------------------------------------------------
# Page Config
# ------------------------------------------------
st.set_page_config(
    page_title="CT-MRI Fusion | MMIF-DDFM",
    page_icon="🧠",
    layout="wide"
)

# ------------------------------------------------
# Custom CSS
# ------------------------------------------------
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        border: 1px solid #e94560;
    }
    .main-header h1 { margin: 0; font-size: 2.5rem; }
    .main-header p { margin: 0.5rem 0 0 0; opacity: 0.9; }
    
    .image-card {
        background: linear-gradient(135deg, #1e1e2e 0%, #2d2d44 100%);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #444;
    }
    
    .gpu-badge {
        background: linear-gradient(135deg, #00d4ff 0%, #00ff88 100%);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        color: #000;
        font-weight: bold;
    }
    .cpu-badge {
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa502 100%);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        color: #000;
        font-weight: bold;
    }
    
    .result-card {
        background: linear-gradient(135deg, #2ed573 0%, #1e90ff 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-weight: bold;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# Utils
# ------------------------------------------------

def preprocess_image(img_path, device):
    """Load and preprocess image from file path for diffusion model."""
    img_BGR = cv2.imread(img_path).astype('float32')
    img = np.round(cv2.cvtColor(img_BGR, cv2.COLOR_BGR2GRAY))
    img = img / 255.0
    img = img * 2 - 1
    img = img[np.newaxis, np.newaxis, ...]
    h, w = img.shape[2:]
    h = h - h % 32
    w = w - w % 32
    img = img[:, :, :h, :w]
    return torch.tensor(img, device=device, dtype=torch.float32)

def postprocess_output(sample):
    """Convert model output to displayable image."""
    sample = sample.detach().cpu().squeeze().numpy()
    sample = np.transpose(sample, (1, 2, 0))
    sample = cv2.cvtColor(sample, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    sample = (sample - sample.min()) / (sample.max() - sample.min() + 1e-8)
    return (sample * 255).astype(np.uint8)

def get_patient_list(base_dir):
    patient_dir = os.path.join(base_dir, "png_data", "png_data", "output2")
    if not os.path.exists(patient_dir):
        return []
    return sorted([d for d in os.listdir(patient_dir) if os.path.isdir(os.path.join(patient_dir, d))])

def get_patient_modalities(base_dir, patient_id):
    patient_dir = os.path.join(base_dir, "png_data", "png_data", "output2", patient_id)
    modalities = {}
    for folder in os.listdir(patient_dir):
        folder_path = os.path.join(patient_dir, folder)
        if os.path.isdir(folder_path):
            if "CT" in folder.upper():
                modalities["CT"] = folder_path
            elif "FLAIR" in folder.upper():
                modalities["FLAIR"] = folder_path
            elif "T1GD" in folder.upper():
                modalities["T1GD"] = folder_path
    return modalities

def get_slices(modality_path):
    if not os.path.exists(modality_path):
        return []
    return sorted([f for f in os.listdir(modality_path) if f.endswith('.png')])

# ------------------------------------------------
# Load model ONCE with GPU
# ------------------------------------------------

@st.cache_resource
def load_diffusion_model():
    with open("configs/model_config_imagenet.yaml") as f:
        model_config = yaml.load(f, Loader=yaml.FullLoader)
    with open("configs/diffusion_config.yaml") as f:
        diffusion_config = yaml.load(f, Loader=yaml.FullLoader)
    
    device = DEVICE
    model = create_model(**model_config)
    model = model.to(device).eval()
    
    if device.type == 'cuda':
        model = model.half()
    
    sampler = create_sampler(**diffusion_config)
    sample_fn = partial(sampler.p_sample_loop, model=model)
    return model, sampler, sample_fn, device

# ------------------------------------------------
# Main UI
# ------------------------------------------------

# Header
st.markdown("""
<div class="main-header">
    <h1>🧠 CT-MRI Image Fusion</h1>
    <p>Multi-Modality Medical Image Fusion using Guided Diffusion</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        st.markdown(f'<div class="gpu-badge">🚀 GPU: {gpu_name[:20]}...</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="cpu-badge">⚠️ CPU Mode</div>', unsafe_allow_html=True)
    
    st.divider()
    
    st.header("🎛️ Fusion Parameters")
    lamb = st.slider("Lambda (λ)", 0.0, 0.1, 0.5, 1.0, help="Controls blending weight between modalities")
    rho = st.slider("Rho (ρ)", 0.0001, 0.01, 0.001, 0.0001, format="%.4f", help="Controls diffusion guidance strength")

# Main content
input_dir = "input"
st.subheader("🧠 CT-MRI Medical Image Fusion")

patients = get_patient_list(input_dir)

if not patients:
    st.error("❌ No patient data found! Please ensure the dataset is in `input/png_data/png_data/output2/`")
else:
    st.success(f"✅ Found {len(patients)} patients in dataset")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_patient = st.selectbox("Select Patient", patients, format_func=lambda x: f"👤 Patient {x}")
    
    if selected_patient:
        modalities = get_patient_modalities(input_dir, selected_patient)
        
        with col2:
            st.info(f"📁 Available modalities: {', '.join(modalities.keys())}")
        
        if "CT" in modalities and ("FLAIR" in modalities or "T1GD" in modalities):
            mri_options = [m for m in modalities.keys() if m != "CT"]
            selected_mri = st.selectbox("Select MRI Modality to Fuse with CT", mri_options)
            
            ct_slices = get_slices(modalities["CT"])
            mri_slices = get_slices(modalities[selected_mri])
            common_slices = sorted(set(ct_slices) & set(mri_slices))
            
            if common_slices:
                selected_slice = st.select_slider(
                    "Select Slice", 
                    options=common_slices, 
                    value=common_slices[len(common_slices)//2],
                    help="Choose which brain slice to fuse"
                )
                
                ct_path = os.path.join(modalities["CT"], selected_slice)
                mri_path = os.path.join(modalities[selected_mri], selected_slice)
                
                # Display source images
                st.markdown("### 📷 Source Images")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 🔵 CT Scan")
                    ct_img = Image.open(ct_path)
                    st.image(ct_img, use_container_width=True)
                with col2:
                    st.markdown(f"#### 🟢 {selected_mri} MRI")
                    mri_img = Image.open(mri_path)
                    st.image(mri_img, use_container_width=True)
                
                st.divider()
                
                # Fusion button
                if st.button("🚀 Run Fusion", type="primary", use_container_width=True):
                    progress = st.progress(0, "Loading diffusion model...")
                    model, sampler, sample_fn, device = load_diffusion_model()
                    
                    progress.progress(30, "Preprocessing images...")
                    ct_tensor = preprocess_image(ct_path, device)
                    mri_tensor = preprocess_image(mri_path, device)
                    
                    if device.type == 'cuda':
                        ct_tensor = ct_tensor.half()
                        mri_tensor = mri_tensor.half()
                    
                    progress.progress(50, "Running guided diffusion fusion...")
                    torch.manual_seed(3407)
                    x_start = torch.randn((1, 3, ct_tensor.shape[2], ct_tensor.shape[3]), device=device, dtype=ct_tensor.dtype)
                    
                    with torch.no_grad():
                        if device.type == 'cuda':
                            with torch.cuda.amp.autocast():
                                fused = sample_fn(x_start=x_start.float(), record=False, I=ct_tensor.float(), V=mri_tensor.float(), save_root=None, img_index="fusion", lamb=lamb, rho=rho)
                        else:
                            fused = sample_fn(x_start=x_start, record=False, I=ct_tensor, V=mri_tensor, save_root=None, img_index="fusion", lamb=lamb, rho=rho)
                    
                    progress.progress(80, "Postprocessing ouetput...")
                    fused_img = postprocess_output(fused)
                    
                    # Save fused image
                    output_dir = "output/mri_ct_fusion"
                    os.makedirs(output_dir, exist_ok=True)
                    fused_path = os.path.join(output_dir, f"{selected_patient}_{selected_mri}_{selected_slice}")
                    cv2.imwrite(fused_path, fused_img)
                    
                    progress.progress(100, "Complete!")
                    
                    # Display results
                    st.markdown('<div class="result-card">✨ Fusion Complete!</div>', unsafe_allow_html=True)
                    
                    st.markdown("### 🎯 Fusion Result")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown("#### CT Input")
                        st.image(ct_img, use_container_width=True)
                    with col2:
                        st.markdown(f"#### {selected_mri} Input")
                        st.image(mri_img, use_container_width=True)
                    with col3:
                        st.markdown("#### 🌟 Fused Output")
                        st.image(fused_img, use_container_width=True)
                    
                    st.balloons()
                    st.success(f"✅ Fused image saved to: `{fused_path}`")
            else:
                st.warning("⚠️ No common slices found between CT and selected MRI modality")
        else:
            st.warning("⚠️ Patient needs both CT and at least one MRI modality (FLAIR or T1GD)")

# Footer
st.divider()
device_info = f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"
st.markdown(f"""
<div style="text-align: center; color: #888; padding: 1rem;">
    <p>MMIF-DDFM: Multi-Modality Image Fusion with Denoising Diffusion Probabilistic Models</p>
    <p style="font-size: 0.8rem;">Running on: {device_info} | λ={lamb:.1f} | ρ={rho:.4f}</p>
</div>
""", unsafe_allow_html=True)
