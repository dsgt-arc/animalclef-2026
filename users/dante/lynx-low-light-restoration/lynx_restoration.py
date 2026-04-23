import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Define absolute project directory
PROJ_DIR = "/home/hice1/devangelista8/animalclef-2026/users/dante/lynx-low-light-restoration"
DARKIR_PATH = os.path.join(PROJ_DIR, "DarkIR")
sys.path.append(PROJ_DIR)

# Add the DarkIR folder to the path so we can import 'models'
sys.path.append(DARKIR_PATH)

try:
    from models.rfnmp import RFNMP
    print("DarkIR successfully loaded from local directory.")
except ImportError:
    print("Error: Could not find DarkIR. Make sure you ran 'git clone' in the project folder.")

try:
    from animalclef_2026_pipeline import (
        DEFAULT_ROOT_DIR,
        DEVICE,
        AnimalCLEF2026,
        pil_to_tensor_rgb
    )
except ImportError as e:
    print(f"Error: Could not find pipeline in {PROJ_DIR}. Details: {e}")
    sys.exit(1)

# --- Configuration ---
SPECIES = "LynxID2025"
IMAGE_SIZE = 512
OUTPUT_DIR = os.path.join(PROJ_DIR, "restoration_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_darkir():
    # Architecture initialization for RFNMP
    model = RFNMP(opt=None, in_nc=3, out_nc=3, nc=64, nb=10, gc=32).to(DEVICE)
    model.eval()
    return model

@torch.inference_mode()
def enhance(model, pil_img):
    img_t = pil_to_tensor_rgb(pil_img).unsqueeze(0).to(DEVICE)
    restored_t = model(img_t)
    restored_t = torch.clamp(restored_t, 0, 1).cpu().squeeze(0)
    res_np = (restored_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(res_np)

def main():
    # 1. Load Dataset
    full_dataset = AnimalCLEF2026(root=DEFAULT_ROOT_DIR)
    lynx_meta = full_dataset.metadata[full_dataset.metadata['dataset'] == SPECIES].copy()
    
    if len(lynx_meta) == 0:
        print(f"No images found for {SPECIES} in {DEFAULT_ROOT_DIR}")
        return

    # 2. Setup Model
    model = load_darkir()
    
    all_metrics = []
    visuals = []

    print(f"Processing entire {SPECIES} dataset ({len(lynx_meta)} images)...")
    
    for i, (_, row) in enumerate(tqdm(lynx_meta.iterrows(), total=len(lynx_meta))):
        path = os.path.join(DEFAULT_ROOT_DIR, row['path'])
        
        try:
            orig_pil = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        except Exception:
            continue
            
        restored_pil = enhance(model, orig_pil)
        
        # Calculate accuracy metrics against original source
        orig_np = np.array(orig_pil)
        rest_np = np.array(restored_pil)
        
        p_val = psnr(orig_np, rest_np, data_range=255)
        s_val = ssim(orig_np, rest_np, data_range=255, channel_axis=2)
        
        all_metrics.append({
            "image_id": row['image_id'],
            "psnr": p_val,
            "ssim": s_val
        })
        
        # Capture 6 images for visualization
        if len(visuals) < 6:
            visuals.append((orig_pil, restored_pil, row['image_id']))

    # 3. Side-by-Side Plot (6 images)
    fig, axes = plt.subplots(6, 2, figsize=(12, 30))
    for idx, (orig, rest, img_id) in enumerate(visuals):
        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title(f"Original: {img_id}")
        axes[idx, 0].axis('off')
        axes[idx, 1].imshow(rest)
        axes[idx, 1].set_title(f"Restored (DarkIR)")
        axes[idx, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "lynx_restoration_comparison.png"))
    print(f"Visual comparison saved to {OUTPUT_DIR}")

    # 4. Accuracy Table Output
    df = pd.DataFrame(all_metrics)
    summary = pd.DataFrame({
        "Metric": ["Mean PSNR", "Mean SSIM", "Max PSNR", "Min PSNR"],
        "Value": [
            f"{df['psnr'].mean():.2f} dB",
            f"{df['ssim'].mean():.4f}",
            f"{df['psnr'].max():.2f} dB",
            f"{df['psnr'].min():.2f} dB"
        ]
    })
    
    print("\n--- Lynx Restoration Accuracy Metrics ---")
    print(summary.to_string(index=False))
    df.to_csv(os.path.join(OUTPUT_DIR, "lynx_full_metrics.csv"), index=False)

if __name__ == "__main__":
    main()