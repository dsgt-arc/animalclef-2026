import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

# --- 1. PATH CONFIGURATION ---
PROJ_DIR = "/home/hice1/devangelista8/animalclef-2026/users/dante/salamander-point-matcher"
MAMBA_DIR = os.path.join(PROJ_DIR, "MambaGlue")

sys.path.append(PROJ_DIR)
sys.path.append(MAMBA_DIR)

# Import local pipeline components
try:
    from animalclef_2026_pipeline import (
        DEFAULT_ROOT_DIR,
        DEVICE,
        AnimalCLEF2026,
        pil_to_tensor_rgb
    )
    # MambaGlue import (Assuming standard 'models' structure in the repo)
    from models.mambaglue import MambaGlue 
    from models.utils import load_image
except ImportError as e:
    print(f"Import Error: {e}. Check if MambaGlue folder is in {PROJ_DIR}")
    sys.exit(1)

# --- 2. SETTINGS ---
SPECIES = "SalamanderID2025"
OUTPUT_DIR = os.path.join(PROJ_DIR, "salamander_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_matcher():
    # Initialize MambaGlue with default settings
    matcher = MambaGlue(device=DEVICE)
    return matcher

def draw_skeleton_points(image, points, color="red", radius=4):
    """Draws red dots on the image to map the salamander structure."""
    draw = ImageDraw.Draw(image)
    for p in points:
        x, y = p
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    return image

def main():
    # 1. Load Dataset
    dataset = AnimalCLEF2026(root=DEFAULT_ROOT_DIR)
    meta = dataset.metadata
    sal_meta = meta[meta['dataset'] == SPECIES].copy()
    
    # Split into Train (Template) and Test (Query)
    train_imgs = sal_meta[sal_meta['split'] == 'train'].head(10) # Using subset for demo
    test_imgs = sal_meta[sal_meta['split'] == 'test'].head(10)
    
    matcher = load_matcher()
    results_data = []
    visuals = []

    print(f"Running MambaGlue structure mapping on {SPECIES}...")

    for i in range(min(len(train_imgs), len(test_imgs), 6)):
        train_row = train_imgs.iloc[i]
        test_row = test_imgs.iloc[i]
        
        train_path = os.path.join(DEFAULT_ROOT_DIR, train_row['path'])
        test_path = os.path.join(DEFAULT_ROOT_DIR, test_row['path'])
        
        # Load images
        img0_pil = Image.open(train_path).convert("RGB").resize((512, 512))
        img1_pil = Image.open(test_path).convert("RGB").resize((512, 512))
        
        # Convert to tensors for MambaGlue
        t0 = pil_to_tensor_rgb(img0_pil).unsqueeze(0).to(DEVICE)
        t1 = pil_to_tensor_rgb(img1_pil).unsqueeze(0).to(DEVICE)
        
        # Match features
        with torch.no_grad():
            result = matcher({'image0': t0, 'image1': t1})
            matches = result['matches0'][0].cpu().numpy() # Match indices
            m_scores = result['matching_scores0'][0].cpu().numpy()
            
        # Extract matched coordinates for the "skeleton"
        # In a real scenario, you'd filter for high-confidence matches
        valid = matches > -1
        pts0 = result['keypoints0'][0].cpu().numpy()[valid]
        pts1 = result['keypoints1'][0].cpu().numpy()[matches[valid]]
        
        # Accuracy Metric: Match Confidence (Inlier Ratio / Mean Score)
        acc_metric = m_scores[valid].mean() if len(pts0) > 0 else 0
        
        # Create the "Skeleton" image (Train image with red dots)
        skeleton_img = draw_skeleton_points(img0_pil.copy(), pts0)
        
        results_data.append({
            "Train_ID": train_row['image_id'],
            "Test_ID": test_row['image_id'],
            "Points_Mapped": len(pts0),
            "Mapping_Confidence": f"{acc_metric:.4f}"
        })
        
        visuals.append((img0_pil, skeleton_img, img1_pil, train_row['image_id']))

    # 3. Create 6 Side-by-Side Plots
    fig, axes = plt.subplots(6, 3, figsize=(15, 25))
    for idx, (orig, skel, test, name) in enumerate(visuals):
        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title(f"Original Train: {name}")
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(skel)
        axes[idx, 1].set_title("MambaGlue Structure Map")
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(test)
        axes[idx, 2].set_title("Target Test Image")
        axes[idx, 2].axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "salamander_mapping_comparison.png"))
    
    # 4. Show Accuracy Table
    df = pd.DataFrame(results_data)
    print("\n--- MambaGlue Salamander Identification Mapping Accuracy ---")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUTPUT_DIR, "mapping_accuracy.csv"), index=False)

if __name__ == "__main__":
    main()