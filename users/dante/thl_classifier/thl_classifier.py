import os
import sys
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPProcessor, CLIPModel

# --- 1. PATH CONFIGURATION ---
PROJ_DIR = "/home/hice1/devangelista8/animalclef-2026/users/dante/thl_classifier"
sys.path.append(PROJ_DIR)

try:
    from animalclef_2026_pipeline import (
        DEFAULT_ROOT_DIR,
        DEVICE,
        AnimalCLEF2026
    )
    print("Pipeline utilities loaded successfully.")
except ImportError as e:
    print(f"Error: Could not find animalclef_2026_pipeline.py in {PROJ_DIR}. Details: {e}")
    sys.exit(1)

# --- 2. CONFIGURATION ---
SPECIES = "TexasHornedLizardID2025"
MODEL_ID = "openai/clip-vit-base-patch32"
OUTPUT_DIR = os.path.join(PROJ_DIR, "lizard_classification_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Morphological prompts for zero-shot classification
LABELS = ["male", "female"]
DESCRIPTIONS = [
    "a photo of a male Texas horned lizard with hemipenal bulges at the tail base and pronounced femoral pores",
    "a photo of a female Texas horned lizard, larger and broader with a flat tail base"
]

def load_classifier_model():
    print(f"Loading {MODEL_ID} for zero-shot classification...")
    model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor

def main():
    # 1. Load Data
    dataset = AnimalCLEF2026(root=DEFAULT_ROOT_DIR)
    meta = dataset.metadata
    lizard_meta = meta[meta['dataset'] == SPECIES].copy()
    
    if len(lizard_meta) == 0:
        print(f"No images found for {SPECIES}. Check dataset path.")
        return

    # 2. Load Model
    model, processor = load_classifier_model()
    
    results = []
    visuals = {"male": [], "female": []}

    print(f"Classifying {len(lizard_meta)} lizard images...")
    
    for _, row in tqdm(lizard_meta.iterrows(), total=len(lizard_meta)):
        path = os.path.join(DEFAULT_ROOT_DIR, row['path'])
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            continue

        # Zero-shot inference
        inputs = processor(text=DESCRIPTIONS, images=image, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
            # Softmax to get probabilities (certainty)
            probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]
        
        pred_idx = np.argmax(probs)
        category = LABELS[pred_idx]
        confidence = probs[pred_idx]

        results.append({
            "image_id": row['image_id'],
            "predicted_class": category,
            "certainty": f"{confidence:.4f}",
            "path": path
        })

        # Collect 3 of each for the 6-image visualization
        if len(visuals[category]) < 3:
            visuals[category].append((image, row['image_id'], confidence))

    # 3. Visualization: 6 images in columns (3 Male, 3 Female)
    fig, axes = plt.subplots(3, 2, figsize=(12, 15))
    plt.suptitle("Texas Horned Lizard Classification (CLIP Zero-Shot)", fontsize=16)
    
    for row_idx in range(3):
        # Male Column
        if row_idx < len(visuals["male"]):
            img, img_id, conf = visuals["male"][row_idx]
            axes[row_idx, 0].imshow(img)
            axes[row_idx, 0].set_title(f"Class: Male | {img_id}\nCertainty: {conf:.2%}")
        axes[row_idx, 0].axis('off')

        # Female Column
        if row_idx < len(visuals["female"]):
            img, img_id, conf = visuals["female"][row_idx]
            axes[row_idx, 1].imshow(img)
            axes[row_idx, 1].set_title(f"Class: Female | {img_id}\nCertainty: {conf:.2%}")
        axes[row_idx, 1].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "lizard_classification_grid.png"))

    # 4. Results Table
    res_df = pd.DataFrame(results)
    print("\n--- Texas Horned Lizard Classification Metrics ---")
    print(res_df[['image_id', 'predicted_class', 'certainty']].head(20).to_string(index=False))
    
    res_df.to_csv(os.path.join(OUTPUT_DIR, "classification_results.csv"), index=False)

if __name__ == "__main__":
    main()