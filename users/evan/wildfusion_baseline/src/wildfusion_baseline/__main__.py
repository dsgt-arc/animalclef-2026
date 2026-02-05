"""
Quick run examples (from repo root):
- k-NN baseline (paper defaults: k=1, mu=0.5, isotonic):
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor megadescriptor-l-384 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- WildFusion (global+locals, shortlist B=300, paper-ish defaults):
  wildfusion-baseline fusion \
    --data-root ~/scratch/animalclef \
    --priority megadescriptor-l-384 \
    --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- GZGC benchmark (dataset alias "gzgc", bbox cropping):
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --dataset gzgc \
    --use-bbox \
    --extractor megadescriptor-l-384 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- WhaleSharkID benchmark (dataset alias "whaleshark", bbox cropping):
  wildfusion-baseline fusion \
    --data-root ~/scratch/animalclef \
    --dataset whaleshark \
    --use-bbox \
    --priority megadescriptor-l-384 \
    --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Smaller MegaDescriptor variants (GPU constrained):
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor megadescriptor-t-224 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- DINOv3 models (requires timm >= 1.0.20):
  # Small (fastest)
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor dinov3-vits16 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0 --num-workers 3

  # Base (balanced speed/quality)
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor dinov3-vitb16 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

  # Token pooling override (patch tokens, avg reduction)
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor dinov3-vitb16 --token-source patch --token-reduce avg \
    --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

  # Huge+ (high quality, GPU intensive)
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor dinov3-h+ --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

  # 7B (very slow, batch_size=1, requires lots of VRAM)
  wildfusion-baseline knn \
    --data-root ~/scratch/animalclef \
    --extractor dinov3-7b --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- WildFusion with DINOv3 as priority model:
  wildfusion-baseline fusion \
    --data-root ~/scratch/animalclef \
    --priority dinov3-vitb16 \
    --calibrated dinov3-vitb16,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Tune µ for locals, then reuse in fusion:
  wildfusion-baseline tune-mu \
    --data-root ~/scratch/animalclef \
    --use-bbox \
    --pipelines superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --mu-grid 0.2,0.4,0.5,0.6,0.8 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
  wildfusion-baseline fusion \
    --data-root ~/scratch/animalclef \
    --priority megadescriptor-l-384 \
    --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --use-bbox \
    --tuned-mu ~/scratch/animalclef/processed/whalesharkid/tuning/mu_grid_train0.8_val0.5_seed0_bbox.json \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Precompute SAM3 masks (bbox + text prompts):
  wildfusion-baseline sam3-masks \
    --data-root ~/scratch/animalclef \
    --dataset whaleshark \
    --use-bbox \
    --mask-prompt auto \
    --batch-size 1 --device cuda

- WildFusion with SAM3 masks (black background in bbox crop):
  wildfusion-baseline fusion \
    --data-root ~/scratch/animalclef \
    --dataset whaleshark \
    --use-bbox \
    --mask-source sam3 --mask-mode mask \
    --priority megadescriptor-l-384 \
    --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Summarize results:
  wildfusion-baseline summarize \
    --data-root ~/scratch/animalclef --pipeline all --sort-by accuracy
"""

from .cli import app


def main() -> None:
    app()


if __name__ == "__main__":
    main()
