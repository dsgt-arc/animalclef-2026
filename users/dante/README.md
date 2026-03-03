# Danté's workspace

## Project Timeline
https://docs.google.com/document/d/1VrqoBGdIsPd8fdjdbW2SQRSDdDxw5WpCZZKjevWNnWQ/edit?tab=t.0

## WildlifeDatasets / wildlife-tools
### Baselines
* fusion: calibrates combo of local + global
* local: fine details [i.e. LoFTR, LightGlue, SuperPoint, Point Matching]
* global: whole picture [i.e. DINOv2, MegaDescriptor, BioCLIP (CLIP), Cosine Similarity]

### MegaDescriptor (T-S-B-L)
* outperforms CLIP, DINOV2
* individual re-identification -> acts as "feature extractor" converting image into embedding that can find matches in database
* specifically optimized for biological and environmental photography while CLIP/DINOv2 is trained on general internet images
* swin transformer (large) architecture
* compatible with timm (pytorch image models)
* can be paired with MegaDetector for boxing images of animals

### Rand index
* Rand index: measure of similarity between 2 dataclusters

### links
https://github.com/WildlifeDatasets/ <br />
https://github.com/WildlifeDatasets/wildlife-tools <br />
https://huggingface.co/BVRA/MegaDescriptor-L-384 <br />
https://openaccess.thecvf.com/content/CVPR2025W/FGVC/papers/Adam_WildlifeReID-10k_Wildlife_re-identification_dataset_with_10k_individual_animals_CVPRW_2025_paper.pdf <br />
https://openaccess.thecvf.com/content/WACV2024/papers/Cermak_WildlifeDatasets_An_Open-Source_Toolkit_for_Animal_Re-Identification_WACV_2024_paper.pdf <br />
https://arxiv.org/pdf/2408.12934 <br />
https://github.com/agentmorris/MegaDetector <br />

#### Rand idx
https://en.wikipedia.org/wiki/Rand_index <br />

## Animal Id with Independent Fore + Background Modeling
* method separately analyzes animal (foreground) and environment (backround)
* Segment Anything Model (SAM): automatically splits images into fore + background, then model each independently
* Per-Instance Temperature Scaling (PITS): calibration method that adjusts model's confidence for every individual image (prevents overconfidence)
* PITS better with "ambiguous" sightings when id of animal not clear in image
* SAM3 tracks every instance across images + videos
* SAM3 can combine image + text and provide reference image for disambiguation
* SAM3 inherits memory-based tracking of SAM2 + adds matching function to resolve ids over time to not lose object during occlusions
* occlusions: obstruction of animal in foreground due to environment

### links
https://arxiv.org/pdf/2408.12930 <br />
https://arxiv.org/pdf/2511.16719 <br />
https://github.com/facebookresearch/sam3 <br />
Try SAM3: https://aidemos.meta.com/segment-anything/ <br />

## Texas Horned Lizards (Phrynosoma cornutum)

### Id Using Genotypes + Spot Patterns
* photo-id thru HotSpotter to analyze unique ventral (belly) spot patterns of lizards
* HotSpotter sucessfully id majority of time with minimal manual review of matches by humans
* photo-id more cost effective and less invasive compared to tagging or other methods for identification


### links
https://onlinelibrary.wiley.com/doi/full/10.1002/ece3.71167

## MambaGlue
* more robust version of lightglue
* hybrid approach combining scanning capabililities of mamba with global context of transformers
* mambaattention mixer connects mamba-based block and self-attention block in parallel -> better descriptor refinement
* deep confidence score regressor: mlp-based module for predicting how "matchable" specific feature is -> determines if reliable enough to stop process early "pruning" (discarding) features
* linear time complexity
* mamba: linear-time sequenced state space model for info dense data

### Hierarchical-Localization
* 6 dof visual localization
* uses global descriptors (i.e. NetVLAD) to find database images that look similar to query image
* matches with local descriptors (i.e. SuperPoint, LightGlue) to establish correspondences between query and database images
* Structure-from-Motion (SfM): builds 3D maps from unordered image sets using COLMAP integration
* COLMAP: pipeline for 3D reconstruction from unordered/ordered images
* Supports extractors: SuperPoint, DISK, SIFT, R2D2, D2-Net and matchers: SuperGlue, LightGlue, LoFTR

### links
https://arxiv.org/abs/2502.00462 <br />
https://github.com/state-spaces/mamba <br />
https://github.com/cvg/Hierarchical-Localization/?tab=readme-ov-file <br />
Try hloc: https://colab.research.google.com/drive/1Eqoz-uLTCGeEWtH95FZyVs2vI-qkTOWr <br />

## 3D Fauna
* pan-category learning: 3D-Fauna learns unified model of over 100+ species simultaneously
* semantic bank of skinned models (SBSM): uses "memory bank" of learned shape bases using DINO features and interpolation
* mask discriminator: used to create realistic animal sillouettes no matter what angle animal viewed from
* input single 2D image of quadruped

### DensePose
* dense human pose estimation
* maps every pixel on human body in 2D RGB image to 3D surface representation of human body
* DensePose-RCNN (DP-RCNN): can process multiple scenes in real-time

### Pelage Pattern Unwrapping for Animal Re-Id
* addresses images of animals whose fur (pelage) is distorted by movement, etc
* proposed solution is UV Unwrapping: flattens animal's 3D surface into 2D canonical UV space
* pipeline steps:
1. Surface Normal estimation using Metric3Dv2
2. Geometry-Aware UV Mapping: self-supervised that uses normals to calculate UV coords while perserving isometry (distances maintained)
3. Texture Interpolation: pixels "painted" onto 2D UV map using Delaunay triangulation + barycentric interpolation
* tested on Saimaa ringed seals + African leopards

### Human Re-texturing
* surface normal integration: method uses predicted 3D surface normals from single image to guide UV map
* captures micro-deformations (wrinkles) that rigid/body-only models may miss
* issues with deep folds (discontinuities)
* final output relies on shading extraction tools that struggled with highly patterned original fabrics

### African Carnivore
* ml + cv to id individual African carnivores individually from images

### links
https://arxiv.org/abs/2401.02400 <br />
https://arxiv.org/abs/1802.00434 <br />
https://arxiv.org/abs/2506.15369 <br />
https://arxiv.org/pdf/2303.06504 <br />
https://africancarnivore.wildbook.org/ <br />

## Optimal Transport for ML
* transferring knowledge between large datasets
* tutorial for this

### links
https://remi.flamary.com/cours/tuto_otml.html <br />

### Packages
https://luigi.readthedocs.io/en/stable/running_luigi.html <br />
https://docs.python.org/3/library/multiprocessing.html <br />
https://docs.python.org/3/library/pickle.html <br />


## Next Steps
* modify and get code with cli working on pace
* fill out datacharts in github repo for baselines (local, global, fusion)
* try integrating additional tools into codebase (mambaglue)
* find dataset for texas horned lizards and try training a model on it
* review competition guidelines and project document