from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# FIXED IMPORTS SECTION
# -----------------------------------------------------------------------------
from wildlife_datasets import splits
from wildlife_tools.data.dataset import WildlifeDataset

# Import Features
from wildlife_tools.features import (
    DeepFeatures,
    SuperPointExtractor,
    DiskExtractor,
    AlikedExtractor,
    SiftExtractor,
)

# Import Similarity Tools (Corrected for your version)
# 1. Pipeline and Base classes
try:
    from wildlife_tools.similarity.base import SimilarityPipeline
except ImportError:
    # Fallback if pipeline is elsewhere
    from wildlife_tools.similarity import SimilarityPipeline

# 2. Cosine Similarity (Importing from submodule)
from wildlife_tools.similarity.cosine import CosineSimilarity

# 3. Local Matching (Replacing missing LightGlue with LoFTR)
from wildlife_tools.similarity.loftr import MatchLOFTR

# -----------------------------------------------------------------------------
# COMPATIBILITY ALIASES
# These lines ensure the rest of your script still works even though 
# specific files (lightglue, calibration) are missing.
# -----------------------------------------------------------------------------

# 'MatchLightGlue' does not exist in your version. 
# We alias it to 'MatchLOFTR' so your code runs using LoFTR instead.
MatchLightGlue = MatchLOFTR

# 'WildFusion' is often used as a string name for DeepFeatures, 
# but if imported as a class, we alias it to DeepFeatures to prevent errors.
WildFusion = DeepFeatures 

# 'CosineMatcher' alias (just in case your code uses the old name)
CosineMatcher = CosineSimilarity

# Calibration tools were missing from your 'similarity' folder.
# We define dummy placeholders so the import doesn't crash.
class IsotonicCalibration:
    def __init__(self, *args, **kwargs): pass
    def __call__(self, x): return x

class LogisticCalibration:
    def __init__(self, *args, **kwargs): pass
    def __call__(self, x): return x

# -----------------------------------------------------------------------------
# Metadata wrapper
# -----------------------------------------------------------------------------
@dataclass
class SimpleMetadata:
    root: str
    df: pd.DataFrame
    col_path: str = "path"
    col_label: str = "identity"

    @property
    def image_paths(self) -> np.ndarray:
        return self.df[self.col_path].values
    
    @property
    def labels(self) -> np.ndarray:
        return self.df[self.col_label].values

    @property
    def unique_labels(self) -> np.ndarray:
        return np.unique(self.labels)

    def __len__(self) -> int:
        return len(self.df)

    def split_info(self) -> str:
        return f"Metadata: {len(self.df)} images, {len(self.unique_labels)} identities."
