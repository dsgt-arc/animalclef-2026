"""Calibration models for similarity score -> probability mapping."""

from .isotonic import IsotonicCalibrator, fit_isotonic_from_pairs, fit_isotonic_pchip_from_pairs
from .pipeline import (
    SUPPORTED_CALIBRATION_METHODS,
    ScoreCalibrator,
    apply_calibrator,
    fit_calibrator_from_pairs,
    normalize_calibration_method,
    sample_calibration_pairs,
)
from .platt import PlattCalibrator, fit_platt_from_pairs

__all__ = [
    "IsotonicCalibrator",
    "fit_isotonic_from_pairs",
    "fit_isotonic_pchip_from_pairs",
    "PlattCalibrator",
    "fit_platt_from_pairs",
    "ScoreCalibrator",
    "SUPPORTED_CALIBRATION_METHODS",
    "normalize_calibration_method",
    "sample_calibration_pairs",
    "fit_calibrator_from_pairs",
    "apply_calibrator",
]
