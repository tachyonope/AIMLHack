"""Input preparation and prediction for the educational Gear Safety Classifier."""

from numbers import Real
from pathlib import Path
from warnings import catch_warnings, simplefilter

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from sklearn.exceptions import InconsistentVersionWarning


FEATURE_COLUMNS = [
    "module_mm",
    "teeth",
    "face_width_mm",
    "torque_Nm",
    "rpm",
    "tensile_strength_MPa",
    "operating_temp_C",
]
TARGET_COLUMN = "high_risk"
LOG_STRESS_COLUMN = "log_stress_ratio"
CLASS_LABELS = {0: "Safer", 1: "High Risk"}
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models/member_1.joblib"
EDUCATIONAL_NOTICE = (
    "For educational assessment only. "
    "Model probabilities estimate the competition dataset's High Risk label. "
    "They are not certified engineering failure probabilities. "
    "Certified engineering safety decisions require a qualified engineering assessment."
)


def prepare_features(inputs, include_log_stress_ratio=False):
    """Validate a DataFrame of raw gear inputs and return features in model order."""
    missing = [name for name in FEATURE_COLUMNS if name not in inputs.columns]
    if missing:
        raise ValueError(f"Missing gear inputs: {', '.join(missing)}.")
    if len(inputs.columns) != len(FEATURE_COLUMNS):
        raise ValueError("Provide exactly the seven gear input columns.")

    features = inputs.loc[:, FEATURE_COLUMNS].copy()
    for name in FEATURE_COLUMNS:
        values = features[name]
        if not is_numeric_dtype(values) or is_bool_dtype(values) or is_complex_dtype(values):
            raise ValueError(f"{name} must be real and numeric.")
        if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{name} must contain finite values.")

    for name in ("module_mm", "face_width_mm", "torque_Nm", "tensile_strength_MPa"):
        if (features[name] <= 0).any():
            raise ValueError(f"{name} must be positive.")

    teeth = features["teeth"]
    if ((teeth <= 0) | (teeth % 1 != 0)).any():
        raise ValueError("teeth must be a positive whole number.")
    lewis_factor = 0.154 - 0.912 / teeth
    if (lewis_factor <= 0).any():
        raise ValueError("teeth must give a positive Lewis factor.")
    if (features["rpm"] < 0).any():
        raise ValueError("rpm must be nonnegative.")
    if (features["operating_temp_C"] < -273.15).any():
        raise ValueError("operating_temp_C must be at or above absolute zero.")

    if include_log_stress_ratio:
        # Each ratio uses one design's inputs and the fixed constants from the brief.
        module = features["module_mm"].astype(float)
        pitch_diameter_mm = module * teeth
        torque_Nmm = features["torque_Nm"].astype(float) * 1000
        tooth_load_N = 2 * torque_Nmm / pitch_diameter_mm
        bending_stress_MPa = tooth_load_N / (features["face_width_mm"] * module * lewis_factor)

        # Use signed arithmetic for RPM and Celsius values below their offsets.
        rpm = features["rpm"].astype(float)
        temperature = features["operating_temp_C"].astype(float)
        speed_factor = 1 + 0.00005 * (rpm - 500)
        temperature_factor = 1 + 0.0015 * (temperature - 40).clip(lower=0)
        effective_stress_MPa = bending_stress_MPa * speed_factor * temperature_factor
        allowable_stress_MPa = features["tensile_strength_MPa"] / 2.5

        # This ratio is the reciprocal of the brief's Safety Index.
        stress_ratio = effective_stress_MPa / allowable_stress_MPa
        if not np.isfinite(stress_ratio).all() or (stress_ratio <= 0).any():
            raise ValueError("The inputs must produce a positive, finite stress ratio.")
        features[LOG_STRESS_COLUMN] = np.log(stress_ratio)

    return features


def load_model(path=DEFAULT_MODEL_PATH):
    """Load the project bundle from a trusted file, using its standard path by default."""
    try:
        with catch_warnings():
            simplefilter("error", InconsistentVersionWarning)
            bundle = joblib.load(path)
    except InconsistentVersionWarning as exc:
        raise ValueError(
            f"This model requires scikit-learn {exc.original_sklearn_version}. "
            f"The current version is {exc.current_sklearn_version}. "
            "Use the project requirements to set up the matching environment."
        ) from exc
    required_keys = {"estimator", "include_log_stress_ratio", "threshold", "feature_names"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError("Expected a Gear Safety Classifier model bundle.")

    threshold = bundle["threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 <= threshold <= 1:
        raise ValueError("The saved threshold must be numeric and between 0 and 1.")

    expected_features = FEATURE_COLUMNS.copy()
    if bundle["include_log_stress_ratio"]:
        expected_features.append(LOG_STRESS_COLUMN)
    fitted_features = list(getattr(bundle["estimator"], "feature_names_in_", []))
    if bundle["feature_names"] != expected_features or fitted_features != expected_features:
        raise ValueError("The saved feature order does not match this prediction interface.")
    return bundle


def high_risk_probabilities(estimator, features):
    """Read class-1 probabilities using the estimator's actual class order."""
    high_risk_index = list(estimator.classes_).index(1)
    return estimator.predict_proba(features)[:, high_risk_index]


def predict_risk(inputs=None, model_bundle=None, **gear_inputs):
    """Predict from one gear dictionary or seven named gear values."""
    if model_bundle is None:
        raise ValueError("Pass the model bundle returned by load_model().")
    if inputs is not None and gear_inputs:
        raise ValueError("Use either an input dictionary or named gear values.")
    if inputs is None:
        inputs = gear_inputs
    if not isinstance(inputs, dict):
        raise ValueError("Gear inputs must be a dictionary of named values.")

    features = prepare_features(pd.DataFrame([inputs]), model_bundle["include_log_stress_ratio"])
    estimator = model_bundle["estimator"]
    threshold = model_bundle["threshold"]

    probability = float(high_risk_probabilities(estimator, features)[0])
    predicted_class = int(probability >= threshold)
    return {
        "predicted_class": predicted_class,
        "class_label": CLASS_LABELS[predicted_class],
        "high_risk_probability": probability,
        "threshold": float(threshold),
    }
