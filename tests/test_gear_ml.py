"""Run with python -m unittest discover -s tests -v."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from warnings import warn

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from gear_ml import FEATURE_COLUMNS, LOG_STRESS_COLUMN, load_model, predict_risk, prepare_features
from scripts.train_ml import compare_thresholds, recommend_threshold, validation_fold_numbers


GEAR_A = {
    "module_mm": 4.0,
    "teeth": 36,
    "face_width_mm": 30.0,
    "torque_Nm": 60.0,
    "rpm": 1200,
    "tensile_strength_MPa": 700.0,
    "operating_temp_C": 50.0,
}


class StubEstimator:
    # Reversed order proves the prediction reads classes_ instead of assuming a column.
    classes_ = [1, 0]
    feature_names_in_ = [*FEATURE_COLUMNS, LOG_STRESS_COLUMN]

    def __init__(self, probability=0.40):
        self.probability = probability

    def predict_proba(self, features):
        return np.array([[self.probability, 1 - self.probability]])


class GearMLTests(unittest.TestCase):
    def test_raw_feature_order_and_values(self):
        reversed_inputs = pd.DataFrame([dict(reversed(list(GEAR_A.items())))])
        raw = prepare_features(reversed_inputs)

        self.assertEqual(list(raw.columns), FEATURE_COLUMNS)
        self.assertEqual(raw.iloc[0].to_dict(), GEAR_A)

    def test_gear_a_matches_brief_safety_index(self):
        inputs = pd.DataFrame([GEAR_A])
        engineered = prepare_features(inputs, include_log_stress_ratio=True)

        self.assertEqual(list(engineered.columns), [*FEATURE_COLUMNS, LOG_STRESS_COLUMN])
        self.assertNotIn(LOG_STRESS_COLUMN, inputs.columns)
        self.assertAlmostEqual(math.exp(-engineered.at[0, LOG_STRESS_COLUMN]), 4.94, places=2)

    def test_ratio_doubles_with_double_torque(self):
        inputs = pd.DataFrame([GEAR_A, {**GEAR_A, "torque_Nm": 120.0}])
        logs = prepare_features(inputs, include_log_stress_ratio=True)[LOG_STRESS_COLUMN]

        self.assertAlmostEqual(logs.iloc[1] - logs.iloc[0], math.log(2))

    def test_temperature_factor_stays_one_at_or_below_40(self):
        inputs = pd.DataFrame([
            {**GEAR_A, "operating_temp_C": 25.0},
            {**GEAR_A, "operating_temp_C": 40.0},
            {**GEAR_A, "operating_temp_C": 50.0},
        ])
        logs = prepare_features(inputs, include_log_stress_ratio=True)[LOG_STRESS_COLUMN]

        self.assertAlmostEqual(logs.iloc[0], logs.iloc[1])
        self.assertAlmostEqual(logs.iloc[2] - logs.iloc[1], math.log(1.015))

    def test_unsigned_inputs_below_formula_offsets_match_signed_inputs(self):
        inputs = pd.DataFrame([{**GEAR_A, "rpm": 0, "operating_temp_C": 25}])
        unsigned = inputs.astype({"rpm": "uint64", "operating_temp_C": "uint64"})
        expected = prepare_features(inputs, include_log_stress_ratio=True)[LOG_STRESS_COLUMN]
        result = prepare_features(unsigned, include_log_stress_ratio=True)[LOG_STRESS_COLUMN]
        pd.testing.assert_series_equal(result, expected)

    def test_missing_input_is_rejected(self):
        inputs = pd.DataFrame([GEAR_A]).drop(columns="rpm")
        with self.assertRaisesRegex(ValueError, "Missing gear inputs: rpm"):
            prepare_features(inputs)

    def test_extra_input_cannot_enter_features(self):
        with self.assertRaisesRegex(ValueError, "exactly the seven"):
            prepare_features(pd.DataFrame([{**GEAR_A, "high_risk": 0}]))

    def test_invalid_values_are_rejected(self):
        invalid_values = [
            ("tensile_strength_MPa", "strong"),
            ("rpm", True),
            ("torque_Nm", float("nan")),
            ("module_mm", float("inf")),
            ("module_mm", 0),
            ("torque_Nm", 0),
            ("face_width_mm", -1),
            ("tensile_strength_MPa", 0),
            ("teeth", 24.5),
            ("teeth", 5),
            ("rpm", -1),
            ("operating_temp_C", -274),
        ]
        for name, value in invalid_values:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    prepare_features(pd.DataFrame([{**GEAR_A, name: value}]))

    def test_prediction_uses_high_risk_column_and_saved_cutoff(self):
        bundle = {
            "estimator": StubEstimator(),
            "include_log_stress_ratio": True,
            "threshold": 0.40,
        }
        self.assertEqual(predict_risk(GEAR_A, bundle), {
            "predicted_class": 1,
            "class_label": "High Risk",
            "high_risk_probability": 0.40,
            "threshold": 0.40,
        })
        self.assertEqual(predict_risk(GEAR_A, {**bundle, "threshold": 0.50})["predicted_class"], 0)

    def test_reload_preserves_named_prediction_and_cutoff_equality(self):
        bundle = {
            "estimator": StubEstimator(probability=0.30),
            "include_log_stress_ratio": True,
            "threshold": 0.30,
            "feature_names": [*FEATURE_COLUMNS, LOG_STRESS_COLUMN],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(bundle, path)
            loaded = load_model(path)
            self.assertEqual(
                predict_risk(model_bundle=loaded, **GEAR_A),
                predict_risk(GEAR_A, bundle),
            )
            self.assertEqual(predict_risk(GEAR_A, loaded)["predicted_class"], 1)

    def test_loading_rejects_incompatible_feature_order(self):
        bundle = {
            "estimator": StubEstimator(),
            "include_log_stress_ratio": True,
            "threshold": 0.30,
            "feature_names": [LOG_STRESS_COLUMN, *FEATURE_COLUMNS],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(bundle, path)
            with self.assertRaisesRegex(ValueError, "feature order"):
                load_model(path)

    def test_loading_rejects_invalid_saved_threshold(self):
        bundle = {
            "estimator": StubEstimator(),
            "include_log_stress_ratio": True,
            "threshold": float("nan"),
            "feature_names": [*FEATURE_COLUMNS, LOG_STRESS_COLUMN],
        }
        with patch("gear_ml.joblib.load", return_value=bundle):
            with self.assertRaisesRegex(ValueError, "saved threshold"):
                load_model()

    def test_loading_explains_scikit_learn_version_mismatch(self):
        def warn_on_load(path):
            warn(InconsistentVersionWarning(
                estimator_name="RandomForestClassifier",
                current_sklearn_version="1.8.0",
                original_sklearn_version="1.9.1",
            ))

        with patch("gear_ml.joblib.load", side_effect=warn_on_load):
            with self.assertRaisesRegex(ValueError, r"requires scikit-learn 1\.9\.1"):
                load_model()

    def test_predict_risk_validates_named_inputs(self):
        bundle = {
            "estimator": StubEstimator(),
            "include_log_stress_ratio": True,
            "threshold": 0.30,
        }
        with self.assertRaisesRegex(ValueError, "torque_Nm must be positive"):
            predict_risk(model_bundle=bundle, **{**GEAR_A, "torque_Nm": 0})
        with self.assertRaisesRegex(ValueError, "either an input dictionary or named gear values"):
            predict_risk(GEAR_A, bundle, rpm=1000)


class ThresholdTests(unittest.TestCase):
    def test_threshold_metrics_include_probabilities_equal_to_cutoff(self):
        results = compare_thresholds([1, 1, 0, 0], np.array([0.50, 0.20, 0.40, 0.10]))
        self.assertEqual(results["threshold"].tolist(), [0.50, 0.40, 0.30, 0.20])

        at_half = results.iloc[0]
        self.assertEqual(at_half["true_positives"], 1)
        self.assertEqual(at_half["true_negatives"], 2)
        self.assertEqual(at_half["false_positives"], 0)
        self.assertEqual(at_half["false_negatives"], 1)
        self.assertAlmostEqual(at_half["accuracy"], 0.75)
        self.assertAlmostEqual(at_half["precision"], 1.0)
        self.assertAlmostEqual(at_half["recall"], 0.50)
        self.assertAlmostEqual(at_half["f1"], 2 / 3)

    def test_recommendation_uses_misses_then_alarms_then_higher_cutoff(self):
        results = pd.DataFrame({
            "threshold": [0.50, 0.20, 0.30, 0.40],
            "false_negatives": [2, 1, 1, 1],
            "false_positives": [0, 4, 3, 3],
        })
        self.assertEqual(recommend_threshold(results), 0.40)

    def test_each_row_is_assigned_to_one_validation_fold(self):
        folds = [([1, 3], [0, 2]), ([0, 2], [1, 3])]
        self.assertEqual(validation_fold_numbers(folds, 4).tolist(), [1, 2, 1, 2])

    def test_overlapping_training_and_validation_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "both training and validation"):
            validation_fold_numbers([([0, 1], [0, 2])], 3)

    def test_missing_or_repeated_validation_rows_are_rejected(self):
        for folds in ([([2], [0, 1])], [([2], [0, 0, 1]), ([0, 1], [2])]):
            with self.subTest(folds=folds):
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    validation_fold_numbers(folds, 3)


if __name__ == "__main__":
    unittest.main()
