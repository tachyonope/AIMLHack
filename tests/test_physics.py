"""Unit tests for Member 2's specified educational gear physics engine."""

import unittest
import pandas as pd

from physics.formulas import (
    allowable_stress_MPa,
    bending_stress_MPa,
    effective_stress_MPa,
    lewis_form_factor,
    pitch_diameter,
    safety_index,
    speed_factor,
    tangential_force,
    temperature_factor,
)
from physics.physics_engine import analyze_dataframe, analyze_records, calculate_physics
from physics.validation import InputValidationError


GEAR_A = {
    "module_mm": 4.0,
    "teeth": 36,
    "face_width_mm": 30.0,
    "torque_Nm": 60.0,
    "rpm": 1200,
    "tensile_strength_MPa": 700.0,
    "operating_temp_C": 50.0,
}


class FormulaTests(unittest.TestCase):
    def test_each_formula(self):
        self.assertEqual(pitch_diameter(4, 36), 144)
        self.assertAlmostEqual(tangential_force(60, 144), 833.3333333333)
        self.assertAlmostEqual(lewis_form_factor(36), 0.1286666666667)
        self.assertAlmostEqual(bending_stress_MPa(833.3333333333, 30, 4, 0.1286666666667), 53.9723661)
        self.assertEqual(allowable_stress_MPa(700), 280)
        self.assertAlmostEqual(speed_factor(1200), 1.035)
        self.assertAlmostEqual(temperature_factor(50), 1.015)
        self.assertAlmostEqual(effective_stress_MPa(10, 2, 3), 60)
        self.assertAlmostEqual(safety_index(280, 56), 5)


class EngineTests(unittest.TestCase):
    def test_gear_a_example(self):
        result = calculate_physics(**GEAR_A)
        self.assertAlmostEqual(result.safety_index, 4.9383308, places=6)
        self.assertEqual(result.physics_class, 0)
        self.assertEqual(result.class_label, "Safer")
        self.assertTrue(result.warnings)
        self.assertTrue(result.limitations)

    def test_boundary_equality_is_safer(self):
        baseline = calculate_physics(**GEAR_A)
        # Set allowable stress equal to effective stress, making SI exactly 1.
        equal_inputs = dict(GEAR_A, tensile_strength_MPa=2.5 * baseline.effective_stress_MPa)
        result = calculate_physics(**equal_inputs)
        self.assertEqual(result.safety_index, 1.0)
        self.assertEqual(result.physics_class, 0)

    def test_below_boundary_is_high_risk(self):
        inputs = dict(GEAR_A, tensile_strength_MPa=2.5 * 0.999 * calculate_physics(**GEAR_A).effective_stress_MPa)
        result = calculate_physics(**inputs)
        self.assertLess(result.safety_index, 1)
        self.assertEqual(result.physics_class, 1)

    def test_result_dictionary_has_units_and_class(self):
        result = calculate_physics(**GEAR_A).to_dict()
        self.assertIn("pitch_diameter_mm", result)
        self.assertIn("effective_stress_MPa", result)
        self.assertIn("physics_class", result)
        self.assertIsInstance(result["warnings"], list)

    def test_invalid_inputs(self):
        cases = [
            ("module_mm", 0),
            ("teeth", 5),  # Lewis factor is non-positive.
            ("teeth", 20.5),
            ("face_width_mm", 0),
            ("torque_Nm", -1),
            ("tensile_strength_MPa", 0),
            ("rpm", -1),
            ("operating_temp_C", float("nan")),
            ("operating_temp_C", float("inf")),
            ("torque_Nm", None),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaises(InputValidationError):
                    calculate_physics(**dict(GEAR_A, **{name: value}))

    def test_zero_rpm_is_valid_when_factor_stays_positive(self):
        result = calculate_physics(**dict(GEAR_A, rpm=0))
        self.assertAlmostEqual(result.speed_factor, 0.975)

    def test_batch_keeps_going_after_invalid_row(self):
        rows = [GEAR_A, dict(GEAR_A, module_mm=0), GEAR_A]
        results = analyze_records(rows)
        self.assertEqual(len(results), 3)
        self.assertIn("safety_index", results[0])
        self.assertIn("error", results[1])
        self.assertIn("safety_index", results[2])

    def test_dataframe_batch_preserves_inputs_without_duplicate_columns(self):
        original = pd.DataFrame([GEAR_A | {"high_risk": 1}])
        analyzed = analyze_dataframe(original)
        self.assertEqual(analyzed.columns.tolist().count("module_mm"), 1)
        self.assertTrue(original.equals(analyzed[original.columns]))
        self.assertEqual(analyzed.loc[0, "high_risk"], 1)
        self.assertIn("physics_class", analyzed.columns)

    def test_extreme_finite_inputs_do_not_return_infinite_assessment(self):
        with self.assertRaises(InputValidationError):
            calculate_physics(**dict(GEAR_A, torque_Nm=1e308, module_mm=1e-300))


if __name__ == "__main__":
    unittest.main()
