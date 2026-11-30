"""Streamlit integration checks for assessment presets and input validation."""

import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest
from physics import calculate_physics


APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
GEAR_A = {
    "module_mm": 4.0,
    "teeth": 36,
    "face_width_mm": 30.0,
    "torque_Nm": 60.0,
    "rpm": 1200,
    "tensile_strength_MPa": 700.0,
    "operating_temp_C": 50.0,
}
GEAR_B = {
    "module_mm": 2.5,
    "teeth": 24,
    "face_width_mm": 20.0,
    "torque_Nm": 150.0,
    "rpm": 2000,
    "tensile_strength_MPa": 500.0,
    "operating_temp_C": 90.0,
}


class DashboardPresetTests(unittest.TestCase):
    def make_app(self):
        return AppTest.from_file(APP_PATH, default_timeout=120).run()

    def assert_inputs(self, app, expected):
        for index, (name, value) in enumerate(expected.items()):
            with self.subTest(input=name):
                self.assertEqual(app.number_input[index].value, value)

    def test_all_sections_render_without_script_errors(self):
        app = self.make_app()
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Risk Assessment", "Model Performance", "Dataset Insights", "Methodology"],
        )
        self.assertFalse(app.exception)

    def test_presets_fill_all_seven_inputs_and_remain_editable(self):
        app = self.make_app()
        self.assert_inputs(app, GEAR_A)

        app.radio[0].set_value("Gear B — High Risk example").run()
        self.assert_inputs(app, GEAR_B)

        app.number_input[0].set_value(3.0).run()
        self.assertEqual(app.number_input[0].value, 3.0)
        app.radio[0].set_value("Custom input").run()
        self.assertEqual(app.number_input[0].value, 3.0)

    def test_invalid_input_shows_error_and_never_stores_prediction(self):
        app = self.make_app()
        app.number_input[1].set_value(5).run()

        app.button[0].click().run()

        self.assertTrue(app.error)
        self.assertNotIn("gear_assessment", app.session_state)

    def test_model_loading_error_is_shown_without_partial_assessment(self):
        app = self.make_app()
        st.cache_resource.clear()
        with patch("gear_ml.joblib.load", side_effect=OSError("model file unavailable")):
            app.button[0].click().run()

        self.assertTrue(app.error)
        self.assertIn("model file unavailable", app.error[0].value)
        self.assertNotIn("gear_assessment", app.session_state)

    def test_disagreement_is_explicitly_reported(self):
        app = self.make_app()
        app.session_state["gear_assessment"] = {
            "inputs": GEAR_A,
            "physics": calculate_physics(**GEAR_A).to_dict(),
            "ml": {
                "predicted_class": 1,
                "class_label": "High Risk",
                "high_risk_probability": 0.7,
                "threshold": 0.3,
            },
        }
        app.run()

        comparison = [item.value for item in app.markdown if "The assessments differ" in item.value]
        self.assertTrue(comparison)
        self.assertIn("physics reports Safer", comparison[0])
        self.assertIn("model reports High Risk", comparison[0])

    def test_preset_results_match_examples_and_edits_clear_stale_results(self):
        app = self.make_app()
        examples = [
            ("Gear A — Safer example", GEAR_A, 0, "Safer", 0.01, 4.938331),
            ("Gear B — High Risk example", GEAR_B, 1, "High Risk", 0.96, 0.200757),
        ]
        for preset, inputs, class_id, label, probability, safety_index in examples:
            app.radio[0].set_value(preset).run()
            self.assert_inputs(app, inputs)
            app.button[0].click().run()
            result = app.session_state["gear_assessment"]
            self.assertEqual(result["ml"]["predicted_class"], class_id)
            self.assertEqual(result["ml"]["class_label"], label)
            self.assertAlmostEqual(result["ml"]["high_risk_probability"], probability)
            self.assertEqual(result["physics"]["physics_class"], class_id)
            self.assertEqual(result["physics"]["class_label"], label)
            self.assertAlmostEqual(result["physics"]["safety_index"], safety_index, places=6)

            app.number_input[0].set_value(inputs["module_mm"] + 0.1).run()
            self.assertNotIn("gear_assessment", app.session_state)


if __name__ == "__main__":
    unittest.main()
