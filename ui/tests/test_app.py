"""Unit and Streamlit integration tests for the Insulin Use Classification UI.

Run from the project root:

    python -m unittest discover -s ui/tests -p "test_*.py" -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = UI_DIR.parent
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

from services.analytics_service import (  # noqa: E402
    get_analytics_bundle,
    model_metrics_frame,
    reconstruct_split,
)
from services.model_loader import get_model_registry  # noqa: E402
from services.prediction_service import (  # noqa: E402
    explain_prediction,
    predict_with_model,
)
from utils.config import (  # noqa: E402
    ANALYTICS_BUNDLE_PATH,
    DEFAULT_MODEL_KEY,
    EXAMPLE_PROFILES,
    FEATURE_ORDER,
    MODEL_ORDER,
)
from utils.validation import (  # noqa: E402
    ValidationError,
    build_patient_record,
    compute_average_glucose,
    compute_bmi_category,
    validate_inputs,
)


class ModelServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = get_model_registry()

    def test_all_six_models_available(self) -> None:
        self.assertEqual(len(self.registry.available), 6)
        self.assertEqual(self.registry.available_keys, MODEL_ORDER)
        self.assertFalse(self.registry.unavailable)
        self.assertTrue(self.registry.schema_consistent)

    def test_default_is_tuned_xgboost(self) -> None:
        self.assertEqual(self.registry.default_key, DEFAULT_MODEL_KEY)

    def test_every_model_predicts_both_examples(self) -> None:
        for key in self.registry.available_keys:
            loaded = self.registry.available[key]
            for profile_key, expected in (("positive", "Yes"), ("negative", "No")):
                result = predict_with_model(
                    loaded, EXAMPLE_PROFILES[profile_key]["values"]
                )
                self.assertEqual(result.model_key, key)
                self.assertEqual(result.label, expected)
                self.assertGreaterEqual(result.positive_probability, 0.0)
                self.assertLessEqual(result.positive_probability, 1.0)

    def test_schema_is_exactly_29_ordered_columns(self) -> None:
        record = build_patient_record(EXAMPLE_PROFILES["positive"]["values"])
        self.assertEqual(list(record.keys()), FEATURE_ORDER)
        self.assertEqual(len(record), 29)

    def test_derived_features_match_preprocessing_rules(self) -> None:
        self.assertEqual(compute_bmi_category(17.0), "Underweight")
        self.assertEqual(compute_bmi_category(22.0), "Normal")
        self.assertEqual(compute_bmi_category(27.17), "Overweight")
        self.assertEqual(compute_bmi_category(31.0), "Obese")
        self.assertEqual(
            compute_average_glucose(
                {
                    "fasting_glucose_mg_dl": 100.0,
                    "random_glucose_mg_dl": 120.0,
                    "post_meal_glucose_mg_dl": 140.0,
                    "two_hour_glucose_mg_dl": 160.0,
                }
            ),
            130.0,
        )

    def test_validation_rejects_bad_inputs(self) -> None:
        bad = dict(EXAMPLE_PROFILES["positive"]["values"])
        bad["age"] = 4
        self.assertTrue(validate_inputs(bad))
        with self.assertRaises(ValidationError):
            build_patient_record(bad)

    def test_shap_available_for_xgboost(self) -> None:
        contributions, reason, _ = explain_prediction(
            self.registry.available[DEFAULT_MODEL_KEY],
            EXAMPLE_PROFILES["positive"]["values"],
        )
        self.assertIsNone(reason)
        self.assertTrue(contributions)

    def test_shap_unavailable_for_svm_is_explicit(self) -> None:
        contributions, reason, _ = explain_prediction(
            self.registry.available["svm_model"],
            EXAMPLE_PROFILES["positive"]["values"],
        )
        self.assertIsNone(contributions)
        self.assertTrue(reason)

    def test_split_reconstruction(self) -> None:
        from services.analytics_service import load_dataset

        X_train, X_test, y_train, y_test = reconstruct_split(load_dataset())
        self.assertEqual(X_train.shape, (12380, 29))
        self.assertEqual(X_test.shape, (3095, 29))
        self.assertEqual(int(y_test.sum()), 86)
        self.assertEqual(int(y_train.sum()), 342)


class AnalyticsTests(unittest.TestCase):
    def test_precomputed_bundle_is_valid(self) -> None:
        self.assertTrue(ANALYTICS_BUNDLE_PATH.exists())
        bundle = json.loads(ANALYTICS_BUNDLE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(bundle["curves"]), 6)
        self.assertTrue(bundle["shap_global"])
        self.assertEqual(bundle["shap_source_model"], "tuned_xgboost_model")
        self.assertFalse(bundle["unavailable"])

    def test_bundle_loader_returns_curves(self) -> None:
        bundle = get_analytics_bundle()
        self.assertEqual(len(bundle["curves"]), 6)
        for key in MODEL_ORDER:
            self.assertIn(key, bundle["curves"])
            self.assertIn("roc", bundle["curves"][key])
            self.assertIn("pr", bundle["curves"][key])

    def test_metrics_frame_matches_config(self) -> None:
        frame = model_metrics_frame()
        self.assertEqual(len(frame), 6)
        xgb = frame.loc[frame["model_key"] == "tuned_xgboost_model"].iloc[0]
        self.assertAlmostEqual(float(xgb["Test PR-AUC"]), 0.2933, places=6)
        self.assertAlmostEqual(float(xgb["Test ROC-AUC"]), 0.9576, places=6)


try:
    from streamlit.testing.v1 import AppTest
except Exception:  # pragma: no cover - older streamlit
    AppTest = None  # type: ignore[assignment]


@unittest.skipIf(AppTest is None, "streamlit testing API unavailable")
class StreamlitAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app_path = str(UI_DIR / "app.py")

    def _new_app(self):
        app = AppTest.from_file(self.app_path, default_timeout=300)
        app.run()
        return app

    def _assert_clean(self, app) -> None:
        self.assertEqual(list(app.exception), [])

    def test_app_starts_without_exception(self) -> None:
        app = self._new_app()
        self._assert_clean(app)
        self.assertEqual(app.session_state["nav_page"], "Home")
        self.assertEqual(
            app.session_state["selected_model"], DEFAULT_MODEL_KEY
        )
        selectbox = app.sidebar.selectbox[0]
        self.assertEqual(
            list(selectbox.options),
            [self._display(key) for key in MODEL_ORDER],
        )

    def _display(self, key: str) -> str:
        from utils.config import MODEL_SPECS

        return MODEL_SPECS[key]["display"]

    def test_model_selection_persists(self) -> None:
        app = self._new_app()
        app.sidebar.selectbox[0].select("logistic_regression_model")
        app.run()
        self._assert_clean(app)
        self.assertEqual(
            app.session_state["selected_model"], "logistic_regression_model"
        )
        # A rerun must keep the selection.
        app.run()
        self.assertEqual(
            app.session_state["selected_model"], "logistic_regression_model"
        )

    def test_model_change_preserves_patient_inputs(self) -> None:
        app = self._new_app()
        app.sidebar.radio[0].set_value("Patient Assessment")
        app.run()
        self._assert_clean(app)
        age_widget = [w for w in app.number_input if w.key == "field_age"][0]
        age_widget.set_value(63)
        app.run()
        self._assert_clean(app)
        self.assertEqual(app.session_state["field_age"], 63)
        app.sidebar.selectbox[0].select("svm_model")
        app.run()
        self._assert_clean(app)
        self.assertEqual(app.session_state["selected_model"], "svm_model")
        self.assertEqual(app.session_state["field_age"], 63)

    def test_every_page_renders(self) -> None:
        app = self._new_app()
        for page in (
            "Patient Assessment",
            "Model Analytics",
            "Data Insights",
            "About Project",
            "Home",
        ):
            app.sidebar.radio[0].set_value(page)
            app.run()
            self._assert_clean(app)
            self.assertEqual(app.session_state["nav_page"], page)

    def test_prediction_form_submits_with_selected_model(self) -> None:
        app = self._new_app()
        app.sidebar.radio[0].set_value("Patient Assessment")
        app.sidebar.selectbox[0].select("decision_tree_model")
        app.run()
        self._assert_clean(app)

        # Load the positive dataset example through its button.
        positive_buttons = [
            button for button in app.button if "positive sample" in button.label.lower()
        ]
        self.assertTrue(positive_buttons)
        positive_buttons[0].click()
        app.run()
        self._assert_clean(app)

        submit = [b for b in app.button if "run prediction" in b.label.lower()]
        self.assertTrue(submit)
        submit[0].click()
        app.run()
        self._assert_clean(app)

        result = app.session_state["prediction_result"]
        self.assertEqual(result.model_key, "decision_tree_model")
        self.assertIn(result.label, {"Yes", "No"})
        self.assertEqual(
            app.session_state["prediction_timestamp"] is not None, True
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
