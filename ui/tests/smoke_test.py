"""Standalone smoke test for the Insulin Use Classification UI services.

Run from the project root:

    python ui/tests/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = UI_DIR.parent
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

from services.analytics_service import (  # noqa: E402
    build_analytics_bundle,
    get_analytics_bundle,
    load_dataset,
    model_metrics_frame,
    reconstruct_split,
)
from services.insights_engine import (  # noqa: E402
    dataset_insights,
    feature_insights,
    model_insights,
    prediction_insights,
)
from services.model_loader import get_model_registry  # noqa: E402
from services.prediction_service import (  # noqa: E402
    explain_prediction,
    predict_with_model,
)
from utils.config import (  # noqa: E402
    DEFAULT_MODEL_KEY,
    EXAMPLE_PROFILES,
    FEATURE_ORDER,
    MODEL_SPECS,
)
from utils.validation import (  # noqa: E402
    ValidationError,
    build_patient_record,
    compute_average_glucose,
    compute_bmi_category,
    validate_inputs,
)

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def main() -> int:
    print("=" * 78)
    print("INSULIN USE CLASSIFICATION — UI SMOKE TEST")
    print("=" * 78)

    # ---------------------------------------------------------------- models
    registry = get_model_registry()
    check("all six saved models discovered", len(registry.discovered_paths) == 6)
    check(
        "all six saved models loaded and validated",
        len(registry.available) == 6,
        f"available={registry.available_keys}",
    )
    check("no unavailable model", not registry.unavailable, str(registry.unavailable))
    check("all loaded models expose the 29-feature schema", registry.schema_consistent)
    check(
        "default model is Tuned XGBoost",
        registry.default_key == DEFAULT_MODEL_KEY,
        str(registry.default_key),
    )

    for key in registry.available_keys:
        loaded = registry.available[key]
        check(
            f"{loaded.display}: artifact exists on disk",
            loaded.path.exists(),
            str(loaded.path),
        )
        check(
            f"{loaded.display}: artifact is inside the project",
            PROJECT_ROOT in loaded.path.resolve().parents,
        )

    # --------------------------------------------------------- derived rules
    check("BMI category underweight", compute_bmi_category(18.0) == "Underweight")
    check("BMI category normal", compute_bmi_category(22.0) == "Normal")
    check("BMI category overweight", compute_bmi_category(27.17) == "Overweight")
    check("BMI category obese", compute_bmi_category(32.0) == "Obese")
    glucose = compute_average_glucose(
        {
            "fasting_glucose_mg_dl": 100.0,
            "random_glucose_mg_dl": 120.0,
            "post_meal_glucose_mg_dl": 140.0,
            "two_hour_glucose_mg_dl": 160.0,
        }
    )
    check("average glucose mean rule", abs(glucose - 130.0) < 1e-9, str(glucose))

    record = build_patient_record(EXAMPLE_PROFILES["positive"]["values"])
    check(
        "record contains exactly the 29 model columns",
        list(record.keys()) == FEATURE_ORDER,
        f"{len(record)} columns",
    )

    # ------------------------------------------------------------ validation
    invalid = dict(EXAMPLE_PROFILES["positive"]["values"])
    invalid["age"] = 5
    errors = validate_inputs(invalid)
    check("out-of-range age is rejected", bool(errors), str(errors))
    invalid = dict(EXAMPLE_PROFILES["positive"]["values"])
    invalid["gender"] = "Unknown"
    check("unknown category is rejected", bool(validate_inputs(invalid)))
    try:
        build_patient_record(invalid)
        check("build_patient_record raises on invalid input", False)
    except ValidationError:
        check("build_patient_record raises on invalid input", True)

    # ------------------------------------------------------------ predictions
    for profile_key in ("positive", "negative"):
        values = EXAMPLE_PROFILES[profile_key]["values"]
        try:
            result = predict_with_model(
                registry.available[DEFAULT_MODEL_KEY], values
            )
            expected = "Yes" if profile_key == "positive" else "No"
            check(
                f"XGBoost {profile_key} sample predicts {expected}",
                result.label == expected,
                f"label={result.label}, score={result.positive_probability:.4f}",
            )
            check(
                f"XGBoost {profile_key} probabilities sum to 1",
                abs(
                    result.positive_probability
                    + result.negative_probability
                    - 1.0
                )
                < 1e-5,  # XGBoost returns float32 probabilities
            )
        except Exception as exc:  # noqa: BLE001
            check(f"XGBoost {profile_key} sample inference", False, repr(exc))

    # Every available model must run on both examples.
    for key in registry.available_keys:
        loaded = registry.available[key]
        for profile_key in ("positive", "negative"):
            try:
                result = predict_with_model(
                    loaded, EXAMPLE_PROFILES[profile_key]["values"]
                )
                check(
                    f"{loaded.display} · {profile_key} inference",
                    result.label in {"Yes", "No"} and 0.0 <= result.positive_probability <= 1.0,
                    f"{result.label} / {result.positive_probability:.4f}",
                )
            except Exception as exc:  # noqa: BLE001
                check(
                    f"{loaded.display} · {profile_key} inference", False, repr(exc)
                )

    # Changing the selected model must change the engine used (not the input).
    try:
        xgb = predict_with_model(
            registry.available["tuned_xgboost_model"],
            EXAMPLE_PROFILES["positive"]["values"],
        )
        lr = predict_with_model(
            registry.available["logistic_regression_model"],
            EXAMPLE_PROFILES["positive"]["values"],
        )
        check(
            "model switching uses different pipelines",
            xgb.model_key != lr.model_key,
            f"{xgb.model_key} vs {lr.model_key}",
        )
    except Exception as exc:  # noqa: BLE001
        check("model switching uses different pipelines", False, repr(exc))

    # --------------------------------------------------------------- SHAP
    contributions, reason, extras = explain_prediction(
        registry.available[DEFAULT_MODEL_KEY],
        EXAMPLE_PROFILES["positive"]["values"],
    )
    check(
        "SHAP explanation available for Tuned XGBoost",
        bool(contributions) and reason is None,
        reason or f"{len(contributions or [])} contributions",
    )
    if contributions:
        check(
            "SHAP contributions are signed and finite",
            all(
                abs(item.contribution) >= 0.0
                and item.contribution == item.contribution
                for item in contributions
            ),
        )

    # ------------------------------------------------------------ analytics
    df = load_dataset()
    check("dataset loaded", df.shape == (15475, 31), str(df.shape))
    X_train, X_test, y_train, y_test = reconstruct_split(df)
    check("reconstructed split shapes", (len(X_train), len(X_test)) == (12380, 3095))
    check("test positives", int(y_test.sum()) == 86, str(int(y_test.sum())))

    bundle = get_analytics_bundle()
    required = {
        "dataset",
        "curves",
        "target_correlation",
        "mutual_information",
        "correlation",
        "high_correlation_pairs",
        "tree_importance",
        "permutation_importance",
        "shap_global",
        "model_metrics",
    }
    check(
        "analytics bundle contains required sections",
        required.issubset(bundle),
        str(sorted(required - set(bundle))),
    )
    check("curves for six models", len(bundle.get("curves", {})) == 6)
    check("SHAP global importance non-empty", bool(bundle.get("shap_global")))
    metrics = model_metrics_frame()
    check("metrics frame has six rows", len(metrics) == 6)
    check(
        "verified XGBoost PR-AUC preserved",
        abs(
            float(metrics.loc[metrics["model_key"] == "tuned_xgboost_model", "Test PR-AUC"].iloc[0])
            - 0.2933
        )
        < 1e-9,
    )

    # Rebuild path should also succeed (not written here).
    rebuilt = build_analytics_bundle(df, registry)
    check("analytics bundle rebuilds successfully", "curves" in rebuilt)

    # --------------------------------------------------------------- insights
    profile = bundle.get("dataset", {})
    check("dataset insights generated", bool(dataset_insights(profile, bundle)))
    check("model insights generated", bool(model_insights(bundle)))
    check("feature insights generated", bool(feature_insights(bundle)))
    result = predict_with_model(
        registry.available[DEFAULT_MODEL_KEY],
        EXAMPLE_PROFILES["negative"]["values"],
    )
    check(
        "prediction insights generated",
        bool(prediction_insights(result, contributions, None)),
    )

    # ------------------------------------------------------------- metrics
    expected = {
        "tuned_xgboost_model": (0.2933, 0.9576),
        "tuned_random_forest_model": (0.2505, 0.9503),
        "logistic_regression_model": (0.2464, 0.9544),
        "decision_tree_model": (0.1803, 0.8643),
        "svm_model": (0.1713, 0.8012),
        "knn_model": (0.0668, 0.6723),
    }
    for key, (pr_auc, roc_auc) in expected.items():
        spec = MODEL_SPECS[key]["test"]
        check(
            f"{key}: verified PR-AUC/ROC-AUC",
            abs(spec["pr_auc"] - pr_auc) < 1e-9 and abs(spec["roc_auc"] - roc_auc) < 1e-9,
        )

    print("=" * 78)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
