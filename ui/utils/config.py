"""Central configuration for the Insulin Use Classification application.

Everything in this module is derived from the existing project artifacts:
- data/preprocessed/diabetes_preprocessed.csv
- ml_models/ML_Models_&_comparison.ipynb
- ml_models/saved_models/trained_models/**/*.joblib

No original project file is imported at runtime except the read-only CSV and
the saved model artifacts.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
UI_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = UI_DIR.parent

ASSETS_DIR = UI_DIR / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"
ANALYTICS_BUNDLE_PATH = ASSETS_DIR / "analytics.json"

HERO_IMAGE_SOURCE = UI_DIR / "AI-Powered Insulin Classification.png"
HERO_IMAGE_RENDER = ASSETS_DIR / "hero_image.webp"

DATA_PATH = PROJECT_ROOT / "data" / "preprocessed" / "diabetes_preprocessed.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "diabetes_clean_20000_29cols.csv"

# The project keeps its models inside ml_models/saved_models/trained_models/.
# Both the original Colab export tree ("content/models") and a mirror
# ("models") are present. The loader discovers either layout.
SAVED_MODEL_SEARCH_ROOTS = (
    PROJECT_ROOT / "ml_models" / "saved_models",
    PROJECT_ROOT / "saved_models",
)

# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
APP_NAME = "Insulin Use Classification"
APP_TAGLINE = "AI-powered binary classification of insulin usage status"
APP_VERSION = "1.0.0"

TARGET_COLUMN = "insulin_use"
TARGET_MAP = {"No": 0, "Yes": 1}
TARGET_LABELS = {0: "No", 1: "Yes"}

DISCLAIMER = (
    "This application is an experimental machine-learning research and "
    "educational tool. Its output is not a medical diagnosis, is not a "
    "clinically calibrated risk score, and must never replace evaluation by a "
    "qualified healthcare professional. The system does not calculate, "
    "recommend, or prescribe insulin doses."
)

# ---------------------------------------------------------------------------
# Exact model input schema (verified from the saved pipelines)
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    "age",
    "gender",
    "weight_kg",
    "bmi",
    "body_fat_percentage",
    "fasting_glucose_mg_dl",
    "random_glucose_mg_dl",
    "post_meal_glucose_mg_dl",
    "two_hour_glucose_mg_dl",
    "hba1c_percent",
    "fasting_insulin_uIU_ml",
    "c_peptide_ng_ml",
    "insulin_resistance_index",
    "heart_rate",
    "urine_albumin_creatinine_ratio",
    "physical_activity_level",
    "exercise_days_per_week",
    "daily_steps",
    "sleep_hours",
    "stress_level",
    "diet_quality_score",
    "daily_calorie_intake",
    "carbohydrate_percent",
    "sugar_grams_per_day",
    "diabetes_medication",
    "medication_adherence_percent",
    "diabetes_type",
    "bmi_category",
    "average_glucose",
]

NUMERIC_FEATURES = [
    "age",
    "weight_kg",
    "bmi",
    "body_fat_percentage",
    "fasting_glucose_mg_dl",
    "random_glucose_mg_dl",
    "post_meal_glucose_mg_dl",
    "two_hour_glucose_mg_dl",
    "hba1c_percent",
    "fasting_insulin_uIU_ml",
    "c_peptide_ng_ml",
    "insulin_resistance_index",
    "heart_rate",
    "urine_albumin_creatinine_ratio",
    "exercise_days_per_week",
    "daily_steps",
    "sleep_hours",
    "diet_quality_score",
    "daily_calorie_intake",
    "carbohydrate_percent",
    "sugar_grams_per_day",
    "medication_adherence_percent",
    "average_glucose",
]

CATEGORICAL_FEATURES = [
    "gender",
    "physical_activity_level",
    "stress_level",
    "diabetes_medication",
    "diabetes_type",
    "bmi_category",
]

# Features calculated deterministically from the raw inputs, exactly as in
# the project's preprocessing notebook.
DERIVED_FEATURES = ["bmi_category", "average_glucose"]

# 27 fields are requested from the user.  bmi_category and average_glucose
# are derived from them so that the form cannot create internally inconsistent
# records.
BASE_INPUT_FEATURES = [f for f in FEATURE_ORDER if f not in DERIVED_FEATURES]

CONSTANT_FEATURES_REMOVED = ["diabetes_complication_count"]
TARGET_EXCLUDED_FEATURES = [TARGET_COLUMN, *CONSTANT_FEATURES_REMOVED]

GLUCOSE_SOURCE_FEATURES = [
    "fasting_glucose_mg_dl",
    "random_glucose_mg_dl",
    "post_meal_glucose_mg_dl",
    "two_hour_glucose_mg_dl",
]

# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------
# All values below are the verified hold-out results from the project notebook
# and were independently reproduced from the saved joblib pipelines on the
# exact 20% stratified test split (random_state=42).  Do not edit these values
# without re-running that validation.
MODEL_ORDER = [
    "tuned_xgboost_model",
    "tuned_random_forest_model",
    "logistic_regression_model",
    "decision_tree_model",
    "svm_model",
    "knn_model",
]

MODEL_SPECS = {
    "tuned_xgboost_model": {
        "display": "Tuned XGBoost",
        "short": "XGB",
        "family": "Gradient-boosted trees",
        "color": "#00D9FF",
        "rank_pr_auc": 1,
        "test": {
            "accuracy": 0.9099,
            "precision": 0.2356,
            "recall": 1.0000,
            "f1": 0.3814,
            "f2": 0.6065,
            "pr_auc": 0.2933,
            "roc_auc": 0.9576,
        },
        "train": {
            "accuracy": 0.9142,
            "precision": 0.2436,
            "recall": 1.0000,
            "f1": 0.3918,
            "f2": 0.6169,
            "pr_auc": 0.3609,
            "roc_auc": 0.9691,
        },
        "confusion_matrix": [[2730, 279], [0, 86]],
        "notes": (
            "Best hold-out PR-AUC and ROC-AUC among the six saved models. "
            "At the default 0.5 threshold it flags every positive test case "
            "(recall 1.00) at low precision (0.24), which reflects the "
            "extremely imbalanced target."
        ),
    },
    "tuned_random_forest_model": {
        "display": "Tuned Random Forest",
        "short": "RF",
        "family": "Bagged decision trees",
        "color": "#287BFF",
        "rank_pr_auc": 2,
        "test": {
            "accuracy": 0.9176,
            "precision": 0.2211,
            "recall": 0.7791,
            "f1": 0.3445,
            "f2": 0.5178,
            "pr_auc": 0.2505,
            "roc_auc": 0.9503,
        },
        "train": {
            "accuracy": 0.9342,
            "precision": 0.2958,
            "recall": 1.0000,
            "f1": 0.4566,
            "f2": 0.6775,
            "pr_auc": 0.9983,
            "roc_auc": 1.0000,
        },
        "confusion_matrix": [[2773, 236], [19, 67]],
        "notes": (
            "Strong test ROC-AUC but a very large train-to-test PR-AUC gap "
            "(0.9983 to 0.2505), which is a clear overfitting signal."
        ),
    },
    "logistic_regression_model": {
        "display": "Logistic Regression",
        "short": "LR",
        "family": "Linear classifier",
        "color": "#9C7BFF",
        "rank_pr_auc": 3,
        "test": {
            "accuracy": 0.9099,
            "precision": 0.2356,
            "recall": 1.0000,
            "f1": 0.3814,
            "f2": 0.6065,
            "pr_auc": 0.2464,
            "roc_auc": 0.9544,
        },
        "train": {
            "accuracy": 0.9142,
            "precision": 0.2436,
            "recall": 1.0000,
            "f1": 0.3918,
            "f2": 0.6169,
            "pr_auc": 0.3155,
            "roc_auc": 0.9653,
        },
        "confusion_matrix": [[2730, 279], [0, 86]],
        "notes": (
            "Simple, stable linear baseline with a small train-test gap and "
            "full recall at the 0.5 threshold, but limited precision."
        ),
    },
    "decision_tree_model": {
        "display": "Decision Tree",
        "short": "DT",
        "family": "Single decision tree",
        "color": "#FFB547",
        "rank_pr_auc": 4,
        "test": {
            "accuracy": 0.9128,
            "precision": 0.2160,
            "recall": 0.8140,
            "f1": 0.3415,
            "f2": 0.5240,
            "pr_auc": 0.1803,
            "roc_auc": 0.8643,
        },
        "train": {
            "accuracy": 0.9239,
            "precision": 0.2664,
            "recall": 1.0000,
            "f1": 0.4207,
            "f2": 0.6448,
            "pr_auc": 0.2664,
            "roc_auc": 0.9609,
        },
        "confusion_matrix": [[2755, 254], [16, 70]],
        "notes": (
            "Interpretable but weaker hold-out discrimination than the tuned "
            "ensembles; its PR-AUC is 0.1803."
        ),
    },
    "svm_model": {
        "display": "Support Vector Machine (SVM)",
        "short": "SVM",
        "family": "RBF-kernel support vector machine",
        "color": "#FF6B9A",
        "rank_pr_auc": 5,
        "test": {
            "accuracy": 0.9338,
            "precision": 0.2356,
            "recall": 0.6163,
            "f1": 0.3408,
            "f2": 0.4657,
            "pr_auc": 0.1713,
            "roc_auc": 0.8012,
        },
        "train": {
            "accuracy": 0.9629,
            "precision": 0.4270,
            "recall": 1.0000,
            "f1": 0.5984,
            "f2": 0.7884,
            "pr_auc": 0.8606,
            "roc_auc": 0.9986,
        },
        "confusion_matrix": [[2837, 172], [33, 53]],
        "notes": (
            "High training scores collapse on the hold-out set (PR-AUC gap "
            "0.6893), indicating overfitting despite respectable accuracy."
        ),
    },
    "knn_model": {
        "display": "K-Nearest Neighbors (KNN)",
        "short": "KNN",
        "family": "Distance-weighted nearest neighbours",
        "color": "#6EE7B7",
        "rank_pr_auc": 6,
        "test": {
            "accuracy": 0.9263,
            "precision": 0.1223,
            "recall": 0.2674,
            "f1": 0.1679,
            "f2": 0.2162,
            "pr_auc": 0.0668,
            "roc_auc": 0.6723,
        },
        "train": {
            "accuracy": 1.0000,
            "precision": 1.0000,
            "recall": 1.0000,
            "f1": 1.0000,
            "f2": 1.0000,
            "pr_auc": 1.0000,
            "roc_auc": 1.0000,
        },
        "confusion_matrix": [[2844, 165], [63, 23]],
        "notes": (
            "Memorises the training set (PR-AUC 1.0000) and generalises "
            "poorly (test PR-AUC 0.0668, gap 0.9332)."
        ),
    },
}

# Remove the intentionally empty slots once the catalogue is complete.
MODEL_SPECS = {k: v for k, v in MODEL_SPECS.items() if v}

DEFAULT_MODEL_KEY = "tuned_xgboost_model"

# ---------------------------------------------------------------------------
# Dataset facts (verified from the preprocessed CSV)
# ---------------------------------------------------------------------------
DATASET_STATS = {
    "raw_rows": 20000,
    "rows": 15475,
    "features": 29,
    "numeric_features": 23,
    "categorical_features": 6,
    "positive_rows": 428,
    "negative_rows": 15047,
    "positive_rate": 428 / 15475,
    "negative_rate": 15047 / 15475,
    "missing_values": 0,
    "duplicate_rows": 0,
    "train_rows": 12380,
    "test_rows": 3095,
    "test_positive_rows": 86,
    "test_negative_rows": 3009,
    "constant_features_removed": 1,
}

CLASS_BALANCE_VERDICT = (
    "Severe class imbalance: insulin use is recorded for only 2.77% of rows. "
    "Accuracy is therefore a misleading headline metric; PR-AUC, precision, "
    "recall, F1/F2 and the confusion matrix should guide interpretation."
)

# ---------------------------------------------------------------------------
# Form field metadata.  Defaults are observed dataset medians/modes, not
# invented values.  Ranges are the observed dataset ranges; the UI states this.
# ---------------------------------------------------------------------------
FIELD_GROUPS = [
    {
        "key": "patient",
        "title": "Patient profile",
        "caption": "Demographic baseline used by every saved pipeline.",
        "fields": ["age", "gender"],
    },
    {
        "key": "body",
        "title": "Body composition",
        "caption": "Anthropometric measurements. BMI category is derived automatically.",
        "fields": ["weight_kg", "bmi", "body_fat_percentage"],
    },
    {
        "key": "glycemic",
        "title": "Glucose & glycemic indicators",
        "caption": "Laboratory panel. Average glucose is computed from the four glucose measurements.",
        "fields": [
            "fasting_glucose_mg_dl",
            "random_glucose_mg_dl",
            "post_meal_glucose_mg_dl",
            "two_hour_glucose_mg_dl",
            "hba1c_percent",
            "fasting_insulin_uIU_ml",
            "c_peptide_ng_ml",
            "insulin_resistance_index",
        ],
    },
    {
        "key": "lifestyle",
        "title": "Lifestyle & physical activity",
        "caption": "Self-reported activity, sleep, stress and nutrition variables.",
        "fields": [
            "physical_activity_level",
            "exercise_days_per_week",
            "daily_steps",
            "sleep_hours",
            "stress_level",
            "diet_quality_score",
            "daily_calorie_intake",
            "carbohydrate_percent",
            "sugar_grams_per_day",
        ],
    },
    {
        "key": "clinical",
        "title": "Clinical context",
        "caption": "Cardiometabolic and renal context recorded in the dataset.",
        "fields": [
            "heart_rate",
            "urine_albumin_creatinine_ratio",
            "diabetes_type",
        ],
    },
    {
        "key": "medication",
        "title": "Medication context",
        "caption": "Treatment variables. The model gives this group substantial weight.",
        "fields": ["diabetes_medication", "medication_adherence_percent"],
    },
]

NUMERIC_FIELD_META = {
    "age": {
        "label": "Age", "unit": "years", "min": 18, "max": 90, "step": 1,
        "default": 49, "decimals": 0, "group": "patient",
        "help": "Age at assessment. Observed dataset range: 18–90 years.",
    },
    "weight_kg": {
        "label": "Weight", "unit": "kg", "min": 36.7, "max": 121.1, "step": 0.1,
        "default": 77.7, "decimals": 1, "group": "body",
        "help": "Body weight in kilograms.",
    },
    "bmi": {
        "label": "Body mass index", "unit": "kg/m²", "min": 12.55, "max": 43.46,
        "step": 0.01, "default": 27.17, "decimals": 2, "group": "body",
        "help": "BMI. The BMI category feature is derived from this value.",
    },
    "body_fat_percentage": {
        "label": "Body fat", "unit": "%", "min": 6.5, "max": 48.2, "step": 0.1,
        "default": 26.5, "decimals": 1, "group": "body",
        "help": "Estimated body-fat percentage.",
    },
    "fasting_glucose_mg_dl": {
        "label": "Fasting glucose", "unit": "mg/dL", "min": 60.0, "max": 164.4,
        "step": 0.1, "default": 101.8, "decimals": 1, "group": "glycemic",
        "help": "Fasting plasma glucose.",
    },
    "random_glucose_mg_dl": {
        "label": "Random glucose", "unit": "mg/dL", "min": 60.0, "max": 224.7,
        "step": 0.1, "default": 131.4, "decimals": 1, "group": "glycemic",
        "help": "Random (non-fasting) plasma glucose.",
    },
    "post_meal_glucose_mg_dl": {
        "label": "Post-meal glucose", "unit": "mg/dL", "min": 70.0, "max": 265.7,
        "step": 0.1, "default": 150.1, "decimals": 1, "group": "glycemic",
        "help": "Post-prandial glucose measurement.",
    },
    "two_hour_glucose_mg_dl": {
        "label": "2-hour glucose", "unit": "mg/dL", "min": 70.0, "max": 278.2,
        "step": 0.1, "default": 152.2, "decimals": 1, "group": "glycemic",
        "help": "Two-hour glucose value, typically from an oral glucose test.",
    },
    "hba1c_percent": {
        "label": "HbA1c", "unit": "%", "min": 4.00, "max": 5.79, "step": 0.01,
        "default": 4.70, "decimals": 2, "group": "glycemic",
        "help": "Glycated haemoglobin. Observed dataset range: 4.00–5.79%.",
    },
    "fasting_insulin_uIU_ml": {
        "label": "Fasting insulin", "unit": "µIU/mL", "min": 1.0, "max": 30.4,
        "step": 0.01, "default": 14.58, "decimals": 2, "group": "glycemic",
        "help": "Fasting serum insulin concentration.",
    },
    "c_peptide_ng_ml": {
        "label": "C-peptide", "unit": "ng/mL", "min": 0.30, "max": 4.27,
        "step": 0.01, "default": 2.28, "decimals": 2, "group": "glycemic",
        "help": "C-peptide, a marker of endogenous insulin secretion.",
    },
    "insulin_resistance_index": {
        "label": "Insulin resistance index", "unit": "index", "min": 0.15,
        "max": 10.05, "step": 0.01, "default": 3.36, "decimals": 2,
        "group": "glycemic", "help": "Composite insulin-resistance index.",
    },
    "exercise_days_per_week": {
        "label": "Exercise days", "unit": "days/week", "min": 0, "max": 5,
        "step": 1, "default": 1, "decimals": 0, "group": "lifestyle",
        "help": "Self-reported exercise days per week.",
    },
    "daily_steps": {
        "label": "Daily steps", "unit": "steps/day", "min": 500, "max": 16219,
        "step": 100, "default": 6769, "decimals": 0, "group": "lifestyle",
        "help": "Average daily step count.",
    },
    "sleep_hours": {
        "label": "Sleep", "unit": "hours/night", "min": 3.9, "max": 10.2,
        "step": 0.1, "default": 7.0, "decimals": 1, "group": "lifestyle",
        "help": "Typical nightly sleep duration.",
    },
    "diet_quality_score": {
        "label": "Diet quality", "unit": "score", "min": 19.0, "max": 98.1,
        "step": 0.1, "default": 58.8, "decimals": 1, "group": "lifestyle",
        "help": "Higher values indicate better diet quality in this dataset.",
    },
    "daily_calorie_intake": {
        "label": "Daily calories", "unit": "kcal/day", "min": 1000, "max": 3455,
        "step": 10, "default": 2158, "decimals": 0, "group": "lifestyle",
        "help": "Average daily energy intake.",
    },
    "carbohydrate_percent": {
        "label": "Carbohydrate share", "unit": "% of energy", "min": 23.5,
        "max": 75.0, "step": 0.1, "default": 50.0, "decimals": 1,
        "group": "lifestyle", "help": "Percentage of daily energy from carbohydrates.",
    },
    "sugar_grams_per_day": {
        "label": "Added sugar", "unit": "g/day", "min": 18.7, "max": 196.8,
        "step": 0.1, "default": 105.8, "decimals": 1, "group": "lifestyle",
        "help": "Daily sugar intake in grams.",
    },
    "heart_rate": {
        "label": "Heart rate", "unit": "bpm", "min": 49, "max": 105, "step": 1,
        "default": 77, "decimals": 0, "group": "clinical",
        "help": "Resting heart rate.",
    },
    "urine_albumin_creatinine_ratio": {
        "label": "Urine albumin/creatinine", "unit": "mg/g", "min": 0.6, "max": 82.1,
        "step": 0.1, "default": 21.0, "decimals": 1, "group": "clinical",
        "help": "Urine albumin-to-creatinine ratio.",
    },
    "medication_adherence_percent": {
        "label": "Medication adherence", "unit": "%", "min": 28.0, "max": 100.0,
        "step": 0.1, "default": 74.9, "decimals": 1, "group": "medication",
        "help": "Self-reported adherence to the recorded medication plan.",
    },
}

CATEGORICAL_FIELD_META = {
    "gender": {
        "label": "Gender",
        "options": ["Female", "Male", "Non-Bi"],
        "default": "Female",
        "group": "patient",
        "help": "Recorded gender category. 'Non-Bi' is the exact dataset label.",
    },
    "physical_activity_level": {
        "label": "Physical activity level",
        "options": [
            "Sedentary",
            "Lightly Active",
            "Moderately Active",
            "Very Active",
            "Extremely Active",
        ],
        "default": "Lightly Active",
        "group": "lifestyle",
        "help": "Self-reported habitual activity category.",
    },
    "stress_level": {
        "label": "Stress level",
        "options": ["Low", "Moderate", "High", "Very High"],
        "default": "Moderate",
        "group": "lifestyle",
        "help": "Self-reported stress category.",
    },
    "diabetes_medication": {
        "label": "Diabetes medication",
        "options": ["No", "Yes"],
        "default": "No",
        "group": "medication",
        "help": (
            "Whether diabetes medication is recorded. In this dataset this "
            "variable has a very strong association with insulin use."
        ),
    },
    "diabetes_type": {
        "label": "Diabetes type",
        "options": [
            "No Diabetes",
            "Type 1",
            "Type 2",
            "Gestational Diabetes",
            "Other Diabetes",
        ],
        "default": "No Diabetes",
        "group": "clinical",
        "help": "Recorded diabetes classification.",
    },
}

FIELD_META = {**NUMERIC_FIELD_META, **CATEGORICAL_FIELD_META}

FIELD_LABELS = {name: meta["label"] for name, meta in FIELD_META.items()}
FIELD_LABELS.update({
    "bmi_category": "BMI category (derived)",
    "average_glucose": "Average glucose (derived)",
})

# Short, plain-language descriptions used in review panels and insights.
FIELD_SHORT = {
    "age": "Age",
    "gender": "Gender",
    "weight_kg": "Weight",
    "bmi": "BMI",
    "body_fat_percentage": "Body fat",
    "fasting_glucose_mg_dl": "Fasting glucose",
    "random_glucose_mg_dl": "Random glucose",
    "post_meal_glucose_mg_dl": "Post-meal glucose",
    "two_hour_glucose_mg_dl": "2-hour glucose",
    "hba1c_percent": "HbA1c",
    "fasting_insulin_uIU_ml": "Fasting insulin",
    "c_peptide_ng_ml": "C-peptide",
    "insulin_resistance_index": "Insulin resistance",
    "heart_rate": "Heart rate",
    "urine_albumin_creatinine_ratio": "Urine ACR",
    "physical_activity_level": "Activity level",
    "exercise_days_per_week": "Exercise days",
    "daily_steps": "Daily steps",
    "sleep_hours": "Sleep",
    "stress_level": "Stress",
    "diet_quality_score": "Diet quality",
    "daily_calorie_intake": "Daily calories",
    "carbohydrate_percent": "Carbohydrate share",
    "sugar_grams_per_day": "Sugar intake",
    "diabetes_medication": "Diabetes medication",
    "medication_adherence_percent": "Adherence",
    "diabetes_type": "Diabetes type",
    "bmi_category": "BMI category",
    "average_glucose": "Average glucose",
}

# Example profiles are real rows from the preprocessed dataset.  They are
# provided only as UI demonstrations, never as real patients.
EXAMPLE_PROFILES = {
    "positive": {
        "label": "Dataset sample · insulin-use positive",
        "values": {
            "age": 57, "gender": "Male", "weight_kg": 86.8, "bmi": 29.96,
            "body_fat_percentage": 22.0, "fasting_glucose_mg_dl": 120.2,
            "random_glucose_mg_dl": 112.9, "post_meal_glucose_mg_dl": 114.6,
            "two_hour_glucose_mg_dl": 171.7, "hba1c_percent": 4.93,
            "fasting_insulin_uIU_ml": 14.86, "c_peptide_ng_ml": 1.61,
            "insulin_resistance_index": 4.41, "heart_rate": 73,
            "urine_albumin_creatinine_ratio": 37.2,
            "physical_activity_level": "Very Active",
            "exercise_days_per_week": 4, "daily_steps": 12703,
            "sleep_hours": 7.0, "stress_level": "Very High",
            "diet_quality_score": 78.1, "daily_calorie_intake": 2119,
            "carbohydrate_percent": 51.4, "sugar_grams_per_day": 115.8,
            "diabetes_medication": "Yes",
            "medication_adherence_percent": 74.9,
            "diabetes_type": "No Diabetes",
        },
    },
    "negative": {
        "label": "Dataset sample · insulin-use negative",
        "values": {
            "age": 31, "gender": "Male", "weight_kg": 73.9, "bmi": 27.95,
            "body_fat_percentage": 24.0, "fasting_glucose_mg_dl": 83.6,
            "random_glucose_mg_dl": 86.7, "post_meal_glucose_mg_dl": 70.2,
            "two_hour_glucose_mg_dl": 126.6, "hba1c_percent": 4.87,
            "fasting_insulin_uIU_ml": 1.0, "c_peptide_ng_ml": 2.34,
            "insulin_resistance_index": 0.21, "heart_rate": 75,
            "urine_albumin_creatinine_ratio": 13.4,
            "physical_activity_level": "Lightly Active",
            "exercise_days_per_week": 1, "daily_steps": 5590,
            "sleep_hours": 6.2, "stress_level": "High",
            "diet_quality_score": 62.4, "daily_calorie_intake": 2947,
            "carbohydrate_percent": 53.6, "sugar_grams_per_day": 169.0,
            "diabetes_medication": "No",
            "medication_adherence_percent": 98.9,
            "diabetes_type": "No Diabetes",
        },
    },
}

DEFAULT_INPUT_VALUES = {
    name: meta["default"] for name, meta in FIELD_META.items()
}

# ---------------------------------------------------------------------------
# Verified feature-analysis values used by the insights engine when the
# precomputed bundle is unavailable.  These are reproduced in
# scripts/build_analytics.py.
# ---------------------------------------------------------------------------
TOP_MUTUAL_INFORMATION = [
    ("diabetes_medication", 0.06316),
    ("fasting_glucose_mg_dl", 0.01501),
    ("insulin_resistance_index", 0.01240),
    ("average_glucose", 0.01178),
    ("two_hour_glucose_mg_dl", 0.00996),
    ("random_glucose_mg_dl", 0.00689),
    ("hba1c_percent", 0.00535),
    ("fasting_insulin_uIU_ml", 0.00486),
]

TOP_TARGET_CORRELATION = [
    ("fasting_glucose_mg_dl", 0.1624),
    ("insulin_resistance_index", 0.1551),
    ("average_glucose", 0.1518),
    ("two_hour_glucose_mg_dl", 0.1313),
    ("hba1c_percent", 0.1101),
    ("fasting_insulin_uIU_ml", 0.1060),
    ("random_glucose_mg_dl", 0.1045),
    ("bmi", 0.0891),
]

HIGH_CORRELATION_PAIRS = [
    ("fasting_insulin_uIU_ml", "insulin_resistance_index", 0.893),
    ("fasting_glucose_mg_dl", "average_glucose", 0.838),
    ("weight_kg", "bmi", 0.809),
    ("two_hour_glucose_mg_dl", "average_glucose", 0.787),
    ("post_meal_glucose_mg_dl", "average_glucose", 0.709),
    ("random_glucose_mg_dl", "average_glucose", 0.708),
    ("daily_calorie_intake", "sugar_grams_per_day", 0.706),
]

# Strong treatment-context association discovered during inspection.
MEDICATION_EFFECT = {
    "no_rows": 13706,
    "no_positive_rows": 0,
    "no_positive_rate": 0.0,
    "yes_rows": 1769,
    "yes_positive_rows": 428,
    "yes_positive_rate": 428 / 1769,
}

METRIC_GLOSSARY = {
    "Accuracy": (
        "Share of all predictions that are correct. With 2.77% positives, a "
        "model that always predicts 'No' already reaches 97.2% accuracy while "
        "missing every positive case."
    ),
    "Precision": (
        "Of the patients the model flags as positive, the share who truly are "
        "positive. Low precision means many false alarms."
    ),
    "Recall": (
        "Of the truly positive patients, the share the model finds. High recall "
        "means few missed positives, usually at the cost of more false alarms."
    ),
    "F1": (
        "Harmonic mean of precision and recall. Useful when both false positives "
        "and false negatives matter equally."
    ),
    "F2": (
        "A recall-weighted F-score; it penalises missed positives more heavily "
        "than false alarms."
    ),
    "PR-AUC": (
        "Area under the precision-recall curve. The most informative summary "
        "for this severely imbalanced target, because it focuses on positive-case "
        "performance."
    ),
    "ROC-AUC": (
        "Probability that a random positive is ranked above a random negative. "
        "Useful for ranking, but can look optimistic under severe imbalance."
    ),
    "Balanced accuracy": (
        "Average of sensitivity and specificity. Less misleading than plain "
        "accuracy when classes are imbalanced."
    ),
}
