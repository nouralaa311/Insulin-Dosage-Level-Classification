# Insulin Use Classification — Premium Streamlit Application

A production-quality research interface around the existing **INSULIN USE
CLASSIFICATION** machine-learning project. It loads the project's original six
saved pipelines and performs real binary inference for `insulin_use`
(**Yes / No**).

> **Research and educational use only.** This application does **not** calculate,
> recommend, or prescribe insulin dosage, and it is not a medical device or a
> substitute for professional clinical assessment.

---

## What this application is

- A **binary classifier**: does a patient record resemble the insulin-use class
  (`Yes`) or the non-use class (`No`)?
- Powered by the **original saved artifacts** in
  `ml_models/saved_models/trained_models/`.
- A transparent analytics workspace: verified hold-out metrics, reproduced ROC
  and precision–recall curves, confusion matrices, feature-importance methods,
  and per-patient SHAP explanations for every saved model.

It is **not** an insulin dosage predictor.

---

## Quick start

Run these commands from the **project root** (the folder that contains `data/`,
`ml_models/`, `preprocessing/`, and `ui/`):

```powershell
# 1. Install dependencies
python -m pip install -r ui/requirements.txt

# 2. (Optional, once) build the precomputed analytics bundle
python ui/scripts/build_analytics.py

# 3. Launch the app
streamlit run ui/app.py
```

The app resolves all paths relative to its own location, so it also works when
launched from another working directory:

```powershell
streamlit run "C:\path\to\Insulin Dosage Level Classification\ui\app.py"
```

If `ui/assets/analytics.json` is missing or unreadable, the app falls back to a
live computation of the same bundle on first use (slower, but identical data).

---

## Project structure

```text
ui/
├── app.py                     # entry point, routing, global session defaults
├── requirements.txt
├── README.md
├── assets/
│   ├── analytics.json         # precomputed curves, importances, SHAP, profile
│   ├── hero_image.webp        # compressed derivative of the original artwork
│   └── styles.css             # premium dark design system (CSS variables)
├── components/
│   ├── cards.py               # model cards, insight cards, result card, metric tiles
│   ├── charts.py              # Plotly chart builders (dark clinical theme)
│   ├── forms.py               # 27-input patient form + dataset examples
│   ├── layout.py              # CSS injection, hero, section headers, disclaimers
│   └── sidebar.py             # premium sidebar, navigation, model selector
├── pages/
│   ├── home.py                # AI command center
│   ├── prediction.py          # patient assessment + real inference
│   ├── analytics.py           # leaderboard, curves, matrices, feature signal
│   ├── insights.py            # deterministic evidence-based insights
│   └── about.py               # methodology, artifacts, limitations, glossary
├── services/
│   ├── model_loader.py        # discovery, compatibility shim, validation, cache
│   ├── prediction_service.py  # real inference + per-patient SHAP
│   ├── analytics_service.py   # dataset, split reconstruction, curves, bundle
│   ├── feature_analysis.py    # MI, correlations, tree/permutation importance, SHAP
│   └── insights_engine.py     # evidence-based insight generation
├── utils/
│   ├── config.py              # paths, 29-feature schema, metadata, verified metrics
│   ├── validation.py          # validation + deterministic derived features
│   └── helpers.py             # formatting and asset helpers
├── scripts/
│   └── build_analytics.py     # regenerate assets/analytics.json
└── tests/
    ├── smoke_test.py          # standalone model/prediction/analytics checks
    └── test_app.py            # unittest suite, including Streamlit AppTest
```

The original artwork `ui/AI-Powered Insulin Classification.png` is preserved
unchanged. `assets/hero_image.webp` is a compressed derivative used for the
landing hero.

---

## Saved models and loading

The six artifacts live under:

```text
ml_models/saved_models/trained_models/
├── models/                    # canonical copy used by the loader
│   ├── logistic_regression_model.joblib
│   ├── decision_tree_model.joblib
│   ├── svm_model.joblib
│   ├── knn_model.joblib
│   ├── tuned_xgboost_model.joblib
│   └── tuned_random_forest_model.joblib
└── content/models/            # mirrored Colab export copies (identical behaviour)
```

- Every artifact is a complete `imblearn` pipeline containing
  `preprocessor`, `sampler`, and `model` steps.
- The loader discovers the files recursively, prefers one canonical copy, and
  validates each artifact against the required 29-column schema with a smoke
  prediction before exposing it.
- A model that fails to load or validate is reported as unavailable and is
  **never silently replaced** by another model.
- The artifacts were trained with **scikit-learn 1.6.1**. Newer releases removed
  the private `_RemainderColsList` helper referenced inside the pickles. The
  loader registers a behaviour-compatible stand-in before unpickling, then loads
  the original files unchanged. Nothing is rewritten, retrained, moved, or copied.

---

## Default model

The sidebar defaults to **Tuned XGBoost** (`tuned_xgboost_model.joblib`) because,
on the verified stratified 20% hold-out split (`random_state=42`):

| Model | Test PR-AUC | Test ROC-AUC | PR-AUC gap |
|---|---|---|---|
| Tuned XGBoost | **0.2933** | **0.9576** | 0.0676 |
| Tuned Random Forest | 0.2505 | 0.9503 | 0.7478 |
| Logistic Regression | 0.2464 | 0.9544 | 0.0691 |
| Decision Tree | 0.1803 | 0.8643 | 0.0861 |
| SVM | 0.1713 | 0.8012 | 0.6893 |
| KNN | 0.0668 | 0.6723 | 0.9332 |

Accuracy would select SVM (0.9338), but its PR-AUC is only 0.1713. With a 2.77%
positive rate, PR-AUC and the train→test gap are the appropriate selection
signals, so Tuned XGBoost is the default. The sidebar selector remains fully
functional and controls the actual inference engine.

---

## Feature schema

The saved pipelines expect **29 columns**, in this exact order:

```text
age, gender, weight_kg, bmi, body_fat_percentage, fasting_glucose_mg_dl,
random_glucose_mg_dl, post_meal_glucose_mg_dl, two_hour_glucose_mg_dl,
hba1c_percent, fasting_insulin_uIU_ml, c_peptide_ng_ml,
insulin_resistance_index, heart_rate, urine_albumin_creatinine_ratio,
physical_activity_level, exercise_days_per_week, daily_steps, sleep_hours,
stress_level, diet_quality_score, daily_calorie_intake, carbohydrate_percent,
sugar_grams_per_day, diabetes_medication, medication_adherence_percent,
diabetes_type, bmi_category, average_glucose
```

The form requests the **27 raw inputs** and derives the final two
deterministically with the notebook's exact rules:

- `bmi_category` from `bmi` (`<18.5` Underweight, `<25` Normal, `<30`
  Overweight, otherwise Obese).
- `average_glucose` = mean of the four glucose measurements.

The constant `diabetes_complication_count` column was removed during the
original training and is not part of the model schema. No feature is dropped at
inference time, and no encoder/scaler is independently fitted in the UI.

---

## Pages

1. **Home** — hero artwork, project statistics, class distribution, loaded-model
   grid, three-step workflow, navigation shortcuts.
2. **Patient Assessment** — 27 validated inputs in six logical sections, dataset
   example loaders, real inference with the sidebar-selected pipeline, result
   card, raw score, signed SHAP contributions (all six model families), input-record
   export, active-model metrics and confusion matrix, recent prediction history.
3. **Model Analytics** — interactive leaderboard, ROC/PR curves, confusion
   matrix, train-vs-test comparison, overfitting-gap chart, tree/permutation/
   mutual-information/SHAP feature signals, numeric and categorical
   distributions, correlation heatmap, redundancy table, data-quality summary.
4. **Data Insights** — deterministic, evidence-based insights for dataset,
   models, features, and the latest prediction.
5. **About Project** — objective, dataset facts, workflow, artifact discovery and
   validation report, default-model rationale, feature investigation,
   metric glossary, limitations, technologies.

All charts are interactive Plotly figures built from the project's actual data
and verified evaluation results.

---

## Per-patient explanations

The explanation engine follows the selected artifact's actual architecture; it
never forces a tree explainer onto a non-tree model.

| Saved model | Explainer | SHAP output space |
|---|---|---|
| Tuned XGBoost | `TreeExplainer` (`tree_path_dependent`) | log-odds (raw margin) |
| Tuned Random Forest | `TreeExplainer` (interventional) | probability |
| Decision Tree | `TreeExplainer` (interventional) | probability |
| Logistic Regression | `LinearExplainer` | log-odds (decision function) |
| RBF SVM | `KernelExplainer` (model-agnostic) | probability |
| KNN | `KernelExplainer` (model-agnostic) | probability |

The positive class (`Yes`) is located through each pipeline's `classes_`, not by
position. The background is a deterministic sample of the original preprocessed
rows, transformed by the saved preprocessor; no resampling, SMOTE, or re-fitting
is applied at inference. Explainers and backgrounds are cached per model. Each
explanation is checked for additivity (`base + sum ≈ model output`) before it is
shown, and is withheld if validation fails.

---

## Tests

Run the standalone smoke test:

```powershell
python ui/tests/smoke_test.py
```

Run the unittest suite (includes Streamlit `AppTest` coverage):

```powershell
python -m unittest discover -s ui/tests -p "test_*.py" -v
```

The tests verify model discovery and loading, schema validation, derived
features, real positive/negative inference, model switching, input validation,
analytics-bundle integrity, and Streamlit navigation/model persistence.

---

## Safety and limitations

- Severe class imbalance: 428 positive rows out of 15,475 (2.77%).
- Modest absolute performance: best test PR-AUC is 0.2933; precision at the 0.5
  threshold is about 0.24.
- The dataset appears synthetic/research-oriented; no external clinical
  validation or calibration study exists.
- `diabetes_medication` is extremely strongly associated with the target and
  dominates several models. This may reflect the data-generation process rather
  than a transportable clinical signal.
- The default 0.5 threshold is not a clinically optimised operating point.
- Per-patient SHAP explanations are available for all six saved models through
  model-appropriate explainers; the UI reports the output space and withholds an
  explanation if its additivity check fails.
- The system does not calculate insulin dosage, recommend insulin, diagnose
  diabetes, or replace professional medical assessment.
