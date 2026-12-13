"""Input validation and the deterministic derived-feature rules."""

from __future__ import annotations

import math
from typing import Any, Mapping

from utils.config import (
    BASE_INPUT_FEATURES,
    CATEGORICAL_FIELD_META,
    GLUCOSE_SOURCE_FEATURES,
    NUMERIC_FIELD_META,
)


class ValidationError(ValueError):
    """Raised when patient inputs cannot be converted into a valid model row."""


def compute_bmi_category(value: float) -> str:
    """Reproduce the exact rule used by the project's EDA/preprocessing notebook."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if value < 18.5:
        return "Underweight"
    if value < 25:
        return "Normal"
    if value < 30:
        return "Overweight"
    return "Obese"


def compute_average_glucose(values: Mapping[str, float]) -> float:
    """Mean of the four glucose measurements, exactly as in preprocessing."""
    measured = [float(values[name]) for name in GLUCOSE_SOURCE_FEATURES]
    return float(sum(measured) / len(measured))


def derived_features(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return the two derived columns required by the saved pipelines."""
    return {
        "bmi_category": compute_bmi_category(float(values["bmi"])),
        "average_glucose": compute_average_glucose(values),
    }


def validate_inputs(values: Mapping[str, Any]) -> list[str]:
    """Validate the 27 user-facing inputs.

    The Streamlit widgets constrain most values, but this function is the
    authoritative guard used by the prediction service and the test suite.
    """
    errors: list[str] = []

    for name in BASE_INPUT_FEATURES:
        if name not in values:
            errors.append(f"Missing required field: {name}.")
            continue
        value = values[name]

        if name in NUMERIC_FIELD_META:
            meta = NUMERIC_FIELD_META[name]
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"{meta['label']} must be numeric.")
                continue
            if not math.isfinite(number):
                errors.append(f"{meta['label']} must be a finite number.")
                continue
            if number < float(meta["min"]) or number > float(meta["max"]):
                errors.append(
                    f"{meta['label']} must be between {meta['min']} and "
                    f"{meta['max']} {meta.get('unit', '')}.".strip()
                )
        elif name in CATEGORICAL_FIELD_META:
            meta = CATEGORICAL_FIELD_META[name]
            if value not in meta["options"]:
                errors.append(
                    f"{meta['label']} must be one of: {', '.join(meta['options'])}."
                )

    return errors


def validate_or_raise(values: Mapping[str, Any]) -> None:
    errors = validate_inputs(values)
    if errors:
        raise ValidationError(" ".join(errors))


def normalise_inputs(values: Mapping[str, Any]) -> dict[str, Any]:
    """Cast numeric inputs to float/int and keep categorical labels untouched."""
    clean: dict[str, Any] = {}
    for name in BASE_INPUT_FEATURES:
        if name in NUMERIC_FIELD_META:
            meta = NUMERIC_FIELD_META[name]
            number = float(values[name])
            clean[name] = int(round(number)) if meta["decimals"] == 0 else number
        else:
            clean[name] = str(values[name])
    return clean


def build_patient_record(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate inputs, normalise them, and add derived model features."""
    validate_or_raise(values)
    record = normalise_inputs(values)
    record.update(derived_features(record))
    return record


def is_outside_observed_range(name: str, value: Any) -> bool:
    meta = NUMERIC_FIELD_META.get(name)
    if not meta:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return number < float(meta["min"]) or number > float(meta["max"])
