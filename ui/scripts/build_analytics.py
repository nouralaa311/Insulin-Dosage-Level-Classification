"""Build the precomputed analytics bundle used by the Streamlit UI.

Run from anywhere:

    python ui/scripts/build_analytics.py

This script only reads the original dataset and saved model artifacts. It does
not modify, move, copy, or retrain anything outside ``ui/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[1]
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

from services.analytics_service import (  # noqa: E402
    build_analytics_bundle,
    save_analytics_bundle,
)
from services.model_loader import get_model_registry  # noqa: E402


def main() -> int:
    registry = get_model_registry()
    print(f"Discovered {len(registry.available)}/6 compatible saved models.")
    for key in registry.available_keys:
        loaded = registry.available[key]
        print(f"  - {loaded.display}: {loaded.path}")

    if registry.unavailable:
        print("Unavailable models:")
        for key, reason in registry.unavailable.items():
            print(f"  - {key}: {reason}")

    if not registry.available:
        print("No compatible model is available; analytics bundle not built.")
        return 1

    print("Computing curves, feature analysis, permutation importance and SHAP...")
    bundle = build_analytics_bundle(registry=registry)
    path = save_analytics_bundle(bundle)
    print(f"Wrote analytics bundle: {path}")
    print(f"Curves for {len(bundle.get('curves', {}))} models.")
    print(f"SHAP source: {bundle.get('shap_source_model')} "
          f"(error: {bundle.get('shap_error')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
