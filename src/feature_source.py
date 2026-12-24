"""Single entry point for features, shared by training, the API and the daily job.

Wraps src/features.py (DP-02). Kept free of heavy imports (no matplotlib) so the API image
stays small.
"""

from __future__ import annotations

from src.features import FEATURE_COLUMNS, make_features


def get_feature_builder():
    """Return (make_features, FEATURE_COLUMNS, source_name)."""
    return make_features, list(FEATURE_COLUMNS), "src.features"
