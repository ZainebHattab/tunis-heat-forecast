"""Single entry point for features, shared by training, the API and the daily job.

Uses Zaineb's ``src/features.py`` (DP-02) when it exists, else the provisional copy.
Kept free of heavy imports (no matplotlib) so the API image stays small.
"""

from __future__ import annotations

import warnings


def get_feature_builder():
    """Return (make_features, FEATURE_COLUMNS, source_name)."""
    try:
        from src.features import FEATURE_COLUMNS, make_features  # DP-02

        def build(df):
            out = make_features(df)
            X = out[0] if isinstance(out, tuple) else out
            return X[FEATURE_COLUMNS]

        return build, list(FEATURE_COLUMNS), "src.features"
    except ImportError:
        from src.features_provisional import FEATURE_COLUMNS, make_features

        warnings.warn("src/features.py (DP-02) not merged yet: using features_provisional", stacklevel=2)
        return make_features, list(FEATURE_COLUMNS), "src.features_provisional"
