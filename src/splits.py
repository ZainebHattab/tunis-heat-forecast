"""Walk-forward splits (DP-04, decision D4): expanding window, 1-year test blocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

LAST_TEST_YEAR = 2025  # 2026 is kept for the final check


def walk_forward_splits(daily_df, n_test_years=3, last_test_year=LAST_TEST_YEAR):
    """Yield (train, test) row positions of daily_df, oldest fold first."""
    years = pd.to_datetime(daily_df["date"]).dt.year.to_numpy()
    for year in range(last_test_year - n_test_years + 1, last_test_year + 1):
        train = np.flatnonzero(years < year)
        test = np.flatnonzero(years == year)
        if len(train) == 0 or len(test) == 0:
            raise ValueError(f"No training or test rows for test year {year}")
        yield train, test