from __future__ import annotations

from typing import Dict
import numpy as np


def aggregate_score(metrics: Dict[str, float]) -> float:
    """Equal-weight aggregation over ic, icir, long_short_mean, diversity.

    diversity should be provided by caller; if missing, treat as 1.0 (no prior alphas).
    """
    ic = metrics.get("ic", np.nan)
    icir = metrics.get("icir", np.nan)
    ls = metrics.get("long_short_mean", np.nan)
    div = metrics.get("diversity", 1.0)
    arr = np.array([ic, icir, ls, div], dtype=float)
    if np.any(np.isnan(arr)):
        # if any missing, be conservative
        arr = np.nan_to_num(arr, nan=0.0)
    return float(arr.mean())
