"""Factor quality evaluation utilities."""

import numpy as np


def is_quality_factor(sharpe: float, threshold: float = 1.5) -> bool:
    """
    Check if a factor is quality based on sharpe threshold.

    Args:
        sharpe: Sharpe ratio of the factor
        threshold: Minimum |sharpe| threshold for quality factors

    Returns:
        True if |sharpe| > threshold, False otherwise
    """
    if np.isnan(sharpe):
        return False
    return abs(sharpe) > threshold
