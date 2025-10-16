from __future__ import annotations

from typing import Dict, List, Tuple, Optional
import logging
import numpy as np

from feature_bt_cs import evaluate_cs_factor
import config

logger = logging.getLogger(__name__)


def evaluate_formula(
    formula: str, max_retries: int = 2, return_vector: bool = False
) -> Dict[str, float] | Tuple[Dict[str, float], Optional[np.ndarray]]:
    """Run backtest to get ic/icir/ls_mean and proxies with retry logic.

    Returns keys: ic, icir, long_short_mean, rankic, rankicir, turnover, stability
    """
    logger.info(f"Evaluating formula: {formula[:100]}...")

    for attempt in range(max_retries):
        try:
            result = evaluate_cs_factor(
                symbols=config.cs_symbols,
                expression=formula,
                reason="LLM-MCTS",
                start_month=config.factor_start_month,
                end_month=config.factor_end_month,
                frequency=config.frequency,
                ret_frequency=config.ret_frequency,
                force_bt=False,
                parallel=False,
            )

            if "error" in result:
                error_msg = result.get("error", "Unknown error")
                logger.warning(
                    f"Evaluation error (attempt {attempt+1}/{max_retries}): {error_msg}"
                )
                if attempt == max_retries - 1:
                    return {
                        k: np.nan
                        for k in [
                            "ic",
                            "icir",
                            "long_short_mean",
                            "rankic",
                            "rankicir",
                            "turnover",
                            "stability",
                        ]
                    }
                continue

            metrics = {
                "ic": float(result.get("ic", np.nan)),
                "icir": float(result.get("icir", np.nan)),
                "long_short_mean": float(result.get("long_short_mean", np.nan)),
                "rankic": float(result.get("rankic", np.nan)),
                "rankicir": float(result.get("rankicir", np.nan)),
                "turnover": float(result.get("turnover", np.nan)),
                "stability": float(result.get("stability", 1.0)),
            }

            logger.info(
                f"Evaluation success - IC: {metrics['ic']:.4f}, "
                f"ICIR: {metrics['icir']:.4f}, "
                f"RankIC: {metrics['rankic']:.4f}"
            )

            # Extract factor vector if requested
            if return_vector:
                factor_vec = result.get("factor_vector", None)
                if factor_vec is not None:
                    factor_vec = np.array(factor_vec, dtype=float).flatten()
                return metrics, factor_vec

            return metrics

        except Exception as e:
            logger.error(
                f"Evaluation exception (attempt {attempt+1}/{max_retries}): {e}"
            )
            if attempt == max_retries - 1:
                nan_metrics = {
                    k: np.nan
                    for k in [
                        "ic",
                        "icir",
                        "long_short_mean",
                        "rankic",
                        "rankicir",
                        "turnover",
                        "stability",
                    ]
                }
                if return_vector:
                    return nan_metrics, None
                return nan_metrics

    nan_metrics = {
        k: np.nan
        for k in [
            "ic",
            "icir",
            "long_short_mean",
            "rankic",
            "rankicir",
            "turnover",
            "stability",
        ]
    }
    if return_vector:
        return nan_metrics, None
    return nan_metrics
