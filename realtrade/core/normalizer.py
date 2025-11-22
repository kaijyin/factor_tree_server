"""截面标准化工具"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class CrossSectionNormalizer:
    """截面标准化器，支持rank和zscore标准化"""

    @staticmethod
    def normalize_factors(
        factor_matrix: np.ndarray, method: str = "rank"
    ) -> np.ndarray:
        """
        对因子进行截面标准化

        Args:
            factor_matrix: 因子矩阵，shape (n_factors, n_symbols)
            method: 标准化方法，"rank" 或 "zscore"，默认为 "rank"

        Returns:
            normalized_factors: 标准化后的因子，shape (n_factors, n_symbols)
        """
        if method not in ["rank", "zscore"]:
            logger.warning(f"不支持的标准化方法: {method}，将使用默认的 rank 方法")
            method = "rank"

        n_factors, n_symbols = factor_matrix.shape
        normalized = np.zeros_like(factor_matrix)

        for i in range(n_factors):
            factor_values = factor_matrix[i, :]
            if method == "rank":
                normalized[i, :] = CrossSectionNormalizer._rank_normalize(factor_values)
            elif method == "zscore":
                normalized[i, :] = CrossSectionNormalizer._zscore_normalize(
                    factor_values
                )

        return normalized

    @staticmethod
    def _rank_normalize(values: np.ndarray) -> np.ndarray:
        """
        对单个因子进行rank标准化

        Args:
            values: 因子值，shape (n_symbols,)

        Returns:
            normalized: rank标准化后的值，范围 [-1, 1]
        """
        # 处理NaN
        nan_mask = np.isnan(values)
        valid_values = values[~nan_mask]

        if len(valid_values) == 0:
            return values  # 全是NaN，直接返回

        # 计算rank
        ranks = np.argsort(np.argsort(valid_values))  # 0 到 n-1
        n_valid = len(valid_values)

        # 标准化到 [-1, 1]
        normalized_ranks = (
            2.0 * ranks / (n_valid - 1) - 1.0 if n_valid > 1 else np.zeros_like(ranks)
        )

        # 填回原数组
        result = np.zeros_like(values)
        result[~nan_mask] = normalized_ranks
        result[nan_mask] = 0.0  # NaN填充为0

        return result

    @staticmethod
    def _zscore_normalize(values: np.ndarray) -> np.ndarray:
        """
        对单个因子进行zscore标准化

        Args:
            values: 因子值，shape (n_symbols,)

        Returns:
            normalized: zscore标准化后的值
        """
        # 处理NaN
        nan_mask = np.isnan(values)
        valid_values = values[~nan_mask]

        if len(valid_values) == 0:
            return values  # 全是NaN，直接返回

        # 计算均值和标准差
        mean_val = np.mean(valid_values)
        std_val = np.std(valid_values)

        # 避免除以0
        if std_val < 1e-10:
            result = np.zeros_like(values)
            result[nan_mask] = 0.0
            return result

        # zscore标准化
        normalized_values = (valid_values - mean_val) / std_val

        # 填回原数组
        result = np.zeros_like(values)
        result[~nan_mask] = normalized_values
        result[nan_mask] = 0.0  # NaN填充为0

        return result

    @staticmethod
    def normalize_returns(returns: np.ndarray, method: str = "rank") -> np.ndarray:
        """
        对收益率进行截面标准化

        Args:
            returns: 收益率，shape (n_symbols,)
            method: 标准化方法，"rank" 或 "zscore"，默认为 "rank"

        Returns:
            normalized_returns: 标准化后的收益率
        """
        if method == "zscore":
            return CrossSectionNormalizer._zscore_normalize(returns)
        else:
            return CrossSectionNormalizer._rank_normalize(returns)
