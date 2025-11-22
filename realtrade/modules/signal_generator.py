"""信号生成器"""

import logging
from typing import List
import numpy as np

from ..predictor.base import IPredictor

logger = logging.getLogger(__name__)


class SignalGenerator:
    """
    信号生成器（使用预测器接口）

    使用预测模型生成交易信号（预测收益率）。
    """

    def __init__(
        self, predictor: IPredictor, factor_expressions: List[str], symbols: List[str]
    ):
        """
        初始化

        Args:
            predictor: 预测器接口
            factor_expressions: 因子表达式列表
            symbols: symbol列表
        """
        self.predictor = predictor
        self.factor_expressions = factor_expressions
        self.symbols = symbols

        # 获取模型信息
        model_info = predictor.get_model_info()
        logger.info(f"信号生成器初始化: {model_info}")

    def generate_signals(self, normalized_factors: np.ndarray) -> np.ndarray:
        """
        生成信号（预测收益率）

        Args:
            normalized_factors: 标准化后的因子，shape (n_factors, n_symbols)

        Returns:
            predictions: 预测收益率，shape (n_symbols,)
        """
        try:
            predictions = self.predictor.predict(
                normalized_factors, self.factor_expressions, self.symbols
            )

            # 统计预测结果
            valid_count = np.sum(~np.isnan(predictions))
            logger.debug(
                f"信号生成完成: 有效预测 {valid_count}/{len(predictions)}, "
                f"范围 [{np.nanmin(predictions):.6f}, {np.nanmax(predictions):.6f}]"
            )

            return predictions

        except Exception as e:
            logger.error(f"信号生成失败: {e}", exc_info=True)
            return np.full(len(self.symbols), np.nan)

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return self.predictor.get_model_info()
