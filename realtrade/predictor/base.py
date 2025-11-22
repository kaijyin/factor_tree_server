"""预测模型抽象接口"""

from abc import ABC, abstractmethod
from typing import List, Dict
import numpy as np


class IPredictor(ABC):
    """预测模型抽象接口"""

    @abstractmethod
    def load_model(self, model_path: str, config: dict = None):
        """
        加载模型

        Args:
            model_path: 模型路径（文件或目录）
            config: 额外配置
        """
        pass

    @abstractmethod
    def predict(
        self,
        normalized_factors: np.ndarray,
        factor_expressions: List[str],
        symbols: List[str],
    ) -> np.ndarray:
        """
        预测收益率

        Args:
            normalized_factors: 标准化后的因子值，shape (n_factors, n_symbols)
            factor_expressions: 因子表达式列表（用于验证顺序）
            symbols: symbol列表（用于处理顺序差异）

        Returns:
            predictions: shape (n_symbols,)
        """
        pass

    @abstractmethod
    def get_model_info(self) -> dict:
        """
        获取模型信息

        Returns:
            包含模型类型、参数等信息的字典
        """
        pass

    @abstractmethod
    def get_model_type(self) -> str:
        """
        获取模型类型

        Returns:
            模型类型（如 "LGBM", "MLP"）
        """
        pass
