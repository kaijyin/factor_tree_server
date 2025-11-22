"""LightGBM预测器实现"""

import os
import json
import logging
from typing import List
import numpy as np

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from .base import IPredictor

logger = logging.getLogger(__name__)


class LGBMPredictor(IPredictor):
    """LightGBM预测器"""

    def __init__(self):
        self.model = None
        self.factor_idx_dict = None
        self.train_symbol_idx_dict = None
        self.n_factors = 0

    def load_model(self, model_path: str, config: dict = None):
        """
        加载LGBM模型

        Args:
            model_path: 模型目录路径（包含model.txt, factor_idx_dict.json, symbol_idx_dict.json）
            config: 额外配置（未使用）
        """
        if lgb is None:
            raise RuntimeError("lightgbm库未安装，请运行: pip install lightgbm")

        # 加载模型
        model_file = os.path.join(model_path, "model.txt")
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"模型文件不存在: {model_file}")

        self.model = lgb.Booster(model_file=model_file)
        self.n_factors = self.model.num_feature()

        # 加载因子索引字典
        factor_idx_file = os.path.join(model_path, "factor_idx_dict.json")
        if not os.path.exists(factor_idx_file):
            raise FileNotFoundError(f"因子索引字典不存在: {factor_idx_file}")

        with open(factor_idx_file, "r") as f:
            self.factor_idx_dict = json.load(f)

        # 加载symbol索引字典
        symbol_idx_file = os.path.join(model_path, "symbol_idx_dict.json")
        if not os.path.exists(symbol_idx_file):
            raise FileNotFoundError(f"Symbol索引字典不存在: {symbol_idx_file}")

        with open(symbol_idx_file, "r") as f:
            self.train_symbol_idx_dict = json.load(f)

        logger.info(
            f"LGBM模型加载成功: {self.n_factors} 个因子, "
            f"{len(self.train_symbol_idx_dict)} 个训练symbol"
        )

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
        if self.model is None:
            raise RuntimeError("模型未加载，请先调用load_model")

        # 验证因子顺序
        for i, expr in enumerate(factor_expressions):
            if self.factor_idx_dict.get(expr) != i:
                raise ValueError(f"因子顺序不匹配: {expr}")

        # 处理symbol顺序差异
        n_symbols = len(symbols)
        train_n_symbols = len(self.train_symbol_idx_dict)

        # 构建训练时symbol顺序的因子矩阵
        factor_matrix_train_order = np.full((self.n_factors, train_n_symbols), np.nan)

        for j, symbol in enumerate(symbols):
            if symbol in self.train_symbol_idx_dict:
                train_idx = self.train_symbol_idx_dict[symbol]
                factor_matrix_train_order[:, train_idx] = normalized_factors[:, j]

        # 重塑并预测
        X = factor_matrix_train_order.T  # (n_symbols_train, n_factors)
        predictions_train = self.model.predict(
            X, num_iteration=self.model.best_iteration
        )

        # 映射回实盘symbol顺序
        predictions_real = np.full(n_symbols, np.nan)
        for j, symbol in enumerate(symbols):
            if symbol in self.train_symbol_idx_dict:
                train_idx = self.train_symbol_idx_dict[symbol]
                predictions_real[j] = predictions_train[train_idx]

        return predictions_real

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return {
            "model_type": "LightGBM",
            "n_factors": self.n_factors,
            "n_train_symbols": (
                len(self.train_symbol_idx_dict) if self.train_symbol_idx_dict else 0
            ),
            "best_iteration": self.model.best_iteration if self.model else None,
        }

    def get_model_type(self) -> str:
        return "LGBM"
