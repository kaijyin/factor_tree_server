"""MLP预测器实现"""

import os
import json
import logging
from typing import List
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from .base import IPredictor

logger = logging.getLogger(__name__)


class SimpleMLP(nn.Module):
    """
    MLP 模型（支持多层堆叠）

    注意：这个类需要与训练时的模型结构完全一致
    """

    def __init__(
        self,
        n_factors: int = 10,
        hidden_dim: int = None,
        n_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.n_factors = n_factors
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        if hidden_dim is None:
            # 最简单：直接线性映射
            self.model = nn.Linear(n_factors, 1)
        else:
            # 多层 MLP
            layers = []

            # 第一层：n_factors → hidden_dim
            layers.append(nn.Linear(n_factors, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            # 中间层：hidden_dim → hidden_dim (重复 n_layers-1 次)
            for _ in range(n_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

            # 输出层：hidden_dim → 1
            layers.append(nn.Linear(hidden_dim, 1))

            self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入因子数据，shape (batch_size, n_factors, n_vars)

        Returns:
            predictions: shape (batch_size, n_vars)
        """
        # 输入: (batch, n_factors, n_vars)
        batch_size, n_factors, n_vars = x.shape

        # 转置: (batch, n_vars, n_factors)
        x = x.transpose(1, 2)

        # 对每个标的独立预测: (batch, n_vars, 1)
        predictions = self.model(x)

        # 压缩最后一维: (batch, n_vars)
        predictions = predictions.squeeze(-1)

        return predictions


class MLPPredictor(IPredictor):
    """MLP神经网络预测器"""

    def __init__(self):
        self.model = None
        self.device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.factor_idx_dict = None
        self.train_symbol_idx_dict = None
        self.n_factors = 0

    def load_model(self, model_path: str, config: dict = None):
        """
        加载MLP模型

        Args:
            model_path: 模型目录路径（包含model.pth, factor_idx_dict.json, symbol_idx_dict.json）
            config: 模型配置（hidden_dim, n_layers等）
        """
        if torch is None:
            raise RuntimeError("pytorch库未安装，请运行: pip install torch")

        # 加载配置
        config = config or {}
        hidden_dim = config.get("hidden_dim", None)
        n_layers = config.get("n_layers", 1)
        dropout = config.get("dropout", 0.0)

        # 加载因子和symbol字典
        factor_idx_file = os.path.join(model_path, "factor_idx_dict.json")
        if not os.path.exists(factor_idx_file):
            raise FileNotFoundError(f"因子索引字典不存在: {factor_idx_file}")

        with open(factor_idx_file, "r") as f:
            self.factor_idx_dict = json.load(f)

        symbol_idx_file = os.path.join(model_path, "symbol_idx_dict.json")
        if not os.path.exists(symbol_idx_file):
            raise FileNotFoundError(f"Symbol索引字典不存在: {symbol_idx_file}")

        with open(symbol_idx_file, "r") as f:
            self.train_symbol_idx_dict = json.load(f)

        self.n_factors = len(self.factor_idx_dict)

        # 创建模型结构（需要与训练时一致）
        self.model = SimpleMLP(
            n_factors=self.n_factors,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout,
        )

        # 加载权重
        model_file = os.path.join(model_path, "model.pth")
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"模型文件不存在: {model_file}")

        self.model.load_state_dict(torch.load(model_file, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        logger.info(
            f"MLP模型加载成功: {self.n_factors} 个因子, "
            f"{len(self.train_symbol_idx_dict)} 个训练symbol, "
            f"设备: {self.device}"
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

        # 转换为torch tensor
        # MLP输入: (1, n_factors, n_symbols_train)
        X = torch.FloatTensor(factor_matrix_train_order).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            predictions_train = self.model(X).cpu().numpy()[0]  # (n_symbols_train,)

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
            "model_type": "MLP",
            "n_factors": self.n_factors,
            "n_train_symbols": (
                len(self.train_symbol_idx_dict) if self.train_symbol_idx_dict else 0
            ),
            "device": self.device,
            "parameters": (
                sum(p.numel() for p in self.model.parameters()) if self.model else 0
            ),
        }

    def get_model_type(self) -> str:
        return "MLP"
