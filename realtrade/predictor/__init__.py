"""预测模型模块"""

from .base import IPredictor
from .lgbm_predictor import LGBMPredictor
from .mlp_predictor import MLPPredictor

__all__ = [
    "IPredictor",
    "LGBMPredictor",
    "MLPPredictor",
]
