"""工厂类"""

from .market.base import IMarketDataSource
from .market.binance import BinanceMarketDataSource
from .market.okx import OKXMarketDataSource

from .executor.base import IOrderExecutor
from .executor.binance_ws import BinanceWSOrderExecutor
from .executor.okx_ws import OKXWSOrderExecutor

from .predictor.base import IPredictor
from .predictor.lgbm_predictor import LGBMPredictor
from .predictor.mlp_predictor import MLPPredictor


class MarketDataSourceFactory:
    """行情数据源工厂"""

    @staticmethod
    def create(source_type: str, **kwargs) -> IMarketDataSource:
        """
        创建行情数据源

        Args:
            source_type: 数据源类型（"binance"或"okx"）
            **kwargs: 额外参数（如testnet）

        Returns:
            IMarketDataSource实例
        """
        testnet = kwargs.get("testnet", False)

        if source_type.lower() == "binance":
            return BinanceMarketDataSource(testnet=testnet)
        elif source_type.lower() == "okx":
            return OKXMarketDataSource(testnet=testnet)
        else:
            raise ValueError(f"不支持的行情数据源: {source_type}")


class OrderExecutorFactory:
    """订单执行器工厂"""

    @staticmethod
    def create(executor_type: str, **kwargs) -> IOrderExecutor:
        """
        创建订单执行器

        Args:
            executor_type: 执行器类型（"binance"、"okx"、"binance_ws"、"okx_ws"）
            **kwargs: 额外参数（如testnet, use_websocket）

        Returns:
            IOrderExecutor实例
        """
        testnet = kwargs.get("testnet", False)

        if executor_type.lower() == "binance":
            return BinanceWSOrderExecutor(testnet=testnet)
        elif executor_type.lower() == "okx":
            return OKXWSOrderExecutor(testnet=testnet)
        elif executor_type.lower() == "binance_ws":
            return BinanceWSOrderExecutor(testnet=testnet)
        elif executor_type.lower() == "okx_ws":
            return OKXWSOrderExecutor(testnet=testnet)
        else:
            raise ValueError(f"不支持的订单执行器: {executor_type}")


class PredictorFactory:
    """预测器工厂"""

    @staticmethod
    def create(model_type: str) -> IPredictor:
        """
        创建预测器

        Args:
            model_type: 模型类型（"lgbm"或"mlp"）

        Returns:
            IPredictor实例
        """
        if model_type.lower() == "lgbm":
            return LGBMPredictor()
        elif model_type.lower() == "mlp":
            return MLPPredictor()
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
