"""Binance订单执行器实现"""

import logging
from typing import Dict
from datetime import datetime

try:
    from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
        DerivativesTradingUsdsFutures,
        ConfigurationRestAPI,
        DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
    )

    # 如果没有TESTNET_URL，使用默认值
    try:
        from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
            DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL,
        )
    except ImportError:
        DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL = (
            "https://testnet.binancefuture.com"
        )
except ImportError:
    DerivativesTradingUsdsFutures = None
    ConfigurationRestAPI = None
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL = None
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL = None

from .base import IOrderExecutor
from ..core.data_types import Order, OrderSide, OrderType, OrderStatus

logger = logging.getLogger(__name__)


class BinanceOrderExecutor(IOrderExecutor):
    """Binance永续合约订单执行器"""

    def __init__(self, testnet: bool = False):
        """
        初始化

        Args:
            testnet: 是否使用测试网
        """
        self.testnet = testnet
        self.client = None

    async def initialize(self, api_key: str, api_secret: str, **kwargs):
        """初始化"""
        if DerivativesTradingUsdsFutures is None:
            raise RuntimeError(
                "binance-sdk-derivatives-trading-usds-futures库未安装，"
                "请运行: pip install binance-sdk-derivatives-trading-usds-futures"
            )

        # 配置REST API
        base_url = (
            DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL
            if self.testnet
            else DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL
        )

        config_rest_api = ConfigurationRestAPI(
            api_key=api_key,
            api_secret=api_secret,
            base_path=base_url,
        )

        self.client = DerivativesTradingUsdsFutures(config_rest_api=config_rest_api)
        logger.info(f"Binance交易执行器已初始化 ({self.get_executor_name()})")

    async def place_order(self, order: Order) -> Order:
        """下单"""
        try:
            params = {
                "symbol": order.symbol,
                "side": order.side.value,
                "type": order.order_type.value,
                "quantity": order.quantity,
            }

            if order.order_type == OrderType.LIMIT:
                params["price"] = order.price
                params["time_in_force"] = "GTC"

            # 使用新SDK的API
            response = self.client.rest_api.new_order(**params)
            response_data = response.data().to_dict()

            order.order_id = str(response_data["orderId"])
            order.status = OrderStatus[response_data["status"]]
            order.create_time = datetime.fromtimestamp(
                response_data["updateTime"] / 1000
            )

            logger.info(
                f"Binance下单成功: {order.symbol} {order.side.value} "
                f"{order.quantity} @ {order.price if order.price else 'MARKET'}"
            )

            return order

        except Exception as e:
            logger.error(f"Binance下单失败: {e}")
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """取消订单"""
        try:
            self.client.rest_api.cancel_order(symbol=symbol, order_id=order_id)
            logger.info(f"Binance取消订单: {symbol} {order_id}")
            return True
        except Exception as e:
            logger.error(f"Binance取消订单失败: {e}")
            return False

    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """查询订单状态"""
        try:
            response = self.client.rest_api.query_order(
                symbol=symbol, order_id=order_id
            )
            response_data = response.data().to_dict()
            return OrderStatus[response_data["status"]]
        except Exception as e:
            logger.error(f"Binance查询订单失败: {e}")
            return OrderStatus.REJECTED

    async def get_positions(self) -> Dict[str, float]:
        """获取持仓"""
        try:
            # 使用账户信息v3接口（与trade_binance.py一致）
            response = self.client.rest_api.account_information_v3()
            account_data = response.data().to_dict()

            result = {}
            positions_list = account_data.get("positions", [])

            for pos in positions_list:
                qty = float(pos.get("positionAmt", 0))
                if abs(qty) > 1e-8:  # 过滤零仓位
                    result[pos["symbol"]] = qty

            return result
        except Exception as e:
            logger.error(f"Binance获取持仓失败: {e}")
            return {}

    async def get_current_price(self, symbol: str) -> float:
        """获取当前价格"""
        try:
            # 使用标记价格（与trade_binance.py一致）
            response = self.client.rest_api.mark_price(symbol=symbol)
            response_data = response.data().to_dict()
            return float(response_data.get("markPrice", 0))
        except Exception as e:
            logger.error(f"Binance获取价格失败: {e}")
            return 0.0

    def get_executor_name(self) -> str:
        return "Binance" + (" Testnet" if self.testnet else "")
