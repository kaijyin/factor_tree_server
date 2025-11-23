"""OKX订单执行器实现"""

import logging
from typing import Dict
from datetime import datetime

try:
    import okx.Account as Account
    import okx.Trade as Trade
    import okx.MarketData as MarketData
except ImportError:
    Account = None
    Trade = None
    MarketData = None

from .base import IOrderExecutor
from ..core.data_types import Order, OrderSide, OrderType, OrderStatus

logger = logging.getLogger(__name__)


class OKXOrderExecutor(IOrderExecutor):
    """OKX永续合约订单执行器"""

    def __init__(self, testnet: bool = False):
        """
        初始化

        Args:
            testnet: 是否使用测试网/模拟盘
        """
        self.testnet = testnet
        self.trade_api = None
        self.account_api = None
        self.market_api = None

    async def initialize(self, api_key: str, api_secret: str, **kwargs):
        """初始化（OKX需要额外的passphrase）"""
        if Trade is None or Account is None or MarketData is None:
            raise RuntimeError("OKX库未安装，请运行: pip install python-okx")

        passphrase = kwargs.get("passphrase")
        if not passphrase:
            raise ValueError("OKX需要passphrase参数")

        # flag: '0' = 实盘, '1' = 模拟盘
        flag = "1" if self.testnet else "0"

        # 正确的API初始化参数顺序
        self.trade_api = Trade.TradeAPI(
            api_key=api_key,
            api_secret_key=api_secret,
            passphrase=passphrase,
            use_server_time=False,
            flag=flag,
        )
        self.account_api = Account.AccountAPI(
            api_key=api_key,
            api_secret_key=api_secret,
            passphrase=passphrase,
            use_server_time=False,
            flag=flag,
        )
        # MarketData API 不需要认证（公开数据）
        self.market_api = MarketData.MarketAPI(flag=flag)

        logger.info(f"OKX交易执行器已初始化 ({self.get_executor_name()})")

    async def place_order(self, order: Order) -> Order:
        """下单"""
        try:
            # 转换symbol格式
            inst_id = self._convert_symbol(order.symbol)

            params = {
                "instId": inst_id,
                "tdMode": "cross",  # 全仓模式
                "side": "buy" if order.side == OrderSide.BUY else "sell",
                "ordType": (
                    "market" if order.order_type == OrderType.MARKET else "limit"
                ),
                "sz": str(order.quantity),
            }

            if order.order_type == OrderType.LIMIT:
                params["px"] = str(order.price)

            response = self.trade_api.place_order(**params)

            if response["code"] == "0":
                order.order_id = response["data"][0]["ordId"]
                order.status = OrderStatus.NEW
                order.create_time = datetime.now()
                logger.info(
                    f"OKX下单成功: {order.symbol} {order.side.value} "
                    f"{order.quantity} @ {order.price if order.price else 'MARKET'}"
                )
            else:
                logger.error(f"OKX下单失败: {response['msg']}")
                order.status = OrderStatus.REJECTED

            return order

        except Exception as e:
            logger.error(f"OKX下单失败: {e}")
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """取消订单"""
        try:
            inst_id = self._convert_symbol(symbol)
            response = self.trade_api.cancel_order(instId=inst_id, ordId=order_id)
            success = response["code"] == "0"
            if success:
                logger.info(f"OKX取消订单: {symbol} {order_id}")
            return success
        except Exception as e:
            logger.error(f"OKX取消订单失败: {e}")
            return False

    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """查询订单状态"""
        try:
            inst_id = self._convert_symbol(symbol)
            response = self.trade_api.get_order(instId=inst_id, ordId=order_id)

            if response["code"] == "0":
                status_map = {
                    "live": OrderStatus.NEW,
                    "partially_filled": OrderStatus.PARTIALLY_FILLED,
                    "filled": OrderStatus.FILLED,
                    "canceled": OrderStatus.CANCELED,
                }
                return status_map.get(
                    response["data"][0]["state"], OrderStatus.REJECTED
                )

            return OrderStatus.REJECTED
        except Exception as e:
            logger.error(f"OKX查询订单失败: {e}")
            return OrderStatus.REJECTED

    async def get_positions(self) -> Dict[str, float]:
        """获取持仓"""
        try:
            response = self.account_api.get_positions()
            result = {}
            if response["code"] == "0":
                for pos in response["data"]:
                    qty = float(pos["pos"])
                    if abs(qty) > 1e-8:
                        # 转换回标准symbol格式
                        symbol = self._convert_symbol_back(pos["instId"])
                        # OKX的pos可能有正负，需要考虑posSide
                        result[symbol] = qty
            return result
        except Exception as e:
            logger.error(f"OKX获取持仓失败: {e}")
            return {}

    async def get_current_price(self, symbol: str) -> float:
        """获取当前价格"""
        try:
            inst_id = self._convert_symbol(symbol)
            response = self.market_api.get_ticker(instId=inst_id)
            if response["code"] == "0":
                return float(response["data"][0]["last"])
            return 0.0
        except Exception as e:
            logger.error(f"OKX获取价格失败: {e}")
            return 0.0

    def _convert_symbol(self, symbol: str) -> str:
        """BTCUSDT -> BTC-USDT-SWAP"""
        if symbol.endswith("USDT"):
            base = symbol[:-4]
            return f"{base}-USDT-SWAP"
        return symbol

    def _convert_symbol_back(self, inst_id: str) -> str:
        """BTC-USDT-SWAP -> BTCUSDT"""
        parts = inst_id.split("-")
        if len(parts) >= 2:
            return f"{parts[0]}{parts[1]}"
        return inst_id

    def get_executor_name(self) -> str:
        return "OKX" + (" Testnet" if self.testnet else "")
