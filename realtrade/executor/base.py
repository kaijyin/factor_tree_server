"""订单执行器抽象接口"""

from abc import ABC, abstractmethod
from typing import Dict

from ..core.data_types import Order, OrderStatus


class IOrderExecutor(ABC):
    """订单执行抽象接口"""

    @abstractmethod
    async def initialize(self, api_key: str, api_secret: str, **kwargs):
        """
        初始化API连接（WebSocket）

        Args:
            api_key: API密钥
            api_secret: API密钥
            **kwargs: 其他参数（如OKX的passphrase）
        """
        pass

    @abstractmethod
    async def disconnect(self):
        """
        断开WebSocket连接
        """
        pass

    @abstractmethod
    async def place_order(self, order: Order) -> Order:
        """
        下单

        Args:
            order: 订单对象

        Returns:
            更新后的订单对象（包含order_id）
        """
        pass

    @abstractmethod
    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """
        取消订单

        Args:
            symbol: 交易对
            order_id: 订单ID

        Returns:
            是否成功
        """
        pass

    @abstractmethod
    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """
        查询订单状态

        Args:
            symbol: 交易对
            order_id: 订单ID

        Returns:
            订单状态
        """
        pass

    @abstractmethod
    async def get_positions(self) -> Dict[str, float]:
        """
        获取当前持仓

        Returns:
            {symbol: position} 字典，正数表示做多，负数表示做空
        """
        pass

    @abstractmethod
    async def get_current_price(self, symbol: str) -> float:
        """
        获取当前价格

        Args:
            symbol: 交易对

        Returns:
            当前价格
        """
        pass

    @abstractmethod
    def get_executor_name(self) -> str:
        """
        获取执行器名称

        Returns:
            执行器名称（如 "Binance", "OKX"）
        """
        pass
