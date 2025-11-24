"""行情数据源抽象接口"""

from abc import ABC, abstractmethod
from typing import List
import asyncio

from ..core.data_types import Trade, BookTicker


class IMarketDataSource(ABC):
    """行情数据源抽象接口"""

    @abstractmethod
    async def connect(self, symbols: List[str]):
        """
        建立WebSocket连接

        Args:
            symbols: 交易对列表
        """
        pass

    @abstractmethod
    async def subscribe_trades(self, symbol: str) -> asyncio.Queue:
        """
        订阅trades数据

        Args:
            symbol: 交易对

        Returns:
            异步队列，接收Trade对象
        """
        pass

    @abstractmethod
    async def subscribe_book_ticker(self, symbol: str) -> asyncio.Queue:
        """
        订阅最优挂单数据

        Args:
            symbol: 交易对

        Returns:
            异步队列，接收BookTicker对象
        """
        pass

    @abstractmethod
    def get_best_bid_ask(self, symbol: str) -> tuple[float, float]:
        """
        获取当前最优买卖价

        Args:
            symbol: 交易对

        Returns:
            (bid_price, ask_price)元组
        """
        pass

    @abstractmethod
    async def disconnect(self):
        """断开连接"""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """
        检查连接状态

        Returns:
            是否已连接
        """
        pass

    @abstractmethod
    def get_source_name(self) -> str:
        """
        获取数据源名称

        Returns:
            数据源名称（如 "Binance", "OKX"）
        """
        pass
