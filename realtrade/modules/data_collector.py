"""数据采集器"""

import asyncio
import logging
from collections import deque
from datetime import datetime, timedelta
from typing import List, Dict

from ..market.base import IMarketDataSource
from ..core.data_types import Trade

logger = logging.getLogger(__name__)


class DataCollector:
    """
    数据采集器（解耦合版本）

    从行情数据源采集trades数据，维护固定时间窗口的缓冲区。
    """

    def __init__(
        self,
        symbols: List[str],
        market_data_source: IMarketDataSource,
        buffer_minutes: int = 35,
    ):
        """
        初始化数据采集器

        Args:
            symbols: 交易对列表
            market_data_source: 行情数据源（接口）
            buffer_minutes: 缓冲时间（分钟）
        """
        self.symbols = symbols
        self.market_data_source = market_data_source
        self.buffer_minutes = buffer_minutes

        # 交易数据缓冲区
        self.trade_buffers: Dict[str, deque] = {symbol: deque() for symbol in symbols}
        self.running = False
        self._tasks = []

    async def start(self):
        """启动数据采集"""
        self.running = True

        # 连接行情数据源
        await self.market_data_source.connect(self.symbols)

        # 订阅所有symbol的trades
        for symbol in self.symbols:
            try:
                queue = await self.market_data_source.subscribe_trades(symbol)
                logger.debug(f"已订阅 {symbol} 的trades")
                task = asyncio.create_task(self._consume_trades(symbol, queue))
                self._tasks.append(task)
            except Exception as e:
                logger.warning(f"订阅 {symbol} 的trades失败: {e}")

        # 订阅所有symbol的book ticker（用于获取最优挂单价）
        for symbol in self.symbols:
            try:
                queue = await self.market_data_source.subscribe_book_ticker(symbol)
                # book ticker数据不需要存储，market_data_source内部会维护最新价格
                logger.debug(f"已订阅 {symbol} 的BookTicker")
            except Exception as e:
                logger.warning(f"订阅 {symbol} 的BookTicker失败: {e}")

        # 启动清理任务
        cleanup_task = asyncio.create_task(self._periodic_cleanup())
        self._tasks.append(cleanup_task)

        logger.info(
            f"数据采集器已启动: {len(self.symbols)} 个symbol, "
            f"数据源: {self.market_data_source.get_source_name()}"
        )

    async def _consume_trades(self, symbol: str, queue: asyncio.Queue):
        """消费trades数据"""
        while self.running:
            try:
                trade = await queue.get()
                self.trade_buffers[symbol].append(trade)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"消费trades失败 {symbol}: {e}")

    async def _periodic_cleanup(self):
        """定期清理过期数据"""
        while self.running:
            try:
                await asyncio.sleep(300)  # 每5分钟清理一次

                # 使用UTC时区的datetime，与Trade.timestamp保持一致
                from datetime import timezone

                cutoff_time = datetime.now(timezone.utc) - timedelta(
                    minutes=self.buffer_minutes
                )

                for symbol in self.symbols:
                    buffer = self.trade_buffers[symbol]
                    while buffer and buffer[0].timestamp < cutoff_time:
                        buffer.popleft()

                logger.debug(f"清理完成，保留最近 {self.buffer_minutes} 分钟数据")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"清理任务失败: {e}")

    def get_trades_for_period(
        self, symbol: str, period_start: datetime, period_end: datetime
    ) -> List[Trade]:
        """
        获取指定周期的trades

        Args:
            symbol: 交易对
            period_start: 周期开始时间
            period_end: 周期结束时间

        Returns:
            Trade对象列表
        """
        if symbol not in self.trade_buffers:
            logger.warning(f"未找到symbol的数据缓冲区: {symbol}")
            return []

        trades = list(self.trade_buffers[symbol])
        return [t for t in trades if period_start <= t.timestamp < period_end]

    def get_buffer_info(self) -> Dict[str, dict]:
        """获取缓冲区信息"""
        info = {}
        for symbol, buffer in self.trade_buffers.items():
            if buffer:
                info[symbol] = {
                    "count": len(buffer),
                    "oldest": buffer[0].timestamp,
                    "latest": buffer[-1].timestamp,
                }
            else:
                info[symbol] = {"count": 0}
        return info

    async def stop(self):
        """停止数据采集"""
        self.running = False

        # 取消所有任务
        for task in self._tasks:
            task.cancel()

        # 等待任务完成
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        self._tasks.clear()

        # 断开数据源
        await self.market_data_source.disconnect()

        logger.info("数据采集器已停止")
