"""Binance行情数据源实现"""

import asyncio
import json
import logging
from typing import List
from datetime import datetime
import pytz

try:
    import websockets
except ImportError:
    websockets = None

from .base import IMarketDataSource
from ..core.data_types import Trade

logger = logging.getLogger(__name__)


class BinanceMarketDataSource(IMarketDataSource):
    """Binance永续合约行情数据源"""

    def __init__(self, testnet: bool = False):
        """
        初始化

        Args:
            testnet: 是否使用测试网
        """
        self.testnet = testnet
        if testnet:
            self.ws_url = "wss://stream.binancefuture.com/ws"  # 测试网
        else:
            self.ws_url = "wss://fstream.binance.com/ws"  # 主网

        self.connections = {}
        self.queues = {}
        self._connected = False
        self._tasks = []

    async def connect(self, symbols: List[str]):
        """建立连接"""
        if websockets is None:
            raise RuntimeError("websockets库未安装，请运行: pip install websockets")

        self._connected = True
        logger.info(f"Binance行情数据源已连接: {len(symbols)} 个symbol")

    async def subscribe_trades(self, symbol: str) -> asyncio.Queue:
        """订阅trades"""
        queue = asyncio.Queue(maxsize=10000)
        self.queues[symbol] = queue

        # 启动WebSocket订阅任务
        task = asyncio.create_task(self._ws_listen(symbol, queue))
        self._tasks.append(task)

        return queue

    async def _ws_listen(self, symbol: str, queue: asyncio.Queue):
        """WebSocket监听任务"""
        stream = f"{symbol.lower()}@trade"
        url = f"{self.ws_url}/{stream}"

        while self._connected:
            try:
                async with websockets.connect(url) as ws:
                    logger.info(f"Binance WebSocket已连接: {symbol}")

                    async for message in ws:
                        if not self._connected:
                            break

                        try:
                            data = json.loads(message)
                            trade_type = data.get("X", "MARKET")
                            if trade_type != "MARKET":
                                # 跳过非市场交易（INSURANCE_FUND, LIQUIDATION等）
                                continue

                            # 过滤掉无效的价格和数量
                            price = float(data.get("p", 0))
                            qty = float(data.get("q", 0))
                            if price <= 0 or qty <= 0:
                                continue

                            trade = self._parse_trade(data)

                            # 如果队列满了，移除旧数据
                            if queue.full():
                                try:
                                    queue.get_nowait()
                                except:
                                    pass

                            await queue.put(trade)

                        except Exception as e:
                            logger.error(f"解析trade失败 {symbol}: {e}")

            except Exception as e:
                if self._connected:
                    logger.error(f"Binance WebSocket错误 {symbol}: {e}")
                    await asyncio.sleep(5)  # 重连延迟
                else:
                    break

    def _parse_trade(self, data: dict) -> Trade:
        """解析Binance trade消息"""
        return Trade(
            timestamp=datetime.fromtimestamp(data["T"] / 1000, tz=pytz.UTC),
            price=float(data["p"]),
            qty=float(data["q"]),
            amount=float(data["p"]) * float(data["q"]),
            is_buyer_maker=data["m"],
        )

    async def disconnect(self):
        """断开连接"""
        self._connected = False

        # 取消所有任务
        for task in self._tasks:
            task.cancel()

        # 等待任务完成
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        self._tasks.clear()
        logger.info("Binance行情数据源已断开")

    def is_connected(self) -> bool:
        return self._connected

    def get_source_name(self) -> str:
        return "Binance" + (" Testnet" if self.testnet else "")
