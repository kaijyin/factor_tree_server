"""OKX行情数据源实现"""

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


class OKXMarketDataSource(IMarketDataSource):
    """OKX永续合约行情数据源"""

    def __init__(self, testnet: bool = False):
        """
        初始化

        Args:
            testnet: 是否使用测试网
        """
        self.testnet = testnet
        if testnet:
            self.ws_url = (
                "wss://wspap.okx.com:8443/ws/v5/public?brokerId=9999"  # 模拟盘
            )
        else:
            self.ws_url = "wss://ws.okx.com:8443/ws/v5/public"  # 主网

        self.connections = {}
        self.queues = {}
        self._connected = False
        self._tasks = []

    async def connect(self, symbols: List[str]):
        """建立连接"""
        if websockets is None:
            raise RuntimeError("websockets库未安装，请运行: pip install websockets")

        self._connected = True
        logger.info(f"OKX行情数据源已连接: {len(symbols)} 个symbol")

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
        # OKX的symbol格式转换: BTCUSDT -> BTC-USDT-SWAP
        inst_id = self._convert_symbol(symbol)

        while self._connected:
            try:
                async with websockets.connect(self.ws_url) as ws:
                    # 订阅trades
                    subscribe_msg = {
                        "op": "subscribe",
                        "args": [{"channel": "trades", "instId": inst_id}],
                    }
                    await ws.send(json.dumps(subscribe_msg))
                    logger.info(f"OKX WebSocket已连接: {symbol} ({inst_id})")

                    async for message in ws:
                        if not self._connected:
                            break

                        try:
                            data = json.loads(message)

                            # 跳过订阅确认消息
                            if "event" in data:
                                continue

                            # 解析trades数据
                            if "data" in data:
                                for trade_data in data["data"]:
                                    trade = self._parse_trade(trade_data)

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
                    logger.error(f"OKX WebSocket错误 {symbol}: {e}")
                    await asyncio.sleep(5)
                else:
                    break

    def _convert_symbol(self, symbol: str) -> str:
        """转换symbol格式: BTCUSDT -> BTC-USDT-SWAP"""
        if symbol.endswith("USDT"):
            base = symbol[:-4]
            return f"{base}-USDT-SWAP"
        return symbol

    def _parse_trade(self, data: dict) -> Trade:
        """解析OKX trade消息"""
        return Trade(
            timestamp=datetime.fromtimestamp(int(data["ts"]) / 1000, tz=pytz.UTC),
            price=float(data["px"]),
            qty=float(data["sz"]),
            amount=float(data["px"]) * float(data["sz"]),
            is_buyer_maker=(data["side"] == "sell"),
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
        logger.info("OKX行情数据源已断开")

    def is_connected(self) -> bool:
        return self._connected

    def get_source_name(self) -> str:
        return "OKX" + (" Testnet" if self.testnet else "")
