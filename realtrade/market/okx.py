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
from ..core.data_types import Trade, BookTicker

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
        self.book_ticker_queues = {}
        self.best_prices = {}  # 存储最新的最优价格 {symbol: (bid, ask)}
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
        queue = asyncio.Queue(maxsize=60000)
        self.queues[symbol] = queue

        # 启动WebSocket订阅任务
        task = asyncio.create_task(self._ws_listen(symbol, queue))
        self._tasks.append(task)

        return queue

    async def _ws_listen(self, symbol: str, queue: asyncio.Queue):
        """WebSocket监听任务（带指数退避重连）"""
        # OKX的symbol格式转换: BTCUSDT -> BTC-USDT-SWAP
        inst_id = self._convert_symbol(symbol)
        retry_count = 0
        max_retries = 10

        while self._connected:
            try:
                async with websockets.connect(
                    self.ws_url, ping_interval=20, ping_timeout=10
                ) as ws:
                    # 订阅trades
                    subscribe_msg = {
                        "op": "subscribe",
                        "args": [{"channel": "trades", "instId": inst_id}],
                    }
                    await ws.send(json.dumps(subscribe_msg))
                    logger.info(f"OKX trade WebSocket已连接: {symbol} ({inst_id})")
                    retry_count = 0  # 重置重试计数

                    while self._connected:
                        try:
                            message = await asyncio.wait_for(ws.recv(), timeout=60.0)
                            data = json.loads(message)

                            # 跳过订阅确认消息
                            if "event" in data:
                                if data.get("event") == "error":
                                    logger.error(f"OKX订阅错误 {symbol}: {data}")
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

                        except asyncio.TimeoutError:
                            logger.warning(f"{symbol}: 60秒未收到trade数据")
                            continue
                        except Exception as e:
                            logger.error(f"解析trade失败 {symbol}: {e}")

            except (websockets.ConnectionClosed, websockets.ConnectionClosedError) as e:
                if self._connected:
                    retry_count += 1
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    logger.warning(
                        f"OKX trade WebSocket断开 {symbol} (重试 {retry_count}/{max_retries}), "
                        f"等待 {wait_time} 秒后重连"
                    )
                    await asyncio.sleep(wait_time)

                    if retry_count >= max_retries:
                        logger.error(f"{symbol}: 达到最大重连次数，停止重连")
                        break
                else:
                    break
            except Exception as e:
                if self._connected:
                    retry_count += 1
                    logger.error(f"OKX trade WebSocket错误 {symbol}: {e}")
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    await asyncio.sleep(wait_time)
                else:
                    break

    def _convert_symbol(self, symbol: str) -> str:
        """转换symbol格式: BTCUSDT -> BTC-USDT-SWAP"""
        if symbol.endswith("USDT"):
            base = symbol[:-4]
            return f"{base}-USDT-SWAP"
        return symbol

    async def subscribe_book_ticker(self, symbol: str) -> asyncio.Queue:
        """订阅最优挂单数据"""
        queue = asyncio.Queue(maxsize=10)
        self.book_ticker_queues[symbol] = queue

        # 启动WebSocket订阅任务
        task = asyncio.create_task(self._ws_listen_book_ticker(symbol, queue))
        self._tasks.append(task)

        return queue

    async def _ws_listen_book_ticker(self, symbol: str, queue: asyncio.Queue):
        """WebSocket监听BookTicker (OKX使用BBO频道，带指数退避重连)"""
        inst_id = self._convert_symbol(symbol)
        retry_count = 0
        max_retries = 10

        while self._connected:
            try:
                async with websockets.connect(
                    self.ws_url, ping_interval=20, ping_timeout=10
                ) as ws:
                    # 订阅BBO (Best Bid Offer)
                    subscribe_msg = {
                        "op": "subscribe",
                        "args": [{"channel": "bbo-tbt", "instId": inst_id}],
                    }
                    await ws.send(json.dumps(subscribe_msg))
                    logger.info(f"OKX BookTicker WebSocket已连接: {symbol} ({inst_id})")
                    retry_count = 0  # 重置重试计数

                    while self._connected:
                        try:
                            message = await asyncio.wait_for(ws.recv(), timeout=60.0)
                            data = json.loads(message)

                            # 跳过订阅确认消息
                            if "event" in data:
                                if data.get("event") == "error":
                                    logger.error(
                                        f"OKX BookTicker订阅错误 {symbol}: {data}"
                                    )
                                continue

                            # 解析BBO数据
                            if "data" in data:
                                for bbo_data in data["data"]:
                                    book_ticker = self._parse_book_ticker(
                                        bbo_data, symbol
                                    )

                                    # 更新最新价格
                                    self.best_prices[symbol] = (
                                        book_ticker.bid_price,
                                        book_ticker.ask_price,
                                    )

                                    if queue.full():
                                        try:
                                            queue.get_nowait()
                                        except:
                                            pass

                                    await queue.put(book_ticker)

                        except asyncio.TimeoutError:
                            logger.warning(
                                f"{symbol}: 60秒未收到BookTicker数据,可能连接异常,尝试重连"
                            )
                            break
                        except (
                            websockets.ConnectionClosed,
                            websockets.ConnectionClosedError,
                            websockets.WebSocketException,
                        ) as e:
                            # WebSocket连接异常，需要重连
                            logger.warning(f"{symbol}: WebSocket连接异常: {e}")
                            break
                        except Exception as e:
                            # 数据解析错误，记录但继续接收
                            logger.error(f"解析BookTicker失败 {symbol}: {e}")

            except (websockets.ConnectionClosed, websockets.ConnectionClosedError) as e:
                if self._connected:
                    retry_count += 1
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    logger.warning(
                        f"OKX BookTicker WebSocket断开 {symbol} (重试 {retry_count}/{max_retries}), "
                        f"等待 {wait_time} 秒后重连"
                    )
                    await asyncio.sleep(wait_time)

                    if retry_count >= max_retries:
                        logger.error(f"{symbol}: 达到最大重连次数，停止重连")
                        break
                else:
                    break
            except Exception as e:
                if self._connected:
                    retry_count += 1
                    logger.error(f"OKX BookTicker WebSocket错误 {symbol}: {e}")
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    await asyncio.sleep(wait_time)
                else:
                    break

    def _parse_book_ticker(self, data: dict, symbol: str) -> BookTicker:
        """解析OKX BBO消息"""
        return BookTicker(
            symbol=symbol,
            bid_price=float(data["bids"][0][0]) if data.get("bids") else 0.0,
            bid_qty=float(data["bids"][0][1]) if data.get("bids") else 0.0,
            ask_price=float(data["asks"][0][0]) if data.get("asks") else 0.0,
            ask_qty=float(data["asks"][0][1]) if data.get("asks") else 0.0,
            timestamp=datetime.fromtimestamp(int(data["ts"]) / 1000, tz=pytz.UTC),
        )

    def _parse_trade(self, data: dict) -> Trade:
        """解析OKX trade消息"""
        return Trade(
            timestamp=datetime.fromtimestamp(int(data["ts"]) / 1000, tz=pytz.UTC),
            price=float(data["px"]),
            qty=float(data["sz"]),
            amount=float(data["px"]) * float(data["sz"]),
            is_buyer_maker=(data["side"] == "sell"),
        )

    def get_best_bid_ask(self, symbol: str) -> tuple[float, float]:
        """获取当前最优买卖价"""
        return self.best_prices.get(symbol, (0.0, 0.0))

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
