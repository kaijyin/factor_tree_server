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
from ..core.data_types import Trade, BookTicker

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
        self.book_ticker_queues = {}
        self.best_prices = {}  # 存储最新的最优价格 {symbol: (bid, ask)}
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
        # NOTE:最多存储60000条交易数据
        queue = asyncio.Queue(maxsize=60000)
        self.queues[symbol] = queue

        # 启动WebSocket订阅任务
        task = asyncio.create_task(self._ws_listen(symbol, queue))
        self._tasks.append(task)

        return queue

    async def _ws_listen(self, symbol: str, queue: asyncio.Queue):
        """
        WebSocket监听任务（带指数退避重连）

        Binance市场数据流：服务器每3分钟发送ping，websockets库自动回复pong
        """
        stream = f"{symbol.lower()}@trade"
        url = f"{self.ws_url}/{stream}"
        retry_count = 0
        max_retries = 10

        while self._connected:
            try:
                # 不设置ping_interval，让服务器主动发送ping
                async with websockets.connect(url) as ws:
                    retry_count = 0  # 重置重试计数

                    while self._connected:
                        try:
                            # 10分钟超时（服务器每3分钟发送ping）
                            message = await asyncio.wait_for(ws.recv(), timeout=600.0)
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

                        except asyncio.TimeoutError:
                            # 10分钟未收到消息（包括ping），连接可能异常
                            logger.warning(f"{symbol}: 10分钟未收到消息，连接可能异常")
                            break
                        except Exception as e:
                            logger.error(f"解析trade失败 {symbol}: {e}")
                            break  # break内层循环，触发外层重连

            except (websockets.ConnectionClosed, websockets.ConnectionClosedError) as e:
                if self._connected:
                    retry_count += 1
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    logger.warning(
                        f"Binance trade WebSocket断开 {symbol} (重试 {retry_count}/{max_retries}), "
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
                    logger.error(f"Binance trade WebSocket错误 {symbol}: {e}")
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    await asyncio.sleep(wait_time)
                else:
                    break

    async def subscribe_book_ticker(self, symbol: str) -> asyncio.Queue:
        """订阅最优挂单数据"""
        # NOTE:最多存储10条BookTicker数据
        queue = asyncio.Queue(maxsize=10)
        self.book_ticker_queues[symbol] = queue

        # 启动WebSocket订阅任务
        task = asyncio.create_task(self._ws_listen_book_ticker(symbol, queue))
        self._tasks.append(task)

        return queue

    async def _ws_listen_book_ticker(self, symbol: str, queue: asyncio.Queue):
        """
        WebSocket监听BookTicker（带指数退避重连）

        Binance市场数据流：服务器每3分钟发送ping，websockets库自动回复pong
        """
        stream = f"{symbol.lower()}@bookTicker"
        url = f"{self.ws_url}/{stream}"
        retry_count = 0
        max_retries = 10

        while self._connected:
            try:
                # 不设置ping_interval，让服务器主动发送ping
                async with websockets.connect(url) as ws:
                    retry_count = 0  # 重置重试计数

                    while self._connected:
                        try:
                            # 10分钟超时（服务器每3分钟发送ping）
                            message = await asyncio.wait_for(ws.recv(), timeout=600.0)
                            data = json.loads(message)
                            book_ticker = self._parse_book_ticker(data)

                            # 更新最新价格
                            self.best_prices[symbol] = (
                                book_ticker.bid_price,
                                book_ticker.ask_price,
                            )

                            # 如果队列满了，移除旧数据
                            if queue.full():
                                try:
                                    queue.get_nowait()
                                except:
                                    pass

                            await queue.put(book_ticker)

                        except asyncio.TimeoutError:
                            # 10分钟未收到消息（包括ping），连接可能异常
                            logger.warning(
                                f"{symbol}: 10分钟未收到BookTicker消息，连接可能异常"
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
                            # 任何异常都视为连接问题，需要重连（除非是主动断连）
                            if not self._connected:
                                break
                            logger.error(f"解析BookTicker失败 {symbol}: {e}")
                            break  # break内层循环，触发外层重连

            except (websockets.ConnectionClosed, websockets.ConnectionClosedError) as e:
                if self._connected:
                    retry_count += 1
                    wait_time = min(5 * (2 ** (retry_count - 1)), 60)
                    logger.warning(
                        f"Binance BookTicker WebSocket断开 {symbol} (重试 {retry_count}/{max_retries}), "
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
                    logger.error(f"Binance BookTicker WebSocket错误 {symbol}: {e}")
                    wait_time = min(5 * (2 ** (retry_count - 1)), 10)
                    await asyncio.sleep(wait_time)
                else:
                    break

    def _parse_book_ticker(self, data: dict) -> BookTicker:
        """解析Binance BookTicker消息"""
        return BookTicker(
            symbol=data["s"],
            bid_price=float(data["b"]),
            bid_qty=float(data["B"]),
            ask_price=float(data["a"]),
            ask_qty=float(data["A"]),
            timestamp=(
                datetime.fromtimestamp(data["T"] / 1000, tz=pytz.UTC)
                if "T" in data
                else datetime.now(tz=pytz.UTC)
            ),
        )

    def _parse_trade(self, data: dict) -> Trade:
        """解析Binance trade消息"""
        return Trade(
            timestamp=datetime.fromtimestamp(data["T"] / 1000, tz=pytz.UTC),
            price=float(data["p"]),
            qty=float(data["q"]),
            amount=float(data["p"]) * float(data["q"]),
            is_buyer_maker=data["m"],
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
        logger.info("Binance行情数据源已断开")

    def is_connected(self) -> bool:
        return self._connected

    def get_source_name(self) -> str:
        return "Binance" + (" Testnet" if self.testnet else "")
