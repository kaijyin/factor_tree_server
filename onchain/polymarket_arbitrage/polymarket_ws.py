import json
import logging
import websockets
from dataclasses import dataclass
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class MarketData:
    """市场数据结构"""

    market_id: str
    condition_id: str
    outcome_token: str
    price: float
    timestamp: datetime
    volume: float = 0.0


@dataclass
class ArbitrageOpportunity:
    """套利机会结构"""

    strategy_type: str  # "binary" 或 "multi_option"
    market_id: str
    condition_id: str
    action: str  # "buy_all" 或 "sell_all"
    expected_profit: float
    confidence: float
    tokens: list[str]
    prices: list[float]


class PolymarketWebSocket:
    """Polymarket WebSocket连接管理器"""

    def __init__(self, ws_url: str = "wss://ws-subscriptions-clob.polymarket.com"):
        self.ws_url = ws_url
        self.websocket = None
        self.subscriptions = set()
        self.market_data = {}
        self.callbacks = []

    async def connect(self):
        """建立WebSocket连接"""
        try:
            self.websocket = await websockets.connect(self.ws_url)
            logger.info(f"已连接到Polymarket WebSocket: {self.ws_url}")
            return True
        except Exception as e:
            logger.error(f"WebSocket连接失败: {e}")
            return False

    async def subscribe_market(self, market_id: str):
        """订阅特定市场"""
        if not self.websocket:
            logger.error("WebSocket未连接")
            return False

        subscription_msg = {
            "type": "subscribe",
            "channel": "market",
            "market_id": market_id,
        }

        try:
            await self.websocket.send(json.dumps(subscription_msg))
            self.subscriptions.add(market_id)
            logger.info(f"已订阅市场: {market_id}")
            return True
        except Exception as e:
            logger.error(f"订阅市场失败: {e}")
            return False

    async def listen(self):
        """监听WebSocket消息"""
        if not self.websocket:
            logger.error("WebSocket未连接")
            return

        try:
            async for message in self.websocket:
                await self._handle_message(message)
        except websockets.exceptions.ConnectionClosed:
            logger.warning("WebSocket连接已关闭")
        except Exception as e:
            logger.error(f"监听消息时出错: {e}")

    async def _handle_message(self, message: str):
        """处理接收到的消息"""
        try:
            data = json.loads(message)

            # 解析市场数据
            if data.get("type") == "market_update":
                market_data = self._parse_market_data(data)
                if market_data:
                    self.market_data[market_data.outcome_token] = market_data

                    # 通知所有回调函数
                    for callback in self.callbacks:
                        await callback(market_data)

        except json.JSONDecodeError:
            logger.error(f"无法解析消息: {message}")
        except Exception as e:
            logger.error(f"处理消息时出错: {e}")

    def _parse_market_data(self, data: dict) -> MarketData | None:
        """解析市场数据"""
        try:
            return MarketData(
                market_id=data.get("market_id", ""),
                condition_id=data.get("condition_id", ""),
                outcome_token=data.get("outcome_token", ""),
                price=float(data.get("price", 0)),
                timestamp=datetime.now(),
                volume=float(data.get("volume", 0)),
            )
        except Exception as e:
            logger.error(f"解析市场数据失败: {e}")
            return None

    def add_callback(self, callback):
        """添加数据回调函数"""
        self.callbacks.append(callback)

    async def close(self):
        """关闭WebSocket连接"""
        if self.websocket:
            await self.websocket.close()
            logger.info("WebSocket连接已关闭")
