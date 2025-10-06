#!/usr/bin/env python3
"""
测试交易延迟脚本
测试从发送订单到WebSocket收到该交易的时间间隔
"""

import json
import time
import logging
import threading
from datetime import datetime
from websocket import WebSocketApp
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import MarketOrderArgs, OrderType
from py_clob_client.order_builder.constants import BUY
from env_config import POLY_PRIVATE_KEY, PROXY_ADDRESS

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DelayTester:
    def __init__(self, token_id, ws_url="wss://ws-subscriptions-clob.polymarket.com"):
        """
        初始化延迟测试器

        Args:
            token_id: 要测试的token ID
            ws_url: WebSocket URL
        """
        self.token_id = token_id
        self.ws_url = ws_url
        self.ws = None
        self.running = False

        # 订单相关
        self.order_sent_time = None
        self.order_id = None
        self.order_received_time = None
        self.test_completed = False

        # 初始化 Polymarket 客户端
        self.client = ClobClient(
            "https://clob.polymarket.com",
            key=POLY_PRIVATE_KEY,
            chain_id=137,
            signature_type=1,
            funder=PROXY_ADDRESS,
        )
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

        logger.info(f"🔧 Delay Tester initialized for token: {token_id[:8]}...")

    def connect_websocket(self):
        """连接到 Polymarket WebSocket"""
        ws_url = f"{self.ws_url}/ws/market"
        self.ws = WebSocketApp(
            ws_url,
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close,
            on_open=self.on_open,
        )

    def on_open(self, ws):
        """WebSocket 连接打开时的回调"""
        logger.info("✅ WebSocket connected")

        # 订阅指定token的市场数据
        subscribe_msg = {"assets_ids": [self.token_id], "type": "market"}
        ws.send(json.dumps(subscribe_msg))
        logger.info(f"📡 Subscribed to token: {self.token_id[:8]}...")

    def on_message(self, ws, message):
        """处理 WebSocket 消息"""
        if message == "PONG":
            return

        try:
            data = json.loads(message)

            # 处理消息列表
            if isinstance(data, list):
                for msg in data:
                    self.process_message(msg)
            else:
                self.process_message(data)

        except json.JSONDecodeError:
            logger.error(f"❌ Failed to parse message: {message}")
        except Exception as e:
            logger.error(f"❌ Error processing message: {e}")

    def process_message(self, data: dict):
        """处理单个消息"""
        event_type = data.get("event_type")
        asset_id = data.get("asset_id")

        # 只处理我们关心的token
        if asset_id != self.token_id:
            return

        if event_type == "last_trade_price":
            self.handle_trade(data)
        elif event_type == "book":
            logger.info(f"📖 Book update received for {asset_id[:8]}...")
        elif event_type == "price_change":
            logger.info(f"💹 Price change received for {asset_id[:8]}...")

    def handle_trade(self, data: dict):
        """处理交易事件"""
        if self.test_completed:
            return

        # 检查是否是我们发送的订单
        price = float(data.get("price", 0))
        size = float(data.get("size", 0))
        side = data.get("side")

        logger.info(f"💹 Trade received: price={price}, size={size}, side={side}")

        # 检查是否匹配我们的订单条件：price * size ≈ 1 且是买单
        if side == "BUY" and abs(price * size - 1.0) < 0.01:  # 允许0.01的误差
            self.order_received_time = time.time()
            self.test_completed = True

            if self.order_sent_time:
                delay = self.order_received_time - self.order_sent_time
                logger.info(f"🎯 TEST COMPLETED!")
                logger.info(
                    f"📊 Order sent time: {datetime.fromtimestamp(self.order_sent_time)}"
                )
                logger.info(
                    f"📊 Order received time: {datetime.fromtimestamp(self.order_received_time)}"
                )
                logger.info(f"⏱️  Total delay: {delay:.3f} seconds")
                logger.info(
                    f"💰 Trade details: price={price}, size={size}, amount={price*size}"
                )

                # 停止WebSocket连接
                self.stop()
            else:
                logger.warning("⚠️ Received trade but order_sent_time is None")

    def send_test_order(self):
        """发送测试订单"""
        try:
            logger.info(f"🚀 Sending test order for token: {self.token_id[:8]}...")

            # 记录发送时间
            self.order_sent_time = time.time()

            # 创建1美元的市价买单
            order_args = MarketOrderArgs(
                token_id=self.token_id,
                amount=1.0,  # 1美元
                side=BUY,
            )

            # 发送订单
            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                self.order_id = resp.get("orderID")
                current_time = time.time()
                logger.info(
                    f"📊 Order sent time cost: {current_time - self.order_sent_time:.3f} seconds"
                )
                logger.info(f"✅ Order sent successfully: {self.order_id}")
                logger.info(f"📊 Order response: {resp}")
            else:
                logger.error(f"❌ Order failed: {resp}")
                self.test_completed = True
                self.stop()

        except Exception as e:
            logger.error(f"❌ Error sending order: {e}")
            self.test_completed = True
            self.stop()

    def on_error(self, ws, error):
        """WebSocket 错误处理"""
        logger.error(f"❌ WebSocket Error: {error}")

    def on_close(self, ws, close_status_code, close_msg):
        """WebSocket 关闭处理"""
        logger.info(f"🔌 WebSocket Closed: {close_status_code} - {close_msg}")
        self.running = False

    def start_test(self):
        """开始测试"""
        logger.info("🚀 Starting delay test...")

        # 连接WebSocket
        self.connect_websocket()
        self.running = True

        # 启动WebSocket线程
        ws_thread = threading.Thread(target=self.ws.run_forever, daemon=True)
        ws_thread.start()

        # 等待WebSocket连接建立
        time.sleep(2)

        # 发送测试订单
        self.send_test_order()

        # 等待测试完成或超时
        timeout = 30  # 30秒超时
        start_wait = time.time()

        while self.running and not self.test_completed:
            if time.time() - start_wait > timeout:
                logger.warning(f"⏰ Test timeout after {timeout} seconds")
                break
            time.sleep(0.1)

        if not self.test_completed:
            logger.error("❌ Test failed - no matching trade received")

        self.stop()

    def stop(self):
        """停止测试"""
        logger.info("🛑 Stopping delay test...")
        self.running = False
        if self.ws:
            self.ws.close()


def main():
    """主函数"""
    token_id = (
        "87764548274249185790544535749068827438576075246785627980243725233537059852677"
    )

    logger.info(f"🎯 Testing delay for token: {token_id}")

    # 创建并运行测试
    tester = DelayTester(token_id)
    tester.start_test()


if __name__ == "__main__":
    main()
