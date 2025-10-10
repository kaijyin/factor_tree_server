#!/usr/bin/env python3
"""
Polymarket单事件套利交易机器人
通过WebSocket监控一个事件下的所有市场，当某个市场的第一个token(Yes)概率达到0.8时，
买入第二个token(No)的best_ask最大的那个token
"""

import json
import time
import logging
import os
import threading
from datetime import datetime
import pytz
from websocket import WebSocketApp
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import MarketOrderArgs, OrderType
from py_clob_client.order_builder.constants import BUY, SELL
from env_config import (
    POLY_PRIVATE_KEY,
    PROXY_ADDRESS,
    LOG_DIR,
)


class ShanghaiFormatter(logging.Formatter):
    """自定义格式化器，使用上海时区"""

    def formatTime(self, record, datefmt=None):
        # 获取上海时区
        shanghai_tz = pytz.timezone("Asia/Shanghai")
        # 将UTC时间转换为上海时间
        dt = datetime.fromtimestamp(record.created, tz=shanghai_tz)
        if datefmt:
            s = dt.strftime(datefmt)
        else:
            s = dt.strftime("%Y-%m-%d %H:%M:%S")
        return s


# 创建自定义格式化器
formatter = ShanghaiFormatter("%(asctime)s - %(levelname)s - %(message)s")

# 配置日志处理器
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)

file_handler = logging.FileHandler(f"{LOG_DIR}/one_event_arbitrage.log")
file_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[stream_handler, file_handler],
)
logger = logging.getLogger(__name__)


class OneEventArbitrageBot:
    def __init__(self, event_slug, order_amount=1.0):
        """
        初始化单事件套利机器人

        Args:
            event_slug: 事件slug ID
            order_amount: 固定交易金额
        """
        self.event_slug = event_slug
        self.order_amount = order_amount

        # WebSocket配置
        self.ws_url = "wss://gamma-api.polymarket.com"
        self.ws = None
        self.running = False

        # 市场数据存储 {market_slug: {token_ids: [...], orderbooks: {...}}}
        self.markets_data = {}

        # 订单簿存储 {token_id: {"bids": [...], "asks": [...], "timestamp": "..."}}
        self.orderbooks = {}

        # 持仓记录 {token_id: {"position": float, "entry_price": float, "timestamp": str}}
        self.positions = {}

        # 交易记录
        self.trade_history = []

        # 重连配置
        self.max_reconnect_attempts = 10
        self.base_reconnect_delay = 5
        self.max_reconnect_delay = 60
        self.reconnect_attempts = 0
        self.should_reconnect = True

        # 初始化 Polymarket 客户端
        self.client = ClobClient(
            "https://clob.polymarket.com",
            key=POLY_PRIVATE_KEY,
            chain_id=137,
            signature_type=1,
            funder=PROXY_ADDRESS,
        )
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

        logger.info(f"🤖 单事件套利机器人初始化完成")
        logger.info(f"📊 监控事件: {event_slug}")
        logger.info(f"💰 订单金额: ${order_amount}")
        logger.info(f"🎯 触发条件: Yes概率 >= 0.8 时买入No")

    def get_event_markets(self):
        """获取事件下的所有市场数据"""
        try:
            import requests

            url = f"https://gamma-api.polymarket.com/events/slug/{self.event_slug}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            event_data = response.json()
            markets = event_data.get("markets", [])

            logger.info(f"📡 获取到事件 {self.event_slug} 的 {len(markets)} 个市场")

            for market in markets:
                market_slug = market.get("slug", "")
                clob_token_ids = market.get("clobTokenIds", [])

                # 确保token_ids是列表格式
                if isinstance(clob_token_ids, str):
                    try:
                        clob_token_ids = json.loads(clob_token_ids)
                    except json.JSONDecodeError:
                        clob_token_ids = []

                if market_slug and clob_token_ids and len(clob_token_ids) >= 2:
                    # 存储市场数据，第一个token是Yes，第二个token是No
                    self.markets_data[market_slug] = {
                        "token_ids": clob_token_ids,
                        "yes_token": clob_token_ids[0],  # 第一个token是Yes
                        "no_token": clob_token_ids[1],  # 第二个token是No
                    }
                    logger.info(f"  市场: {market_slug}")
                    logger.info(f"    Yes Token: {clob_token_ids[0][:8]}...")
                    logger.info(f"    No Token: {clob_token_ids[1][:8]}...")

            return len(self.markets_data) > 0

        except Exception as e:
            logger.error(f"❌ 获取事件市场数据失败: {e}")
            return False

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
        logger.info(f"✅ WebSocket 连接成功")

        # 重置重连计数器
        self.reconnect_attempts = 0

        # 收集所有需要订阅的token
        all_token_ids = []
        for market_data in self.markets_data.values():
            all_token_ids.extend(market_data["token_ids"])

        # 订阅市场数据
        subscribe_msg = {"assets_ids": all_token_ids, "type": "market"}
        ws.send(json.dumps(subscribe_msg))
        logger.info(f"📡 订阅了 {len(all_token_ids)} 个token")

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
            logger.error(f"❌ 解析消息失败: {message}")
        except Exception as e:
            logger.error(f"❌ 处理消息错误: {e}")

    def process_message(self, data: dict):
        """处理单个消息"""
        event_type = data.get("event_type")

        # if event_type == "book":
        #     self.handle_book_update(data)
        # elif
        if event_type == "price_change":
            self.handle_price_change(data)
        # elif event_type == "last_trade_price":
        # self.handle_trade(data)

    def handle_trade(self, data: dict):
        """处理交易事件"""
        asset_id = data.get("asset_id")
        logger.info(f"💹 交易事件 {asset_id[:8]}... {data}")

    def handle_book_update(self, data: dict):
        """处理完整订单簿更新"""
        asset_id = data.get("asset_id")

        self.orderbooks[asset_id] = {
            "asks": data.get("asks", []),
            "bids": data.get("bids", []),
            "timestamp": data.get("timestamp"),
        }

        book = self.orderbooks[asset_id]
        if len(book["asks"]) > 0:
            book["asks"].sort(key=lambda x: float(x["price"]), reverse=True)
            book["best_ask"] = float(book["asks"][-1]["price"])
        else:
            book["best_ask"] = None

        if len(book["bids"]) > 0:
            book["bids"].sort(key=lambda x: float(x["price"]), reverse=True)
            book["best_bid"] = float(book["bids"][-1]["price"])
        else:
            book["best_bid"] = None

        logger.info(
            f"📊 订单簿更新 {asset_id[:8]}... Best Bid: {book['best_bid']}, Best Ask: {book['best_ask']}"
        )

    def handle_price_change(self, data: dict):
        """处理价格变化事件"""
        market = data.get("market")
        price_changes = data.get("price_changes", [])

        for change in price_changes:
            asset_id = change.get("asset_id")

            if asset_id not in self.orderbooks:
                continue

            book = self.orderbooks[asset_id]
            book["best_bid"] = float(change.get("best_bid"))
            book["best_ask"] = float(change.get("best_ask"))
            book["timestamp"] = data.get("timestamp")

            # 检查套利机会
            self.check_arbitrage_opportunity(asset_id)

    def check_arbitrage_opportunity(self, asset_id):
        """检查套利机会"""
        # 找到包含这个token的市场
        target_market = None
        for market_slug, market_data in self.markets_data.items():
            if asset_id in market_data["token_ids"]:
                target_market = market_data
                break

        if not target_market:
            return

        # 检查是否是Yes token
        if asset_id != target_market["yes_token"]:
            return

        # 获取Yes token的订单簿
        yes_book = self.orderbooks.get(asset_id)
        if not yes_book or not yes_book.get("best_ask"):
            return

        # 检查Yes概率是否达到0.8
        yes_probability = yes_book["best_ask"]
        if yes_probability < 0.8:
            return

        # 获取No token的订单簿
        no_token = target_market["no_token"]
        no_book = self.orderbooks.get(no_token)
        if not no_book or not no_book.get("best_ask"):
            logger.warning(f"⚠️ No token {no_token[:8]}... 没有订单簿数据")
            return

        # 检查是否已经有持仓
        if no_token in self.positions:
            logger.info(f"📊 No token {no_token[:8]}... 已有持仓，跳过")
            return

        # 执行套利交易
        self.execute_arbitrage_trade(
            target_market, yes_probability, no_book["best_ask"]
        )

    def execute_arbitrage_trade(self, market_data, yes_probability, no_ask_price):
        """执行套利交易"""
        market_slug = None
        for slug, data in self.markets_data.items():
            if data == market_data:
                market_slug = slug
                break

        no_token = market_data["no_token"]

        try:
            logger.info(f"🚀 发现套利机会!")
            logger.info(f"📊 市场: {market_slug}")
            logger.info(f"📈 Yes概率: {yes_probability:.4f} (>= 0.8)")
            logger.info(f"📉 No价格: {no_ask_price:.4f}")
            logger.info(f"💰 买入No token: {no_token[:8]}...")

            order_args = MarketOrderArgs(
                token_id=no_token,
                amount=self.order_amount,
                side=BUY,
            )

            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                logger.info(f"✅ 套利交易成功: {resp}")
                order_id = resp.get("orderID")
                volume = self.order_amount / no_ask_price

                # 记录持仓
                self.positions[no_token] = {
                    "volume": volume,
                    "amount": self.order_amount,
                    "entry_price": no_ask_price,
                    "yes_probability": yes_probability,
                    "market_slug": market_slug,
                    "timestamp": int(time.time() * 1000),
                }

                self.trade_history.append(
                    {
                        "action": "ARBITRAGE_BUY",
                        "market_slug": market_slug,
                        "no_token": no_token,
                        "yes_token": market_data["yes_token"],
                        "order_id": order_id,
                        "no_price": no_ask_price,
                        "yes_probability": yes_probability,
                        "volume": volume,
                        "amount": self.order_amount,
                        "timestamp": int(time.time() * 1000),
                    }
                )

            else:
                logger.error(f"❌ 套利交易失败: {resp}")

        except Exception as e:
            logger.error(f"❌ 执行套利交易错误: {e}")

    def on_error(self, ws, error):
        """WebSocket 错误回调"""
        logger.error(f"❌ WebSocket 错误: {error}")

    def on_close(self, ws, close_status_code, close_msg):
        """WebSocket 关闭回调"""
        logger.warning(f"⚠️ WebSocket 连接关闭: {close_status_code} - {close_msg}")

        if (
            self.should_reconnect
            and self.reconnect_attempts < self.max_reconnect_attempts
        ):
            self.reconnect_attempts += 1
            delay = min(
                self.base_reconnect_delay * (2**self.reconnect_attempts),
                self.max_reconnect_delay,
            )
            logger.info(f"🔄 {delay}秒后尝试重连... (第{self.reconnect_attempts}次)")
            time.sleep(delay)
            self.connect_websocket()
            self.run()

    def run(self):
        """运行机器人"""
        if not self.get_event_markets():
            logger.error("❌ 无法获取事件市场数据，退出")
            return

        self.running = True
        self.connect_websocket()

        try:
            self.ws.run_forever()
        except KeyboardInterrupt:
            logger.info("🛑 收到停止信号")
            self.stop()

    def stop(self):
        """停止机器人"""
        self.running = False
        self.should_reconnect = False
        if self.ws:
            self.ws.close()
        logger.info("🛑 机器人已停止")

    def get_status(self):
        """获取机器人状态"""
        return {
            "event_slug": self.event_slug,
            "markets_count": len(self.markets_data),
            "positions_count": len(self.positions),
            "trades_count": len(self.trade_history),
            "running": self.running,
        }


def main():
    """主函数"""
    # 配置事件slug
    event_slug = "nobel-peace-prize-winner-2025"  # 可以修改为其他事件
    order_amount = 1.0  # 每次交易金额

    logger.info(f"🚀 启动单事件套利机器人")
    logger.info(f"📊 监控事件: {event_slug}")
    logger.info(f"💰 交易金额: ${order_amount}")

    # 创建并运行机器人
    bot = OneEventArbitrageBot(event_slug, order_amount)

    try:
        bot.run()
    except KeyboardInterrupt:
        logger.info("🛑 程序被用户中断")
    finally:
        bot.stop()
        logger.info("📊 最终状态:", bot.get_status())


if __name__ == "__main__":
    main()
