"""
Polymarket Auto Trading Bot
基于WebSocket监听订单簿信息，执行自动买卖策略
"""

from http import client
from websocket import WebSocketApp
import json
import time
import logging
import pandas as pd
import os
import threading
from datetime import datetime
import pytz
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

file_handler = logging.FileHandler(f"{LOG_DIR}/polymarket_ab.log")
file_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[stream_handler, file_handler],
)
logger = logging.getLogger(__name__)


class PolymarketAutoTrader:
    def __init__(self, ws_url, token_ids, order_amount=1.0, event_name="default"):
        """
        初始化自动交易机器人

        Args:
            ws_url: WebSocket URL
            token_ids: 要监听的 token ID 列表
            order_amount: 固定交易金额
            event_name: 事件名称，用于区分不同的交易实例
        """
        self.ws_url = ws_url
        self.token_ids = token_ids
        self.order_amount = order_amount
        self.event_name = event_name

        # 订单簿存储 {token_id: {"bids": [...], "asks": [...], "timestamp": "..."}}
        self.orderbooks = {}

        # 持仓记录 {token_id: {"position": float, "entry_price": float, "timestamp": str}}
        self.positions = {}

        # 交易记录
        self.trade_history = []

        # 历史挂单数据记录 - 每个token_id独立存储
        self.orderbook_history = {token_id: [] for token_id in token_ids}

        # 数据保存配置
        self.data_save_interval = 300  # 5分钟保存一次数据
        self.last_save_time = time.time()
        self.data_dir = os.path.join(LOG_DIR, "orderbook_data")
        os.makedirs(self.data_dir, exist_ok=True)

        # 初始化 Polymarket 客户端
        self.client = ClobClient(
            "https://clob.polymarket.com",
            key=POLY_PRIVATE_KEY,
            chain_id=137,
            signature_type=1,
            funder=PROXY_ADDRESS,
        )
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

        # WebSocket 连接
        self.ws = None
        self.running = False

        # 重连配置
        self.max_reconnect_attempts = 10  # 最大重连次数
        self.base_reconnect_delay = 5  # 基础重连延迟（秒）
        self.max_reconnect_delay = 60  # 最大重连延迟（秒）
        self.reconnect_attempts = 0
        self.should_reconnect = True

        logger.info(f"🤖 Auto Trader Initialized for event: {event_name}")
        logger.info(f"📊 Monitoring {len(token_ids)} tokens for {event_name}")
        logger.info(f"💰 Order amount: ${order_amount}")
        logger.info(f"🎯 Buy trigger: ask >= 0.8")
        logger.info(f"🛑 Stop loss: bid < 0.5")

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
        logger.info(f"✅ WebSocket connected for event: {self.event_name}")

        # 重置重连计数器
        self.reconnect_attempts = 0

        # 订阅市场数据
        subscribe_msg = {"assets_ids": self.token_ids, "type": "market"}
        ws.send(json.dumps(subscribe_msg))
        logger.info(
            f"📡 Subscribed to {len(self.token_ids)} tokens for {self.event_name}"
        )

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
            logger.error(f"❌ [{self.event_name}] Failed to parse message: {message}")
        except Exception as e:
            logger.error(f"❌ [{self.event_name}] Error processing message: {e}")

    def process_message(self, data: dict):
        """处理单个消息"""
        event_type = data.get("event_type")

        if event_type == "book":
            self.handle_book_update(data)
        elif event_type == "price_change":
            self.handle_price_change(data)
        elif event_type == "last_trade_price":
            self.handle_trade(data)

    def handle_trade(self, data: dict):
        """处理交易事件"""
        asset_id = data.get("asset_id")
        if asset_id not in self.token_ids:
            return
        logger.info(f"💹 [{self.event_name}] {asset_id[:8]}... Trade {data}")
        # {
        #     "asset_id": "114122071509644379678018727908709560226618148003371446110114509806601493071694",
        #     "event_type": "last_trade_price",
        #     "fee_rate_bps": "0",
        #     "market": "0x6a67b9d828d53862160e470329ffea5246f338ecfffdf2cab45211ec578b0347",
        #     "price": "0.456",
        #     "side": "BUY",
        #     "size": "219.217767",
        #     "timestamp": "1750428146322",
        # }

    def handle_book_update(self, data: dict):
        """处理完整订单簿更新"""
        asset_id = data.get("asset_id")
        if asset_id not in self.token_ids:
            return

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
            book["best_bid"] = float(book["bids"][0]["price"])
        else:
            book["best_bid"] = None

        # 记录订单簿历史数据
        self.record_orderbook_snapshot(asset_id, book)

        logger.info(f"[{self.event_name}] book update: {book}")

    def handle_price_change(self, data: dict):
        """处理价格变化事件"""
        market = data.get("market")
        price_changes = data.get("price_changes", [])

        for change in price_changes:
            asset_id = change.get("asset_id")
            if asset_id not in self.token_ids:
                continue

            book = self.orderbooks[asset_id]
            book["best_bid"] = float(change.get("best_bid"))
            book["best_ask"] = float(change.get("best_ask"))
            book["timestamp"] = data.get("timestamp")

            # 更新订单簿
            self.update_orderbook_from_price_change(asset_id, change)

            self.record_orderbook_snapshot(asset_id, book)

            # 检查交易信号
            self.check_trading_signals(asset_id)

    def update_orderbook_from_price_change(self, asset_id, change):
        """根据价格变化更新本地订单簿"""
        if asset_id not in self.orderbooks:
            return

        logger.info(f"💹 [{self.event_name}] {asset_id[:8]}... Price Change {change}")
        side = change.get("side")
        price = change.get("price")
        size = change.get("size")

        book = self.orderbooks[asset_id]

        if side == "BUY":
            # 更新买单
            self.update_book_side(book["bids"], price, size)
        elif side == "SELL":
            # 更新卖单
            self.update_book_side(book["asks"], price, size)

    def update_book_side(self, orders, price, size):
        """更新订单簿的一侧（买单或卖单）"""
        # 查找是否存在该价格级别
        for i, order in enumerate(orders):
            if order["price"] == price:
                if float(size) == 0:
                    # 移除该价格级别
                    orders.pop(i)
                else:
                    # 更新数量
                    orders[i]["size"] = size
                return

        # 如果不存在且数量不为0，添加新价格级别
        if float(size) > 0:
            orders.append({"price": price, "size": size})
            # 按价格排序
            orders.sort(key=lambda x: float(x["price"]), reverse=True)

    def check_trading_signals(self, asset_id):
        """检查交易信号"""
        if asset_id not in self.orderbooks:
            return

        book = self.orderbooks[asset_id]

        # 获取最优买卖价
        best_bid = book["best_bid"]
        best_ask = book["best_ask"]
        spread = best_ask - best_bid

        if best_bid is None or best_ask is None:
            return

        logger.info(
            f"💹 [{self.event_name}] {asset_id[:8]}... Best Bid: {best_bid} vol:{book['bids'][0]['size']}, Best Ask: {best_ask} vol:{book['asks'][-1]['size']}"
        )

        # 检查开仓信号：最优ask >= 0.8 且没有持仓
        if best_ask >= 0.95 and asset_id not in self.positions and spread < 0.05:
            self.execute_buy_order(asset_id)

        # 检查平仓信号：最优bid < 0.5 且有持仓
        if best_ask < 0.5 and asset_id in self.positions:
            self.execute_sell_order(asset_id)
        # 如果流动性不足，可能出现反复来回交易的情况。比如订单铺只有0.9-0.1

    def execute_buy_order(self, token_id):
        """执行买单开仓"""
        book = self.orderbooks[token_id]

        # 获取最优买卖价
        best_bid = book["best_bid"]
        best_ask = book["best_ask"]
        try:
            logger.info(
                f"🚀 [{self.event_name}] BUYING {token_id[:8]}... at ask {best_ask}"
            )

            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=self.order_amount,  # 固定金额
                side=BUY,
            )

            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                logger.info(f"✅ [{self.event_name}] BUY ORDER SUCCESS: {resp}")
                order_id = resp.get("orderID")
                amount = self.order_amount
                volume = amount / best_ask
                book_time = int(book["timestamp"])
                real_time = int(time.time() / 1000)
                # 记录持仓
                self.positions[token_id] = {
                    "volume": volume,
                    "amount": amount,
                    "entry_price": best_ask,
                    "timestamp": book_time,
                    "real_time": real_time,
                }

                self.trade_history.append(
                    {
                        "action": "BUY",
                        "token_id": token_id,
                        "order_id": order_id,
                        "price": best_ask,
                        "volume": volume,
                        "amount": amount,
                        "entry_price": best_ask,
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "timestamp": book_time,
                        "real_time": real_time,
                    }
                )

            else:
                logger.error(f"❌ [{self.event_name}] BUY ORDER FAILED: {resp}")

        except Exception as e:
            logger.error(f"❌ [{self.event_name}] Error executing buy order: {e}")

    def execute_sell_order(self, token_id):
        """执行卖单平仓"""
        try:
            book = self.orderbooks[token_id]
            best_bid = book["best_bid"]
            best_ask = book["best_ask"]
            position = self.positions.get(token_id)
            if not position:
                return

            logger.info(
                f"🔻 [{self.event_name}] SELLING {token_id[:8]}... at bid {best_bid}"
            )
            logger.info(
                f"📊 [{self.event_name}] Entry: {position['entry_price']}, Current: {best_bid}"
            )

            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=position["volume"],  # 卖出全部持仓
                side=SELL,
            )

            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                logger.info(f"✅ [{self.event_name}] SELL ORDER SUCCESS: {resp}")
                order_id = resp.get("orderID")
                volume = position["volume"]
                pre_amount = position["amount"]
                amount = volume * best_bid
                book_time = int(book["timestamp"])
                real_time = int(time.time() / 1000)
                self.trade_history.append(
                    {
                        "action": "SELL",
                        "token_id": token_id,
                        "order_id": order_id,
                        "price": best_bid,
                        "volume": volume,
                        "amount": amount,
                        "pre_amount": pre_amount,
                        "entry_price": position["entry_price"],
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "timestamp": book_time,
                        "real_time": real_time,
                    }
                )
                # 移除持仓
                del self.positions[token_id]
            else:
                logger.error(f"❌ [{self.event_name}] SELL ORDER FAILED: {resp}")

        except Exception as e:
            logger.error(f"❌ [{self.event_name}] Error executing sell order: {e}")

    def record_orderbook_snapshot(self, asset_id, book):
        """记录完整订单簿快照"""
        try:
            # 确保该 asset_id 在历史记录中
            if asset_id not in self.orderbook_history:
                self.orderbook_history[asset_id] = []

            timestamp = int(book["timestamp"])

            # 记录买卖前三档数据
            top_bids = book["bids"][:3] if len(book["bids"]) >= 3 else book["bids"]
            top_asks = book["asks"][-3:] if len(book["asks"]) >= 3 else book["asks"]

            snapshot = {
                "timestamp": timestamp,
                "datetime": datetime.fromtimestamp(timestamp / 1000),
                "asset_id": asset_id,
                "event_name": self.event_name,
                "event_type": "book_snapshot",
                "spread": (
                    book["best_ask"] - book["best_bid"]
                    if book["best_ask"] and book["best_bid"]
                    else None
                ),
            }

            # 添加买卖前三档数据
            for i, bid in enumerate(top_bids):
                snapshot[f"bid_{i+1}_price"] = float(bid["price"])
                snapshot[f"bid_{i+1}_size"] = float(bid["size"])

            for i, ask in enumerate(top_asks):
                snapshot[f"ask_{i+1}_price"] = float(ask["price"])
                snapshot[f"ask_{i+1}_size"] = float(ask["size"])

            self.orderbook_history[asset_id].append(snapshot)

            # 检查是否需要保存数据
            self.check_and_save_data()

        except Exception as e:
            logger.error(f"❌ Error recording orderbook snapshot: {e}")

    def check_and_save_data(self):
        """检查并保存数据到文件"""
        current_time = time.time()
        if current_time - self.last_save_time >= self.data_save_interval:
            self.save_data_to_files()
            self.last_save_time = current_time

    def save_data_to_files(self):
        """保存数据到 Parquet 文件 - 每个 token_id 单独文件，并保存trade数据"""
        try:
            logger.info(f"💾 Saving data to files...")
            # 保存每个 token_id 的订单簿数据
            for asset_id, history_list in self.orderbook_history.items():
                if not history_list:  # 如果没有数据则跳过
                    continue

                # 使用 {event_name}__{asset_id} 格式命名
                orderbook_file = os.path.join(
                    self.data_dir, f"{self.event_name}__{asset_id}.parquet"
                )

                # 将当前历史数据转换为 DataFrame
                df_current = pd.DataFrame(history_list)

                # 如果文件已存在，追加数据
                if os.path.exists(orderbook_file):
                    existing_df = pd.read_parquet(orderbook_file)
                    combined_df = pd.concat(
                        [existing_df, df_current], ignore_index=True
                    )
                else:
                    combined_df = df_current

                combined_df.to_parquet(orderbook_file, index=False)
                logger.info(
                    f"💾 Saved {len(history_list)} orderbook snapshots for {asset_id[:8]}... to {orderbook_file}"
                )

                # 清空该 token_id 的历史数据
                self.orderbook_history[asset_id] = []

            # 保存trade数据
            if self.trade_history:
                trades_file = os.path.join(self.data_dir, "trades.parquet")
                df_trades = pd.DataFrame(self.trade_history)
                if not df_trades.empty:
                    if os.path.exists(trades_file):
                        existing_trades = pd.read_parquet(trades_file)
                        combined_trades = pd.concat(
                            [existing_trades, df_trades], ignore_index=True
                        )
                    else:
                        combined_trades = df_trades
                    combined_trades.to_parquet(trades_file, index=False)
                    logger.info(f"💾 Saved {len(df_trades)} trades to {trades_file}")
                    # 清空trade历史
                    self.trade_history = []

        except Exception as e:
            logger.error(f"❌ Error saving data to files: {e}")

    def on_error(self, ws, error):
        """WebSocket 错误处理"""
        logger.error(f"❌ [{self.event_name}] WebSocket Error: {error}")

    def on_close(self, ws, close_status_code, close_msg):
        """WebSocket 关闭处理"""
        logger.info(
            f"🔌 [{self.event_name}] WebSocket Closed: {close_status_code} - {close_msg}"
        )
        self.running = False

    def print_status(self):
        """打印状态信息"""
        if len(self.trade_history) == 0:
            return

        status_msg = []
        status_msg.append("=" * 50)
        status_msg.append("📊 TRADING STATUS")
        status_msg.append("=" * 50)

        status_msg.append(f"📈 Active Positions: {len(self.positions)}")
        for token_id, pos in self.positions.items():
            status_msg.append(
                f"  {token_id[:8]}... Entry: {pos['entry_price']:.3f}, Amount: {pos['position']:.2f}"
            )

        status_msg.append(f"📋 Trade History: {len(self.trade_history)} trades")
        if self.trade_history:
            recent_trades = self.trade_history[-3:]  # 显示最近3笔交易
            for trade in recent_trades:
                pnl_str = f", PnL: {trade['pnl']:.4f}" if "pnl" in trade else ""
                status_msg.append(
                    f"  {trade['action']} {trade['token_id'][:8]}... @ {trade['price']:.3f}{pnl_str}"
                )

        status_msg.append("=" * 50)

        # 使用 logger 输出状态信息
        for msg in status_msg:
            logger.info(msg)

    def start(self):
        """启动交易机器人"""
        logger.info(f"🚀 [{self.event_name}] Starting Polymarket Auto Trader...")

        while True:
            try:
                # 重置重连计数器
                self.reconnect_attempts = 0
                self.running = True
                self.should_reconnect = True

                # 启动状态打印线程
                # threading.Thread(target=self.status_loop, daemon=True).start()

                # 连接 WebSocket
                self.connect_websocket()
                self.ws.run_forever()

            except KeyboardInterrupt:
                logger.warning("\n⚠️  Interrupted by user")
                break
            except Exception as e:
                logger.error(f"❌ Unexpected error: {e}")
                if not self.should_reconnect:
                    break

            # 如果到达这里，说明连接断开了
            if not self.should_reconnect:
                logger.info("🛑 停止重连，程序退出")
                break

            # 尝试重连
            if self.reconnect_attempts >= self.max_reconnect_attempts:
                logger.error(
                    f"❌ 已达到最大重连次数 ({self.max_reconnect_attempts})，停止重连"
                )
                break

            self.reconnect_attempts += 1

            # 计算指数退避延迟
            delay = min(
                self.base_reconnect_delay * (2 ** (self.reconnect_attempts - 1)),
                self.max_reconnect_delay,
            )

            logger.info(
                f"🔄 尝试重连 ({self.reconnect_attempts}/{self.max_reconnect_attempts})，等待 {delay} 秒..."
            )

            time.sleep(delay)

    def status_loop(self):
        """状态打印循环"""
        while self.running:
            time.sleep(300)  # 每5分钟打印一次状态
            self.print_status()

    def stop(self):
        """停止交易机器人"""
        logger.info(f"🛑 [{self.event_name}] Stopping Auto Trader...")
        self.running = False
        self.should_reconnect = False  # 停止重连

        # 保存剩余数据
        if any(history for history in self.orderbook_history.values()):
            logger.info("💾 Saving remaining data before shutdown...")
            self.save_data_to_files()

        if self.ws:
            self.ws.close()


def run_trader_for_event(event_name, markets, ws_url, order_amount=1.0):
    """
    为单个事件运行交易机器人

    Args:
        event_name: 事件名称
        markets: 该事件下的市场字典
        ws_url: WebSocket URL
        order_amount: 交易金额
    """
    # 获取该事件下所有token IDs
    token_ids = [token_id for token_ids in markets.values() for token_id in token_ids]

    logger.info(
        f"🎯 Starting trader for event: {event_name} with {len(token_ids)} tokens"
    )

    # 创建该事件的交易机器人
    trader = PolymarketAutoTrader(
        ws_url=ws_url,
        token_ids=token_ids,
        order_amount=order_amount,
        event_name=event_name,
    )

    try:
        trader.start()
    except Exception as e:
        logger.error(f"❌ [{event_name}] Unexpected error: {e}")
        trader.stop()


if __name__ == "__main__":
    # 配置参数
    ws_url = "wss://ws-subscriptions-clob.polymarket.com"
    # seriese = {
    #     "mlb": {
    #         "mlb-sea-det-2025-10-07": {
    #             "mlb-sea-det-2025-10-07": [
    #                 "2428389046001803369678680398232525912239782402621047638284504296695158686854",
    #                 "8160041972881634195493215548691455694349815892661527130382665057988491952123",
    #             ]
    #         },
    #         "mlb-tor-nyy-2025-10-07": {
    #             "mlb-tor-nyy-2025-10-07": [
    #                 "24816273163822499732834688075852112556483728384429860989451349088278397686372",
    #                 "91162585019703887535429898148147134190041866211761927948851576783066373305057",
    #             ]
    #         },
    #         "mlb-sea-det-2025-10-08": {
    #             "mlb-sea-det-2025-10-08": [
    #                 "1028769977162516877865634304854605627697614982746081619476824270790194477460",
    #                 "113913553049803341523008561496900706861582099512763797450723605431426626395353",
    #             ]
    #         },
    #         "mlb-mil-chc-2025-10-08": {
    #             "mlb-mil-chc-2025-10-08": [
    #                 "91833992747838488528567439693067015231014605991387718086262537241393579716861",
    #                 "79843972592013595685247268036109581489975413993372212960494465463119232809029",
    #             ]
    #         },
    #         "mlb-tor-nyy-2025-10-08": {
    #             "mlb-tor-nyy-2025-10-08": [
    #                 "8445045893737726570964944469966739776282549610683854376656088968873218231160",
    #                 "73616826951898559188579087984074945960163738692551852726667500529856099560507",
    #             ]
    #         },
    #         "mlb-phi-lad-2025-10-08": {
    #             "mlb-phi-lad-2025-10-08": [
    #                 "104746526250325023769698687879382992544059357109354201346073285835921574046555",
    #                 "36884797838926172058422212017795464824967446792998051667303870797414861410251",
    #             ]
    #         },
    #     },
    #     "nhl": {
    #         "nhl-chi-fla-2025-10-07": {
    #             "nhl-chi-fla-2025-10-07": [
    #                 "17187095554089503515001673653368350660588361834401935196264723690117334907584",
    #                 "76562148424883018829530096286788040721845054464703697860555215793718002813962",
    #             ]
    #         },
    #         "nhl-pit-nyr-2025-10-07": {
    #             "nhl-pit-nyr-2025-10-07": [
    #                 "112245516208749831332918984791676797852505329324000125597418145354183633077307",
    #                 "1837703536122373035602600984864870230372440981054951753378808850663248717099",
    #             ]
    #         },
    #         "nhl-col-la-2025-10-07": {
    #             "nhl-col-la-2025-10-07": [
    #                 "62569018153845366610636257272075529905282199611851354847576135816606939405408",
    #                 "99834831188586843097460406055695097220466830521933509430886062954160538335981",
    #             ]
    #         },
    #         "nhl-mon-tor-2025-10-08": {
    #             "nhl-mon-tor-2025-10-08": [
    #                 "10660081605171384692439846999217828825998225446557092600258990950707424189371",
    #                 "41154351704202839377133746842059342602686669643550486965820632702136055346412",
    #             ]
    #         },
    #         "nhl-bos-was-2025-10-08": {
    #             "nhl-bos-was-2025-10-08": [
    #                 "44828218274686053879723316338489710683293753357717957903321570123455625787079",
    #                 "82667790338990019819263194296257318335924606920543274047276180108883217127845",
    #             ]
    #         },
    #         "nhl-la-veg-2025-10-08": {
    #             "nhl-la-veg-2025-10-08": [
    #                 "12676760324096003471355818079056527642417528912759102808038211535787948362146",
    #                 "24624000000671318278518323604626806212075581052936421816277831162676924835524",
    #             ]
    #         },
    #         "nhl-cgy-edm-2025-10-08": {
    #             "nhl-cgy-edm-2025-10-08": [
    #                 "27525339635271426877620425329917556897422870394930717496820489910081083570963",
    #                 "52667314544112048741851636238226155552624909553945213257860278792372289555295",
    #             ]
    #         },
    #     },
    #     "nba": {
    #         "nba-chi-cle-2025-10-07": {
    #             "nba-chi-cle-2025-10-07": [
    #                 "64360374462942974452832049394269732003925514299258080377001575599050027587863",
    #                 "3619792710704182814008160688593885569631261198806253501423893854238135261242",
    #             ]
    #         },
    #         "nba-sas-mia-2025-10-08": {
    #             "nba-sas-mia-2025-10-08": [
    #                 "97461411315738355520485634074539254327310317416545931815790614470335327173667",
    #                 "75930051540124479333092921526642073291060490046055760342521134339137207237799",
    #             ]
    #         },
    #         "nba-uta-hou-2025-10-08": {
    #             "nba-uta-hou-2025-10-08": [
    #                 "60342165658372097888891098298708182101089086977948346628629283966081139914662",
    #                 "4345152871427074551253537976352259781265713975843245383697876893497229779855",
    #             ]
    #         },
    #         "nba-bos-mem-2025-10-08": {
    #             "nba-bos-mem-2025-10-08": [
    #                 "22902576551852271405978214125038117124334585945959297948518392514696240352685",
    #                 "98851938527010121735336458043358964455314801797575089837890246074080660427375",
    #             ]
    #         },
    #         "nba-por-gsw-2025-10-08": {
    #             "nba-por-gsw-2025-10-08": [
    #                 "64789826716731071251526384905475007835948300675959758511950933917509019505222",
    #                 "109984675063959624007660916112322482729516769176301233298501027303773062170842",
    #             ]
    #         },
    #         "nba-tor-sac-2025-10-08": {
    #             "nba-tor-sac-2025-10-08": [
    #                 "49049733961956364409388568060897033222772227170040861543566626765584024157261",
    #                 "62335506282832758130005258258789709646648616078306939127143602828134461276626",
    #             ]
    #         },
    #     },
    # }
    {
        "nobel-peace-prize-winner-2025": {
            "will-donald-trump-win-the-nobel-peace-prize-in-2025": [
                "41582394514006358283904977545426180704223421959888008554250490906601013285995",
                "61701647684316271630518857295341518197364692639393865227072172850649983253664",
            ],
            "will-person-k-win-the-nobel-peace-prize-in-2025": [
                "43146425113111737370219431432121609865832067691836950650088691421597773046414",
                "112327943196370983370824328081707539771079988427693273415874787182668968213551",
            ],
            "will-pope-leo-xiv-win-the-nobel-peace-prize-in-2025": [
                "61119649949988140907858631789249074777063783490179298742528144557010764554584",
                "15283458414931516998030698295018747517040694910027273837492069614153647212656",
            ],
            "will-yulia-navalnaya-win-the-nobel-peace-prize-in-2025": [
                "1537581576825635563815694463555335805660509337858114774037691442227224293436",
                "106111205062864156861922092204332471512671154399698963794308828267343216492829",
            ],
            "will-the-european-union-win-the-nobel-peace-prize-in-2025": [
                "53220203163556967236854555003403380172204156753484596677163188938831663217801",
                "3357863655122780222742919246423050883417299389508250647423012841416408273458",
            ],
            "will-julian-assange-win-the-nobel-peace-prize-in-2025": [
                "1758366499461417756676636274086064746547921122898082527412556296256302180019",
                "93035635139721531641829950827660058813647247559841394554688263484901297148606",
            ],
            "will-ursula-von-der-leyen-win-the-nobel-peace-prize-in-2025": [
                "113761205692698277078611451227876373903053427739018403700473085312187389409699",
                "87097534999666037421213947998651089688339784961223830909941287713024165575688",
            ],
            "will-greta-thunberg-win-the-nobel-peace-prize-in-2025": [
                "106748944651542012960080468417306080997333235693918018943094648751420006683705",
                "19494141297064188605727241566567696855200494876084228101379201832905565318790",
            ],
            "will-marco-rubio-win-the-nobel-peace-prize-in-2025": [
                "3614553277278443362178358489620115729571051027654534767365113086375063316047",
                "99500031010973958890877467425609899412428767959566261894658325368857601779536",
            ],
            "will-keir-starmer-win-the-nobel-peace-prize-in-2025": [
                "79114151260700120058961023026551532442301181285512199388619709695371973606353",
                "101451239668306379603186287523972623421756657087022267730454437914713802341681",
            ],
            "will-doctors-without-borders-mdecins-sans-frontires-win-the-nobel-peace-prize-in-2025": [
                "10103079109367431867552627331583724594396896699961599564483277730453465355937",
                "65639401412168966433260966280933352493275727229784426505421078066690383435031",
            ],
            "will-elon-musk-win-the-nobel-peace-prize-in-2025": [
                "104137296582239128469037855787887907480815394431593082604483177584247789662810",
                "33294039916252044027356797222399999513167768444620526622902605383426412004698",
            ],
            "will-person-q-win-the-nobel-peace-prize-in-2025": [
                "105522488399056787587473498593205741315558293522680257137145316708538491978209",
                "1387998158553194298088842587689412297462925513513102425545483292198833932082",
            ],
            "will-unrwa-win-the-nobel-peace-prize-in-2025": [
                "65685247213974910268843940985036610097793524714427035902071482411838276927847",
                "57755303139163509446511570834134831465398882933147733198017643051942841591880",
            ],
            "will-international-court-of-justice-win-the-nobel-peace-prize-in-2025": [
                "36100252016429235166971464852761174064397548983991672489459694709597066132434",
                "73984735279132835995800607992859335826780118808814312060861377250450659593959",
            ],
            "will-person-r-win-the-nobel-peace-prize-in-2025": [
                "50621158113262204817913133349004437202431630914817268525442850722721983669828",
                "103560763216496227443793934690168965445309430583291227276517913243447970785737",
            ],
            "will-antnio-guterres-win-the-nobel-peace-prize-in-2025": [
                "13619023306332991054361126939358145524805974193403981646690492059753274952048",
                "2088864207266674340149502142028667622202736588960658504992204073120496411034",
            ],
            "will-zuriel-oduwole-win-the-nobel-peace-prize-in-2025": [
                "8260669033052825328625151341470089720112398096776093401662165221201666290768",
                "100732452877946654951523880328758653328284090927355346625440589841745431315461",
            ],
            "will-person-i-win-the-nobel-peace-prize-in-2025": [
                "6337892271034595901491809494409889858228353520564531337107650855820933927804",
                "72893611822566845955678725947738875941983885457492377925798944768710656667997",
            ],
            "will-alexei-gorinov-win-the-nobel-peace-prize-in-2025": [
                "26938875808452222311999787873183173371819923513260364774280687993776446153263",
                "36644945406403266209910433262507898511175891664104030278932218814808132037469",
            ],
            "will-mara-corina-machado-win-the-nobel-peace-prize-in-2025": [
                "75406677405586796507165996816755205915219135539748390183994296030461533919844",
                "97086808654593962926257938662068923166271957549978936996637041103040300675718",
            ],
            "will-chow-hangtung-win-the-nobel-peace-prize-in-2025": [
                "66775274377569517467012872716566781826343902431561481534160913683029435698342",
                "65149344192553290364893277370963052892981530942443481803210763835777613431429",
            ],
            "will-volodymyr-zelensky-win-the-nobel-peace-prize-in-2025": [
                "108098622241514134887320883712925316573878360587556320381506923520619784587277",
                "2622775949210277720370200383680419212843549589064263467581060870008401712208",
            ],
            "will-person-n-win-the-nobel-peace-prize-in-2025": [
                "83421452469310189013284208978764880276782605489955569426236441427688776250205",
                "100259060257536252434904908192199370576496555405472306965879818665592118806071",
            ],
            "will-sudans-emergency-response-rooms-win-the-nobel-peace-prize-in-2025": [
                "107116721199986728544350515767850503452587196196155244928960253457980345255778",
                "54141977679316768170401915006170984666751988053332982834691482582147245612477",
            ],
            "will-mediterranean-sea-rescue-organizations-win-the-nobel-peace-prize-in-2025": [
                "114883260463905497736087260472456514586441582608897944939690381383053084748665",
                "39517508757524565270787090924586814818185672546367781913981185363461964792537",
            ],
            "will-person-h-win-the-nobel-peace-prize-in-2025": [
                "79253560186030999410175338805277640834412924051537448330432680410492686539621",
                "21255003197403124186314241753433805807404306950688069029071028152980485736168",
            ],
            "will-person-s-win-the-nobel-peace-prize-in-2025": [
                "61939246062873740185173711815614422419153764819962556543883226544394162842544",
                "55670829708900868298034410060237714640394218703511367633092746558224669085995",
            ],
            "will-person-j-win-the-nobel-peace-prize-in-2025": [
                "77817888494395096817151954476727507927727946849177919308236911395895684668378",
                "3455040948619875881926265138811430903905004733505034480484484251554661133274",
            ],
            "will-person-l-win-the-nobel-peace-prize-in-2025": [
                "112718295757144374472497380513213525377425425798351625290059804915406592436677",
                "76015194434214961707045824989722637867892624802919779094020927694025120817258",
            ],
            "will-person-m-win-the-nobel-peace-prize-in-2025": [
                "15511815443840219632948585095808012070010225613471579330616639103734091037776",
                "31683114660002150377369993738306893798863325100067464569566974202838100328524",
            ],
            "will-person-o-win-the-nobel-peace-prize-in-2025": [
                "26331436085129553593305924451840003472181667763931687366493829619224747320757",
                "60740356328683245328003566805477231957508079631289313345062718562427143801915",
            ],
            "will-person-p-win-the-nobel-peace-prize-in-2025": [
                "28630682905078128056949286283297261273135600938692354021486722311854934907964",
                "52670427398071784085865464064860086644254205517292711659168854602356950051062",
            ],
            "will-person-t-win-the-nobel-peace-prize-in-2025": [
                "9588013630146613952294100629185891728744155493193473675207585537031554709293",
                "18319709666835995836907642620431381828391675887034484435934179287222299135453",
            ],
            "will-someone-else-win-the-nobel-peace-prize-in-2025": [
                "54388680360207143252476483503635467034832738832383574838613539524810474899631",
                "47903720902392589197322096151707601233073818938276093007272248375093114012791",
            ],
        }
    }
    # 创建线程列表
    threads = []

    logger.info(f"🚀 Starting multi-threaded Polymarket Auto Trader...")

    # 为每个事件创建独立的线程和交易机器人
    for series_name, events in seriese.items():
        for event_name, markets in events.items():
            thread = threading.Thread(
                target=run_trader_for_event,
                args=(event_name, markets, ws_url, 1.0),  # 固定交易金额 $1
                name=f"Trader-{event_name}",
                daemon=True,
            )
            threads.append(thread)
            thread.start()
            logger.info(f"✅ Started thread for event: {event_name}")

    try:
        # 等待所有线程完成
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        logger.warning("⚠️ Interrupted by user, shutting down...")
    except Exception as e:
        logger.error(f"❌ Unexpected error in main: {e}")

        logger.info("🛑 All traders stopped")
