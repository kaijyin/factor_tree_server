"""
Polymarket Auto Trading Bot
基于WebSocket监听订单簿信息，执行自动买卖策略
"""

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
        if (
            best_ask >= 0.85
            and best_ask < 0.9
            and asset_id not in self.positions
            and spread < 0.05
        ):
            self.execute_buy_order(asset_id)

        # 检查平仓信号：最优bid < 0.5 且有持仓
        if best_ask < 0.7 and asset_id in self.positions:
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
                order_id = resp.get("orderID")
                # 获取订单详情
                order_info = self.client.get_order(order_id)
                if not order_info:
                    logger.error(f"❌ [{self.event_name}] BUY ORDER FAILED: {order_id}")
                    return

                volume = float(order_info.get("size_matched"))
                create_at = int(order_info.get("create_at"))
                price = float(order_info.get("price"))
                logger.info(f"✅ [{self.event_name}] BUY ORDER SUCCESS: {order_info}")

                # 记录持仓
                self.positions[token_id] = {
                    "volume": volume,
                    "entry_price": price,
                    "order_id": order_id,
                    "timestamp": create_at,
                }

                self.trade_history.append(
                    {
                        "action": "BUY",
                        "token_id": token_id,
                        "order_id": order_id,
                        "price": price,
                        "volume": volume,
                        "amount": price * volume,
                        "entry_price": price,
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "timestamp": create_at,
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
                order_id = resp.get("orderID")
                order_info = self.client.get_order(order_id)
                if not order_info:
                    logger.error(
                        f"❌ [{self.event_name}] SELL ORDER FAILED: {order_id}"
                    )
                    return
                logger.info(f"✅ [{self.event_name}] SELL ORDER SUCCESS: {order_info}")
                volume = float(order_info.get("size_matched"))
                create_at = int(order_info.get("create_at"))
                price = float(order_info.get("price"))
                self.trade_history.append(
                    {
                        "action": "SELL",
                        "token_id": token_id,
                        "order_id": order_id,
                        "price": price,
                        "volume": volume,
                        "amount": price * volume,
                        "entry_price": position["entry_price"],
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "timestamp": create_at,
                    }
                )

                logger.info(f"✅ [{self.event_name}] SELL ORDER SUCCESS: {order_info}")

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

                orderbook_file = os.path.join(self.data_dir, f"{asset_id}.parquet")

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
    seriese = {
        "nfl": {
            "nfl-min-cle-2025-10-05": {
                "nfl-min-cle-2025-10-05": [
                    "114204009666480126498598988068661353227729994027245908284047317118776729508729",
                    "10908343319126407968932702148879309494235373077392168587745165602266941461432",
                ]
            },
            "nfl-hou-bal-2025-10-05": {
                "nfl-hou-bal-2025-10-05": [
                    "56000475035677393741169956396668270570927932680177812249294140293966898530062",
                    "74928466038982974496277916249542527621753690874573143470912424816817426421451",
                ]
            },
            "nfl-mia-car-2025-10-05": {
                "nfl-mia-car-2025-10-05": [
                    "68084448308243719854246975871610051761968570728370447138871401970875442177757",
                    "41988137638825480143232426940096252208489260229549015478650197170228621021309",
                ]
            },
            "nfl-lv-ind-2025-10-05": {
                "nfl-lv-ind-2025-10-05": [
                    "39776529917489782886581316106515944976587782455677969594375604572831524328753",
                    "21125806582911629541029940823362691410160008963235247497826057305016310513957",
                ]
            },
            "nfl-nyg-no-2025-10-05": {
                "nfl-nyg-no-2025-10-05": [
                    "114832868348245885112365404037390104744342460282784068176484006931730443695975",
                    "103130443595162172275047538978280036809437782292294916724197145511024620322711",
                ]
            },
            "nfl-dal-nyj-2025-10-05": {
                "nfl-dal-nyj-2025-10-05": [
                    "99581089644756197688783501329166725654583008864074624095412304296206532899683",
                    "110525978396126803333520764889362777946712321304097972954781990176071960228670",
                ]
            },
            "nfl-den-phi-2025-10-05": {
                "nfl-den-phi-2025-10-05": [
                    "17787898615945523893776653810057373334098686515613177580132863982007299835402",
                    "7411363018045433213933430722609660984039709672589871156586147729351626667053",
                ]
            },
            "nfl-ten-ari-2025-10-05": {
                "nfl-ten-ari-2025-10-05": [
                    "86355235052701054740692936723992713083794043350392007631311135939576140535513",
                    "27504102811212409420235747630249931707512072583521299696475254136620432438179",
                ]
            },
            "nfl-tb-sea-2025-10-05": {
                "nfl-tb-sea-2025-10-05": [
                    "9961817888390398859475483082791074482132620461530312143029966060096630245314",
                    "101026406359014792393779674605712451820034926955592155274135651955495269049540",
                ]
            },
            "nfl-det-cin-2025-10-05": {
                "nfl-det-cin-2025-10-05": [
                    "73211925453625332905878592905157392584867495836885774163696629751940610869200",
                    "65306866271160019490660991993324508468948331092515834685576329018981419454893",
                ]
            },
            "nfl-was-lac-2025-10-05": {
                "nfl-was-lac-2025-10-05": [
                    "98775073924345141807959849038638998894506446045110644646254183793502890004910",
                    "56646628905326522147224335044221621963796891985427506525906651439181629945184",
                ]
            },
            "nfl-ne-buf-2025-10-05": {
                "nfl-ne-buf-2025-10-05": [
                    "24131474866636905497374003917758813726655931733512164150199971693679348477772",
                    "77826227285357185821961364902789089552629882868189037595035671685258168663678",
                ]
            },
            "nfl-kc-jax-2025-10-06": {
                "nfl-kc-jax-2025-10-06": [
                    "48796443692893205230111782877212155706069076666275568314621241534505572363580",
                    "27924733395446062545587979072749182408671191217777211201081876786090294186139",
                ]
            },
        },
        "mlb": {
            "mlb-nyy-tor-2025-10-05": {
                "mlb-nyy-tor-2025-10-05": [
                    "44606734599746162867838515599768277993680817892069981304672006469360794497115",
                    "89980934791257112061637637849986848038336261275329158055758700742533073168421",
                ]
            },
            "mlb-det-sea-2025-10-05": {
                "mlb-det-sea-2025-10-05": [
                    "68205604454591708941454210316648078771279952401097457795359514415857130129685",
                    "83302436909526826724509735137446586437883910462679601788865516788230433967472",
                ]
            },
        },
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
