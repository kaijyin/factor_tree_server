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
    def __init__(self, ws_url, token_ids, order_amount=1.0):
        """
        初始化自动交易机器人

        Args:
            ws_url: WebSocket URL
            token_ids: 要监听的 token ID 列表
            order_amount: 固定交易金额
        """
        self.ws_url = ws_url
        self.token_ids = token_ids
        self.order_amount = order_amount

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

        logger.info(f"🤖 Auto Trader Initialized")
        logger.info(f"📊 Monitoring {len(token_ids)} tokens")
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
        logger.info("✅ WebSocket connected")

        # 重置重连计数器
        self.reconnect_attempts = 0

        # 订阅市场数据
        subscribe_msg = {"assets_ids": self.token_ids, "type": "market"}
        ws.send(json.dumps(subscribe_msg))
        logger.info(f"📡 Subscribed to {len(self.token_ids)} tokens")

        # 启动心跳
        # threading.Thread(target=self.ping_loop, daemon=True).start()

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

        if event_type == "book":
            self.handle_book_update(data)
        elif event_type == "price_change":
            self.handle_price_change(data)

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
        book["bids"].sort(key=lambda x: float(x["price"]), reverse=True)
        book["asks"].sort(key=lambda x: float(x["price"]), reverse=True)
        book["best_ask"] = float(book["asks"][-1]["price"])
        book["best_bid"] = float(book["bids"][0]["price"])

        # 记录订单簿历史数据
        self.record_orderbook_snapshot(asset_id, book)

        logger.info(f"📖 Book updated for {asset_id[:8]}...")
        logger.info(f"initial book: {book}")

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

        logger.info(f"💹 {asset_id[:8]}... Price Change {change}")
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
            f"💹 {asset_id[:8]}... Best Bid: {best_bid} vol:{book['bids'][0]['size']}, Best Ask: {best_ask} vol:{book['asks'][-1]['size']}"
        )

        # 检查开仓信号：最优ask >= 0.8 且没有持仓
        if (
            best_ask >= 0.9
            and best_ask < 0.95
            and asset_id not in self.positions
            and spread < 0.05
        ):
            self.execute_buy_order(asset_id, best_ask)

        # 检查平仓信号：最优bid < 0.5 且有持仓
        # if best_bid < 0.75 and asset_id in self.positions and spread < 0.05:
        # self.execute_sell_order(asset_id, best_bid)
        if best_ask < 0.8 and asset_id in self.positions:
            self.execute_sell_order(asset_id, best_bid)
        # 如果流动性不足，可能出现反复来回交易的情况。比如订单铺只有0.9-0.1

    def execute_buy_order(self, token_id, current_ask):
        """执行买单开仓"""
        try:
            logger.info(f"🚀 BUYING {token_id[:8]}... at ask {current_ask}")

            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=self.order_amount,  # 固定金额
                side=BUY,
            )

            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                logger.info(f"✅ BUY ORDER SUCCESS: {resp}")
                # 记录持仓
                self.positions[token_id] = {
                    "position": self.order_amount,
                    "entry_price": current_ask,
                    "timestamp": time.time(),
                }

                self.trade_history.append(
                    {
                        "action": "BUY",
                        "token_id": token_id,
                        "price": current_ask,
                        "amount": self.order_amount,
                        "timestamp": int(time.time() * 1000),
                        "response": resp,
                    }
                )

            else:
                logger.error(f"❌ BUY ORDER FAILED: {resp}")

        except Exception as e:
            logger.error(f"❌ Error executing buy order: {e}")

    def execute_sell_order(self, token_id, current_bid):
        """执行卖单平仓"""
        try:
            position = self.positions.get(token_id)
            if not position:
                return

            logger.info(f"🔻 SELLING {token_id[:8]}... at bid {current_bid}")
            logger.info(f"📊 Entry: {position['entry_price']}, Current: {current_bid}")

            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=self.order_amount,  # 卖出全部持仓
                side=SELL,
            )

            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                self.trade_history.append(
                    {
                        "action": "SELL",
                        "token_id": token_id,
                        "price": current_bid,
                        "amount": self.order_amount,
                        "entry_price": position["entry_price"],
                        "timestamp": int(time.time() * 1000),
                        "response": resp,
                    }
                )

                logger.info(f"✅ SELL ORDER SUCCESS: {resp}")

                # 移除持仓
                del self.positions[token_id]
            else:
                logger.error(f"❌ SELL ORDER FAILED: {resp}")

        except Exception as e:
            logger.error(f"❌ Error executing sell order: {e}")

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
                "spread": book["best_ask"] - book["best_bid"],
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

    def ping_loop(self):
        """心跳循环"""
        while self.running:
            try:
                if self.ws:
                    self.ws.send("PING")
                time.sleep(10)
            except Exception as e:
                logger.error(f"❌ Ping error: {e}")
                break

    def on_error(self, ws, error):
        """WebSocket 错误处理"""
        logger.error(f"❌ WebSocket Error: {error}")

    def on_close(self, ws, close_status_code, close_msg):
        """WebSocket 关闭处理"""
        logger.info(f"🔌 WebSocket Closed: {close_status_code} - {close_msg}")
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
        logger.info("🚀 Starting Polymarket Auto Trader...")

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
        logger.info("🛑 Stopping Auto Trader...")
        self.running = False
        self.should_reconnect = False  # 停止重连

        # 保存剩余数据
        if any(history for history in self.orderbook_history.values()):
            logger.info("💾 Saving remaining data before shutdown...")
            self.save_data_to_files()

        if self.ws:
            self.ws.close()


if __name__ == "__main__":
    # 配置参数
    ws_url = "wss://ws-subscriptions-clob.polymarket.com"
    events = {
        "sea-laz-tor-2025-10-04": {
            "sea-laz-tor-2025-10-04-laz": [
                "95825963481727049331776320447593033365556987770171514847660507238467083825461",
            ],
            "sea-laz-tor-2025-10-04-draw": [
                "36997623660309719475850175046266720057739222540716398280203803275287041530383",
            ],
            "sea-laz-tor-2025-10-04-tor": [
                "91278563276117500913472930738056500873436224988354875479075649574501959288321",
            ],
        },
        "sea-par-lec-2025-10-04": {
            "sea-par-lec-2025-10-04-par": [
                "95607504530448860150133530246308802701336774406206446691306444978302803551462",
            ],
            "sea-par-lec-2025-10-04-draw": [
                "54366406578884857423731678085005907049345103927798308368788554188984347391973",
            ],
            "sea-par-lec-2025-10-04-lec": [
                "91752182638964517819465775688653106256608862148065311652308646936209859359373",
            ],
        },
        "bun-wer-pau-2025-10-04": {
            "bun-wer-pau-2025-10-04-wer": [
                "32325295787441935710671810569834178292896164536565023013328048611431027909326",
            ],
            "bun-wer-pau-2025-10-04-draw": [
                "40294047571085894437482622454188830007745190231436025211323416461497914742278",
            ],
            "bun-wer-pau-2025-10-04-pau": [
                "27462018146284505922686605242855303121123139167088165916441718830236459001045",
            ],
        },
        "epl-che-liv-2025-10-04": {
            "epl-che-liv-2025-10-04-che": [
                "98181111600714170239829303244640077707662755846579081192126466839113111836853",
            ],
            "epl-che-liv-2025-10-04-draw": [
                "37941357739769460609493997767765829741909450693334356844815642832557154008751",
            ],
            "epl-che-liv-2025-10-04-liv": [
                "79418484782120544857980311401180508222172098770942324883717879862777107795014",
            ],
        },
        "nba-nyk-phi-2025-10-04": {
            "nba-nyk-phi-2025-10-04": [
                "101119739577923088401009729312103595091847643302958122094354067385502980464729",
            ],
            "nba-nyk-phi-2025-10-04-spread-away-7pt5": [
                "69793138803161206240362252701629311937713880491574854109904008763047602187596",
            ],
            "nba-nyk-phi-2025-10-04-total-217pt5": [
                "45843904422192319409445743075700707585675371391047216927528362451695522914754",
            ],
        },
        "fl1-met-olm-2025-10-04": {
            "fl1-met-olm-2025-10-04-met": [
                "1638394864399583084670665922034220151218954001004484589801105832521909875027",
            ],
            "fl1-met-olm-2025-10-04-draw": [
                "113152638884933171883787698156676080504445792837882406647204860304092636558468",
            ],
            "fl1-met-olm-2025-10-04-olm": [
                "55305942527150722199777716332476225799022654837396551000705306375419562766060",
            ],
        },
        "lal-rea-vil-2025-10-04": {
            "lal-rea-vil-2025-10-04-rea": [
                "77260389178071971110157981569402403358986792593459174852093840172036975109115",
                "10200222046279562698938005948302618081354617969113758399255255636839375798632",
            ],
            "lal-rea-vil-2025-10-04-draw": [
                "14975778453056112200070344067093346037896825172276041791547645541598866572169",
                "35757487005738908601446740964773380939685028904043259028292676054520633671609",
            ],
            "lal-rea-vil-2025-10-04-vil": [
                "45050225046473891053555812838530798938772397386194019689403830867727799330691",
                "57922309354097846230308828589076488379900703731647036882645646416538009263075",
            ],
        },
        "mlb-chc-mil-2025-10-04": {
            "mlb-chc-mil-2025-10-04": [
                "100147048725319249455559461107573839106441968055651039542407753996097028921440",
                "26207320991054181067051884694840036225524558200687598678378132069286612090887",
            ],
            "mlb-chc-mil-2025-10-04-spread-home-1pt5": [
                "8044580626150387893642502514027772675959934568296481222910215427808952419400",
                "44930671182532786660132466075942695444440695169034933465309051504914396163284",
            ],
            "mlb-chc-mil-2025-10-04-total-7pt5": [
                "26601699623700864656354215443275535121654542239120487708416163817683274071853",
                "58706852393879642460608642971145023381893379850011843878789398749580750377364",
            ],
        },
        "mlb-nyy-tor-2025-10-04": {
            "mlb-nyy-tor-2025-10-04": [
                "42477636210641953174215472929229237615606391769254409317223036376484940724788",
                "57146412671867322946744032137474438179046765145283939207703973808345567073032",
            ],
            "mlb-nyy-tor-2025-10-04-total-7pt5": [
                "69493494167602274853110790503422302190323856928503450696044680595680502900698",
                "31492220453255826735438169130815416012979992206281572825678288369866689773476",
            ],
            "mlb-nyy-tor-2025-10-04-spread-home-1pt5": [
                "8789753569268917287639730308725363692836389349138807831304209077385859652273",
                "72531054383563251401383239460799539148740104618366618719923996584573230809826",
            ],
        },
        "mlb-det-sea-2025-10-04": {
            "mlb-det-sea-2025-10-04": [
                "5633765972033964655275902368561145711285591988828537608401049256401472509286",
                "28759788737414463160336381877132339711766539709296820725319909544224447910907",
            ],
            "mlb-det-sea-2025-10-04-spread-home-1pt5": [
                "43455420075117244076227737614593855998712941995317476369563079893382624002117",
                "110380286648723975581924500554648807181365130890689782134018489234796657371644",
            ],
            "mlb-det-sea-2025-10-04-total-7pt5": [
                "36733202673554557478962868615042273785787282705904034742431637399315502383846",
                "9868078633505131286262253243280824161842548366390464255251636632324106796786",
            ],
        },
    }
    tokens_ids = [
        token_id
        for markets in events.values()
        for token_ids in markets.values()
        for token_id in token_ids
    ]

    # 创建交易机器人
    trader = PolymarketAutoTrader(
        ws_url=ws_url, token_ids=tokens_ids, order_amount=1  # 固定交易金额 $5
    )

    try:
        trader.start()
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        trader.stop()
