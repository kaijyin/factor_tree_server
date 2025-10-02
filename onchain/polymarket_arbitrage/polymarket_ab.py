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
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import MarketOrderArgs, OrderType
from py_clob_client.order_builder.constants import BUY, SELL
from env_config import (
    POLY_PRIVATE_KEY,
    PROXY_ADDRESS,
    LOG_DIR,
)


import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{LOG_DIR}/polymarket_ab.log"),
    ],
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

        # 持仓记录 {token_id: {"position": float, "entry_price": float, "order_id": str}}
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
        if best_ask >= 0.9 and asset_id not in self.positions and spread < 0.05:
            self.execute_buy_order(asset_id, best_ask)

        # 检查平仓信号：最优bid < 0.5 且有持仓
        if best_bid < 0.75 and asset_id in self.positions and spread < 0.05:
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
                # 记录持仓
                self.positions[token_id] = {
                    "position": self.order_amount,
                    "entry_price": current_ask,
                    "order_id": resp.get("orderID"),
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

                logger.info(f"✅ BUY ORDER SUCCESS: {resp}")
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

    # market_ids = {
    # "mlb-det-cle-2025-09-30": [
    #     # origin
    #     "27920639460319698007995410878522247654430337351918852095284845027266428667920",
    #     "55225483525030651307701576324231471722722408831605659691405370026926758777674",
    #     # >7 point
    #     "11315968347968714657307884377404382248248093052882404076003195261276378439410",
    #     "84706484424930844160431773814145171550669559725588730911629246004787601577397",
    #     # spread
    #     "105140569443570121268170030265163503584315072905081294182802790896990347797686",
    #     "10220957727988569288525813240289084577948577426273388370606903550080448157299",
    # ],
    # "mlb-sd-chc-2025-09-30": [
    #     # origin
    #     "31268377871826987569648568985535152012301486365693311578728282223467333544157",
    #     "105670232255799109385005069529965767604990410344374122052291696462916293218394",
    #     # 7 point
    #     "472910165647512507723117338383845955836286826482171281686199952555008262292",
    #     "104013412831709172328275874915832524798690652208902263188563789549806619778651",
    #     # spread
    #     "39585493536023017244179406863147862285286135138504879144839016406425380079429",
    #     "16483313694453745627903428889063056058305972547609560383700081597957857872783",
    # ],
    # "mlb-bos-nyy-2025-09-30": [
    #     # origin
    #     "69210599303708941990557640337927640003062038123014927520811610697797085742592",
    #     "29789986938375451482505531343584433557883217293696260396781937578543777010745",
    #     # 7point
    #     "101207456506635388248850338204725346493803136387616284207705240722003642062480",
    #     "96440671504704238450515458435923722310948792683964281304112051184950036680726",
    #     # spread
    #     "24077088134055960082049042254432034492361137374450126216606420341780439928895",
    #     "28231809442529396290285539408945505478209922457781638546656158319738541034366",
    # ],
    # "mlb-cin-lad-2025-09-30": [
    #     # origin
    #     "11312659076661324117601204744127875626155749011098455942058893262966857555125",
    #     "64724987271919192084948149615589437702244578891488767962985418919015250840807",
    #     # 7point
    #     "66634354463361819346431356254511812386605147524891775487104802366959376460787",
    #     "43455549805253694882646288233034342564006581514567713023280725859157866429407",
    #     # spread
    #     "19234400005047670148187309648399281454538632102068115334232608251972443899030",
    #     "112617527983281017293126464291119632747190634610726731634075752695714795752611",
    # ],
    # ucl-gil-new-2025-10-01
    #     "ucl-gil-new-2025-10-01": [
    #         "72770737860339729246785931038417692837573778695443818581479094203743035646996",
    #         "6258925264544687518459650052362894482219444645716997245985285765410729307262",
    #         "34254106409613885794913055122142216675752056448183482524441253128529541297667",
    #         "99858281927589971359244231133329659592901502920319372245420810050757387729400",
    #         "85172198558877200600339215811846915412959490935119809336624973274652478103340",
    #         "34162982581381812781105917238474662542548289569718426723965819024613281625800",
    #     ],
    #     "ucl-kar-kob-2025-10-01": [
    #         "109470980104330931770613165123317635753986708114157820846415970345027345983897",
    #         "28068215451761144016500651390133952632138343285596206907198072783804901819845",
    #         "90467037400765817588473693791687829426701031724706018394667144600356006025866",
    #         "36907037241950010950242006823817996614526242391044108958223909377174723031616",
    #         "42307347714426810977263710232017313760562327353704438839346089719498718140203",
    #         "70351024100000616371065681213188051976050000731661205546474578090730609152415",
    #     ],
    # }
    events = {
        "mlb-det-cle-2025-10-01": {
            # "mlb-det-cle-2025-10-01-spread-home-1pt5": [
            #     "83159334684862012729187448641261806512632970132879878302892258187218384438486",
            #     "90798134350417761633130459949225820449726343787844496775056012208298915832507",
            # ],
            # "mlb-det-cle-2025-10-01-total-6pt5": [
            #     "40665274216714198221201835797972192391277423354082770472888392399148307155230",
            #     "3318490056795311026311982766827341788159740894981837583013105494784568887372",
            # ],
            "mlb-det-cle-2025-10-01": [
                "10964880356586371509627424193260110238841722752459021743905512393255001826362",
                "6731672914811391795438806354322485363887145514694986405377525968283720007831",
            ],
        },
        "mlb-sd-chc-2025-10-01": {
            # "mlb-sd-chc-2025-10-01-spread-home-1pt5": [
            #     "99192941071845994451554622307230844945376383348179706101503251644239886457361",
            #     "73828152182296924001980701124183907577497473139357315395424643269525558495984",
            # ],
            # "mlb-sd-chc-2025-10-01-total-6pt5": [
            #     "12380956737118658958080118045579159911851118582366316807466383685563148060570",
            #     "14440109229934597135235068649614853607208716360848378238044077689527902332757",
            # ],
            "mlb-sd-chc-2025-10-01": [
                "86429141696698066288848407154742900695498509069140645445010826863385383916661",
                "71817864288727199750407751005117477661712855739917065909037859523043951832259",
            ],
        },
        "mlb-bos-nyy-2025-10-01": {
            # "mlb-bos-nyy-2025-10-01-spread-home-1pt5": [
            #     "4954158645284403249572407370522653968366741429854910576142790184143423558677",
            #     "52060877995333913991826276830033841985711591318430999050589856907185998611190",
            # ],
            # "mlb-bos-nyy-2025-10-01-total-7pt5": [
            #     "112630380245820156233356280105159980906279035613315912338815527031638560610571",
            #     "35416568699837641147538531149264249800511992295294271018324815015225540094130",
            # ],
            "mlb-bos-nyy-2025-10-01": [
                "31876842765729892176419153955749431311558535747625236856627049873947671400843",
                "105847263454946327737687283266380878713354667338742005810055567308508297355656",
            ],
        },
        "mlb-cin-lad-2025-10-01": {
            # "mlb-cin-lad-2025-10-01-spread-home-1pt5": [
            #     "60701328138880192820131212000398150175505331429169115467959790701860073227996",
            #     "112129543258952698330101793906419985740058218754822185679730497041275825324504",
            # ],
            # "mlb-cin-lad-2025-10-01-total-8pt5": [
            #     "100325403561860089131086266036405459250753025206327338987747986816845434843410",
            #     "8476701818481445760521101385993817025384342656342579935087318062757451671394",
            # ]
            "mlb-cin-lad-2025-10-01": [
                "35696899627161845226664327840225968290698900008198371184343084080514207407607",
                "52781974267757513208547126928980150544779427922287289124195219747467164384444",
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
        ws_url=ws_url, token_ids=tokens_ids, order_amount=1.5  # 固定交易金额 $5
    )

    try:
        trader.start()
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        trader.stop()
