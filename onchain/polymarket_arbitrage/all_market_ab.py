#!/usr/bin/env python3
"""
Polymarket全市场套利交易机器人
基于API获取市场数据，执行全市场套利策略
"""

import requests
import json
import time
import logging
import pandas as pd
import os
from py_clob_client.clob_types import TradeParams
from datetime import datetime, timedelta
import pytz
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import MarketOrderArgs, OrderType
from py_clob_client.order_builder.constants import BUY, SELL
from env_config import (
    POLY_PRIVATE_KEY,
    PROXY_ADDRESS,
    LOG_DIR,
)
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue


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

file_handler = logging.FileHandler(f"{LOG_DIR}/all_market_ab.log")
file_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[stream_handler, file_handler],
)
logger = logging.getLogger(__name__)


class PolymarketMarketFetcher:
    """Polymarket市场数据获取器"""

    def __init__(self):
        self.base_url = "https://gamma-api.polymarket.com"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
        )

    def get_markets(self, minutes=60, min_volume=100000, tags=None, limit=1000):
        """
        获取符合条件的市场

        Args:
            minutes: 最近多少分钟截止
            min_volume: 最小交易量
            tags: 标签列表
            limit: 限制数量

        Returns:
            list: 市场数据列表
        """
        url = f"{self.base_url}/markets"
        end_date_min = datetime.now(pytz.UTC)
        end_date_min = end_date_min.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_date_max = datetime.now(pytz.UTC) + timedelta(minutes=minutes)
        end_date_max = end_date_max.strftime("%Y-%m-%dT%H:%M:%SZ")

        params = {
            "active": "true",
            "limit": limit,
            "closed": "false",
            "volume_num_min": min_volume,
            "end_date_max": end_date_max,
            "end_date_min": end_date_min,
        }
        logger.info(f"params: {params}")

        if tags:
            params["tags"] = ",".join(tags)

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            markets = response.json()
            # print("初始市场数量", len(markets))
            # for market in markets:
            # print("volume", market.get("volume"))
            # print("end_date", market.get("endDate"))
            # if market.get("endDate") < end_date_max:
            #     print(
            #         "slug", market.get("slug"), "question", market.get("question")
            #     )
            # print(len(markets))

            filtered_markets = []

            for market in markets:
                # 检查是否有token IDs
                clob_token_ids = market.get("clobTokenIds", [])
                question = market.get("question", "")
                key_words = ["Bitcoin", "Ethereum", "Solana", "XRP"]
                if not any(keyword in question for keyword in key_words):
                    continue
                if not clob_token_ids:
                    continue
                # 检查volume是否大于min_volume
                if float(market.get("volume")) < min_volume:
                    continue
                # 检查endDate是否大于end_date_max
                if (
                    market.get("endDate") > end_date_max
                    or market.get("endDate") < end_date_min
                ):
                    continue
                filtered_markets.append(market)

            logger.info(f"📊 找到 {len(filtered_markets)} 个符合条件的市场")
            return filtered_markets

        except requests.exceptions.RequestException as e:
            logger.error(f"❌ 获取市场数据失败: {e}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"❌ 解析JSON失败: {e}")
            return []


class PolymarketOrderbookFetcher:
    """Polymarket订单簿数据获取器"""

    def __init__(self):
        self.base_url = "https://clob.polymarket.com"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            }
        )

    def get_orderbooks(self, token_ids):
        """
        获取多个token的订单簿数据

        Args:
            token_ids: token ID列表

        Returns:
            dict: {token_id: orderbook_data}
        """
        url = f"{self.base_url}/books"

        # 构建请求体
        request_data = [{"token_id": token_id} for token_id in token_ids]

        try:
            response = self.session.post(url, json=request_data, timeout=10)
            response.raise_for_status()
            data = response.json()

            orderbooks = {}
            for book_data in data:
                asset_id = book_data.get("asset_id")
                if asset_id:
                    orderbooks[asset_id] = book_data

            return orderbooks

        except requests.exceptions.RequestException as e:
            logger.error(f"❌ 获取订单簿数据失败: {e}")
            return {}
        except json.JSONDecodeError as e:
            logger.error(f"❌ 解析订单簿JSON失败: {e}")
            return {}


class AllMarketArbitrageBot:
    """全市场套利交易机器人"""

    def __init__(
        self,
        minutes=60,
        min_volume=100000,
        tags=None,
        spread_limit=0.05,
        price_in_limit=0.8,
        stop_loss_limit=0.5,
        amount=1.0,
        check_interval=5,
    ):
        """
        初始化套利机器人

        Args:
            minutes: 最近多少分钟截止
            min_volume: 最小交易量
            tags: 标签列表
            spread_limit: 价差限制
            price_in_limit: 买入价格限制
            stop_loss_limit: 止损价格限制
            amount: 交易金额
            check_interval: 检查间隔（秒）
        """
        self.minutes = minutes
        self.min_volume = min_volume
        self.tags = tags
        self.spread_limit = spread_limit
        self.price_in_limit = price_in_limit
        self.stop_loss_limit = stop_loss_limit
        self.amount = amount
        self.check_interval = check_interval

        # 数据获取器
        self.market_fetcher = PolymarketMarketFetcher()
        self.orderbook_fetcher = PolymarketOrderbookFetcher()

        # 市场数据
        self.all_token_ids = []
        self.token_to_market = {}  # token_id -> market_info

        # 交易记录
        self.trade_history = []
        self.positions = {}  # {token_id: position_info}

        # 订单簿历史数据存储
        self.orderbook_history = {}  # {token_id: [snapshot1, snapshot2, ...]}

        # 数据保存配置
        self.data_save_interval = 300  # 5分钟保存一次
        self.last_save_time = time.time()
        self.data_dir = os.path.join(LOG_DIR, "ab_data")
        os.makedirs(self.data_dir, exist_ok=True)

        # 止盈检查配置
        self.take_profit_interval = 5  # 5秒检查一次止盈
        self.last_take_profit_check = time.time()
        self.take_profit_threshold = 0.999  # 止盈阈值

        # 初始化 Polymarket 客户端
        self.client = ClobClient(
            "https://clob.polymarket.com",
            key=POLY_PRIVATE_KEY,
            chain_id=137,
            signature_type=1,
            funder=PROXY_ADDRESS,
        )
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

        # 异步交易配置
        self.max_workers = 5  # 最大并发交易数
        self.trade_queue = queue.Queue()
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.pending_trades = set()  # 正在处理的交易token_id集合
        self.active_futures = {}  # {token_id: future} 活跃的期货对象

        # 运行状态
        self.running = False

        logger.info(f"🤖 全市场套利机器人初始化完成")
        logger.info(f"📊 参数: minutes={minutes}, min_volume={min_volume}, tags={tags}")
        logger.info(
            f"💰 交易参数: spread_limit={spread_limit}, price_in_limit={price_in_limit}, stop_loss_limit={stop_loss_limit}, amount={amount}"
        )
        logger.info(
            f"🎯 止盈参数: take_profit_threshold={self.take_profit_threshold}, check_interval={self.take_profit_interval}秒"
        )

    def load_markets(self):
        """加载符合条件的市场"""
        logger.info("📡 开始加载市场数据...")

        markets = self.market_fetcher.get_markets(
            minutes=self.minutes, min_volume=self.min_volume, tags=self.tags
        )

        if not markets:
            logger.error("❌ 没有找到符合条件的市场")
            return False

        # 提取所有token IDs
        self.all_token_ids = []
        self.token_to_market = {}

        for market in markets:
            clob_token_ids = market.get("clobTokenIds", [])
            if isinstance(clob_token_ids, str):
                clob_token_ids = json.loads(clob_token_ids)
            for token_id in clob_token_ids:
                self.all_token_ids.append(token_id)
                self.token_to_market[token_id] = {
                    "market": market,
                    "question": market.get("question", "Unknown"),
                    "outcome": market.get("outcome", "Unknown"),
                    "slug": market.get("slug", "Unknown"),
                    "event": market.get("event", "Unknown"),
                }

        logger.info(
            f"✅ 加载了 {len(markets)} 个市场，共 {len(self.all_token_ids)} 个token"
        )
        return True

    def check_arbitrage_opportunities(self):
        """检查套利机会和止损条件"""
        if not self.all_token_ids:
            return

        logger.info(f"🔍 检查 {len(self.all_token_ids)} 个token的套利机会...")

        # 获取订单簿数据
        orderbooks = self.orderbook_fetcher.get_orderbooks(self.all_token_ids)

        opportunities = []

        for token_id, book_data in orderbooks.items():
            try:
                question = self.token_to_market.get(token_id, {}).get(
                    "question", "Unknown"
                )
                outcome = self.token_to_market.get(token_id, {}).get(
                    "outcome", "Unknown"
                )
                bids = book_data.get("bids", [])
                asks = book_data.get("asks", [])

                if not bids or not asks:
                    continue

                # 获取最优买卖价
                best_bid = float(bids[-1]["price"])
                best_ask = float(asks[-1]["price"])

                # 计算价差
                spread = best_ask - best_bid
                logger.info(
                    f"question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')}, spread: {spread:.2f}, best_ask: {best_ask:.2f}, best_bid: {best_bid:.2f}"
                )

                # 检查止损条件：如果有持仓且best_ask达到止损线
                if token_id in self.positions and (
                    best_ask <= self.stop_loss_limit or spread >= 0.2
                ):
                    self.clear_position(token_id, "STOP_LOSS_SELL")
                    logger.warning(
                        f"🛑 止损结束: question:{question} outcome:{outcome}..."
                        f"Entry: {self.positions[token_id]['entry_price']:.3f}, "
                        f"Current Ask: {best_ask:.3f}, Stop Loss: {self.stop_loss_limit:.3f}"
                    )
                # 检查套利条件
                if (
                    spread < self.spread_limit
                    and best_ask >= self.price_in_limit
                    and best_ask <= 0.99
                    and token_id not in self.positions
                ):
                    market_info = self.token_to_market.get(token_id, {})
                    market_slug = market_info.get("slug", "Unknown")
                    question = market_info.get("question", "Unknown")
                    outcome = market_info.get("outcome", "Unknown")
                    opportunity = {
                        "token_id": token_id,
                        "market_slug": market_slug,
                        "question": question,
                        "outcome": outcome,
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "spread": spread,
                        "timestamp": time.time(),
                    }
                    opportunities.append(opportunity)

                    logger.info(
                        f"🎯 发现套利机会: question:{question} outcome:{outcome}"
                        f"Bid: {best_bid:.3f}, Ask: {best_ask:.3f}, "
                        f"Spread: {spread:.3f}"
                    )

            except Exception as e:
                logger.error(
                    f"❌ 处理token question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... 时出错: {e}"
                )
                continue

        # 异步执行套利交易
        if opportunities:
            self.execute_arbitrage_trades_async(opportunities)

        # 保存订单簿数据
        self.save_orderbook_data(orderbooks)

    def execute_arbitrage_trades_async(self, opportunities):
        """异步执行多个套利交易"""
        # 先清理已完成的任务
        self.cleanup_completed_trades()

        # 过滤掉正在处理的交易
        available_opportunities = [
            opp for opp in opportunities if opp["token_id"] not in self.pending_trades
        ]

        if not available_opportunities:
            logger.info("⚠️ 所有套利机会都在处理中，跳过本轮")
            return

        # 提交异步任务
        for opportunity in available_opportunities:
            token_id = opportunity["token_id"]
            self.pending_trades.add(token_id)

            future = self.executor.submit(self.execute_arbitrage_trade, opportunity)
            self.active_futures[token_id] = future

    def cleanup_completed_trades(self):
        """清理已完成的交易任务"""
        completed_tokens = []

        for token_id, future in self.active_futures.items():
            if future.done():
                completed_tokens.append(token_id)
                try:
                    result = future.result()
                    if result:
                        logger.info(
                            f"✅ 异步交易完成: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}"
                        )
                    else:
                        logger.warning(
                            f"⚠️ 异步交易失败: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}..."
                        )
                except Exception as e:
                    logger.error(
                        f"❌ 异步交易异常: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {e}"
                    )

        # 清理已完成的任务
        for token_id in completed_tokens:
            self.pending_trades.discard(token_id)
            del self.active_futures[token_id]

    def execute_arbitrage_trade(self, opportunity):
        """执行套利交易"""
        token_id = opportunity["token_id"]
        best_ask = opportunity["best_ask"]
        best_bid = opportunity["best_bid"]
        market_slug = opportunity["market_slug"]

        try:
            logger.info(
                f"🚀 执行套利交易: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')} @ {best_ask:.3f}"
            )

            # 创建市价买单
            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=self.amount,
                side=BUY,
            )

            signed_order = self.client.create_market_order(order_args)
            timestamp = int(time.time()) - 1
            resp = self.client.post_order(signed_order, OrderType.FAK)
            if not resp.get("success"):
                logger.error(
                    f"❌ 套利交易失败: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {resp}"
                )
                return False
            trades = self.client.get_trades(
                TradeParams(asset_id=token_id, after=timestamp)
            )
            if not trades or len(trades) == 0:
                logger.error(
                    f"❌ 获取交易数据失败: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {trades}"
                )
                return False
            trade = trades[-1]
            price = float(trade["price"])
            volume = float(trade["size"])
            timestamp = int(trade["match_time"])
            transaction_hash = trade["transaction_hash"]
            trade_hash = trade["id"]

            if resp.get("success"):
                order_id = resp.get("orderID")

                # 记录持仓
                self.positions[token_id] = {
                    "volume": volume,
                    "amount": self.amount,
                    "entry_price": price,
                    "order_id": order_id,
                    "market_slug": market_slug,
                    "timestamp": time.time(),
                }

                # 记录交易
                trade_record = {
                    "action": "ARBITRAGE_BUY",
                    "token_id": token_id,
                    "order_id": order_id,
                    "price": price,
                    "volume": volume,
                    "amount": self.amount,
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "transaction_hash": transaction_hash,
                    "trade_hash": trade_hash,
                    "entry_price": price,  # 买入时入场价格就是当前价格
                    "entry_amount": self.amount,  # 买入时入场金额
                    "pnl": 0.0,  # 买入时盈亏为0
                    "market_slug": market_slug,
                    "question": opportunity["question"],
                    "outcome": opportunity["outcome"],
                    "spread": opportunity["spread"],
                    "timestamp": timestamp,
                    "real_time": int(time.time() * 1000),
                }

                self.trade_history.append(trade_record)

                logger.info(
                    f"✅ 套利交易成功: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {trade_record}"
                )

                # 保存交易记录
                self.save_trade_record(trade_record)

                return True

        except Exception as e:
            logger.error(f"❌ 执行套利交易时出错: {e}")
            return False

    def clear_position(self, token_id, action):
        """执行平仓交易"""
        try:
            position = self.positions.get(token_id)
            if not position:
                logger.warning(
                    f"⚠️ 没有找到 question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... 的持仓信息"
                )
                return False

            # 创建市价卖单
            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=position["volume"],  # 卖出全部持仓
                side=SELL,
            )

            signed_order = self.client.create_market_order(order_args)
            timestamp = int(time.time()) - 1
            resp = self.client.post_order(signed_order, OrderType.FAK)
            if not resp.get("success"):
                logger.error(
                    f"❌ 平仓交易失败: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {resp}"
                )
                return False
            trades = self.client.get_trades(
                TradeParams(asset_id=token_id, after=timestamp)
            )
            if not trades or len(trades) == 0:
                logger.error(
                    f"❌ 获取交易数据失败: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {trades}"
                )
                return False
            trade = trades[-1]
            price = float(trade["price"])
            volume = float(trade["size"])
            timestamp = int(trade["match_time"])
            outcome = trade["outcome"]
            transaction_hash = trade["transaction_hash"]
            trade_id = trade["id"]

            if resp.get("success"):
                order_id = resp.get("orderID")
                entry_price = position["entry_price"]
                exit_amount = volume * price
                entry_amount = position["amount"]
                pnl = exit_amount - entry_amount

                # 记录交易
                trade_record = {
                    "action": action,
                    "token_id": token_id,
                    "order_id": order_id,
                    "price": price,
                    "volume": volume,
                    "amount": exit_amount,
                    "entry_price": entry_price,
                    "entry_amount": entry_amount,
                    "transaction_hash": transaction_hash,
                    "trade_hash": trade_id,
                    "outcome": outcome,
                    "best_bid": price,
                    "best_ask": price,
                    "pnl": pnl,
                    "market_slug": position.get("market_slug", "Unknown"),
                    "question": self.token_to_market.get(token_id, {}).get(
                        "question", "Unknown"
                    ),
                    "spread": None,  # 止损时没有价差概念
                    "timestamp": timestamp,
                    "real_time": int(time.time() * 1000),
                }

                self.trade_history.append(trade_record)

                # 移除持仓
                del self.positions[token_id]

                logger.info(
                    f"✅ 平仓交易成功: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {trade_record}"
                )

                # 保存交易记录
                self.save_trade_record(trade_record)

                return True

            else:
                logger.error(
                    f"❌ 平仓交易失败: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... {resp}"
                )
                return False

        except Exception as e:
            logger.error(f"❌ 执行平仓交易时出错: {e}")
            return False

    def save_trade_record(self, trade_record):
        """保存交易记录"""
        try:
            trades_file = os.path.join(self.data_dir, "arbitrage_trades.parquet")

            df_new = pd.DataFrame([trade_record])

            if os.path.exists(trades_file):
                existing_df = pd.read_parquet(trades_file)
                combined_df = pd.concat([existing_df, df_new], ignore_index=True)
            else:
                combined_df = df_new

            combined_df.to_parquet(trades_file, index=False)

        except Exception as e:
            logger.error(f"❌ 保存交易记录失败: {e}")

    def save_orderbook_data(self, orderbooks):
        """存储订单簿前三档数据到内存"""
        try:
            for token_id, book_data in orderbooks.items():
                market_info = self.token_to_market.get(token_id, {})
                market_slug = market_info.get("slug", "unknown")
                question = market_info.get("question", "Unknown")
                outcome = market_info.get("outcome", "Unknown")

                bids = book_data.get("bids", [])
                asks = book_data.get("asks", [])

                if not bids or not asks:
                    continue

                # 获取前三档数据
                top_bids = bids[:3] if len(bids) >= 3 else bids
                top_asks = asks[-3:] if len(asks) >= 3 else asks

                # 构建快照数据
                snapshot = {
                    "timestamp": book_data["timestamp"],
                    "datetime": datetime.now(pytz.timezone("Asia/Shanghai")),
                    "token_id": token_id,
                    "market_slug": market_slug,
                    "question": question,
                    "outcome": outcome,
                    "spread": (
                        float(asks[-1]["price"]) - float(bids[-1]["price"])
                        if asks and bids
                        else None
                    ),
                }

                # 添加买单前三档数据
                for i, bid in enumerate(top_bids):
                    snapshot[f"bid_{i+1}_price"] = float(bid["price"])
                    snapshot[f"bid_{i+1}_size"] = float(bid["size"])

                # 添加卖单前三档数据
                for i, ask in enumerate(top_asks):
                    snapshot[f"ask_{i+1}_price"] = float(ask["price"])
                    snapshot[f"ask_{i+1}_size"] = float(ask["size"])

                # 存储到内存中
                if token_id not in self.orderbook_history:
                    self.orderbook_history[token_id] = []
                self.orderbook_history[token_id].append(snapshot)

        except Exception as e:
            logger.error(f"❌ 存储订单簿数据失败: {e}")

    def check_take_profit(self):
        """检查持仓token的止盈条件"""
        if not self.positions:
            return

        current_time = time.time()
        if current_time - self.last_take_profit_check < self.take_profit_interval:
            return

        logger.info(f"🔍 检查 {len(self.positions)} 个持仓的止盈条件...")

        # 获取所有持仓token的订单簿
        position_token_ids = list(self.positions.keys())
        orderbooks = self.orderbook_fetcher.get_orderbooks(position_token_ids)

        for token_id, book_data in orderbooks.items():
            try:
                bids = book_data.get("bids", [])
                asks = book_data.get("asks", [])

                # 获取最优买卖价
                best_bid = float(bids[-1]["price"] if bids else 0)
                best_ask = float(asks[-1]["price"] if asks else 0)

                logger.info(
                    f"🔍 检查止盈: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... "
                    f"Best Bid: {best_bid:.3f}, Best Ask: {best_ask:.3f}"
                )

                # 检查止盈条件：best_bid >= 0.999
                if best_bid >= self.take_profit_threshold:
                    position = self.positions[token_id]
                    logger.warning(
                        f"🎯 触发止盈: question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... "
                        f"Entry: {position['entry_price']:.3f}, "
                        f"Current Bid: {best_bid:.3f}, Take Profit: {self.take_profit_threshold:.3f}"
                    )
                    self.clear_position(token_id, "TAKE_PROFIT_SELL")

            except Exception as e:
                logger.error(
                    f"❌ 检查止盈时处理token question:{self.token_to_market.get(token_id, {}).get('question', 'Unknown')} outcome:{self.token_to_market.get(token_id, {}).get('outcome', 'Unknown')}... 出错: {e}"
                )
                continue

        # 更新最后检查时间
        self.last_take_profit_check = current_time

    def check_and_save_data(self):
        """检查并保存数据到文件"""
        current_time = time.time()
        if current_time - self.last_save_time >= self.data_save_interval:
            self.save_all_data_to_files()
            self.last_save_time = current_time

    def save_all_data_to_files(self):
        """保存所有数据到文件"""
        try:
            logger.info("💾 开始保存数据到文件...")

            # 保存订单簿数据
            for token_id, history_list in self.orderbook_history.items():
                if not history_list:
                    continue

                market_info = self.token_to_market.get(token_id, {})
                market_slug = market_info.get("slug", "unknown")

                # 创建文件名：{market_slug}__{token_id}
                filename = f"{market_slug}__{token_id}.parquet"
                filepath = os.path.join(self.data_dir, filename)

                # 将历史数据转换为 DataFrame
                df_current = pd.DataFrame(history_list)

                # 如果文件已存在，追加数据
                if os.path.exists(filepath):
                    existing_df = pd.read_parquet(filepath)
                    combined_df = pd.concat(
                        [existing_df, df_current], ignore_index=True
                    )
                else:
                    combined_df = df_current

                combined_df.to_parquet(filepath, index=False)
                logger.info(f"💾 保存了 {len(history_list)} 条订单簿数据到 {filename}")

                # 清空该 token_id 的历史数据
                self.orderbook_history[token_id] = []

            # 保存交易数据
            if self.trade_history:
                trades_file = os.path.join(self.data_dir, "arbitrage_trades.parquet")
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
                    logger.info(f"💾 保存了 {len(df_trades)} 条交易记录")
                    # 清空交易历史
                    self.trade_history = []

        except Exception as e:
            logger.error(f"❌ 保存数据到文件失败: {e}")

    def print_status(self):
        """打印当前状态"""
        if not self.positions and not self.trade_history:
            return

        status_msg = []
        status_msg.append("=" * 60)
        status_msg.append("📊 全市场套利机器人状态")
        status_msg.append("=" * 60)

        # 显示当前持仓
        status_msg.append(f"📈 当前持仓: {len(self.positions)} 个")
        for token_id, pos in self.positions.items():
            market_info = self.token_to_market.get(token_id, {})
            question = (
                market_info.get("question", "Unknown")[:50] + "..."
                if len(market_info.get("question", "")) > 50
                else market_info.get("question", "Unknown")
            )
            status_msg.append(
                f"  {token_id[:8]}... Entry: {pos['entry_price']:.3f}, "
                f"Volume: {pos['volume']:.2f}, Stop Loss: {self.stop_loss_limit:.3f}, "
                f"Take Profit: {self.take_profit_threshold:.3f}"
            )
            status_msg.append(f"    Question: {question}")

        # 显示最近交易
        if self.trade_history:
            status_msg.append(f"📋 交易历史: {len(self.trade_history)} 笔")
            recent_trades = self.trade_history[-3:]  # 显示最近3笔交易
            for trade in recent_trades:
                pnl_str = f", PnL: {trade.get('pnl', 0):.4f}" if "pnl" in trade else ""
                status_msg.append(
                    f"  {trade['action']} {trade['token_id'][:8]}... @ {trade['price']:.3f}{pnl_str}"
                )

        status_msg.append("=" * 60)

        # 使用 logger 输出状态信息
        for msg in status_msg:
            logger.info(msg)

    def run(self):
        """运行套利机器人"""
        logger.info("🚀 启动全市场套利机器人...")

        self.running = True
        status_counter = 0  # 状态打印计数器

        try:
            while self.running:
                # 加载市场数据
                if not self.load_markets():
                    logger.error("❌ 无法加载市场数据")
                    time.sleep(self.check_interval)
                    continue

                # 检查套利机会
                self.check_arbitrage_opportunities()

                # 检查止盈条件
                # self.check_take_profit()

                # 检查是否需要保存数据
                self.check_and_save_data()

                # 每10次循环打印一次状态（约50秒）
                status_counter += 1
                if status_counter >= 10:
                    self.print_status()
                    status_counter = 0

                # 等待下次检查
                time.sleep(self.check_interval)

        except KeyboardInterrupt:
            logger.warning("⚠️ 用户中断，正在停止...")
        except Exception as e:
            logger.error(f"❌ 运行时错误: {e}")
        finally:
            self.running = False
            logger.info("🛑 全市场套利机器人已停止")

    def stop(self):
        """停止机器人"""
        self.running = False

        # 保存剩余数据
        if (
            any(history for history in self.orderbook_history.values())
            or self.trade_history
        ):
            logger.info("💾 保存剩余数据...")
            self.save_all_data_to_files()

        # 关闭线程池
        logger.info("🛑 正在关闭线程池...")
        self.executor.shutdown(wait=True)
        logger.info("✅ 线程池已关闭")


def main():
    minutes = 10
    min_volume = 100
    tags = None
    spread_limit = 0.05
    price_in_limit = 0.97
    stop_loss_limit = 0.85
    amount = 1.0
    check_interval = 1
    # TODO:https://api.fifa.com/api/v3/live/football/400021078?language=en
    # 去做ACF的事件套利

    # 创建套利机器人
    bot = AllMarketArbitrageBot(
        minutes=minutes,
        min_volume=min_volume,
        tags=tags,
        spread_limit=spread_limit,
        price_in_limit=price_in_limit,
        stop_loss_limit=stop_loss_limit,
        amount=amount,
        check_interval=check_interval,
    )

    try:
        bot.run()
    except KeyboardInterrupt:
        logger.warning("⚠️ 程序被用户中断")
    except Exception as e:
        logger.error(f"❌ 程序异常: {e}")
    finally:
        bot.stop()


if __name__ == "__main__":
    main()
