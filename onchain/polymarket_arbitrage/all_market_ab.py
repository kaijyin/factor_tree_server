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
import threading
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
            print("初始市场数量", len(markets))
            for market in markets:
                # print("volume", market.get("volume"))
                print("end_date", market.get("endDate"))
                if market.get("endDate") < end_date_max:
                    print(
                        "slug", market.get("slug"), "question", market.get("question")
                    )
            print(len(markets))

            filtered_markets = []

            for market in markets:
                # 检查是否有token IDs
                clob_token_ids = market.get("clobTokenIds", [])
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
            amount: 交易金额
            check_interval: 检查间隔（秒）
        """
        self.minutes = minutes
        self.min_volume = min_volume
        self.tags = tags
        self.spread_limit = spread_limit
        self.price_in_limit = price_in_limit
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

        # 数据保存配置
        self.data_save_interval = 300  # 5分钟保存一次
        self.last_save_time = time.time()
        self.data_dir = os.path.join(LOG_DIR, "arbitrage_data")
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
            f"💰 交易参数: spread_limit={spread_limit}, price_in_limit={price_in_limit}, amount={amount}"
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
                    "slug": market.get("slug", "Unknown"),
                    "event": market.get("event", "Unknown"),
                }

        logger.info(
            f"✅ 加载了 {len(markets)} 个市场，共 {len(self.all_token_ids)} 个token"
        )
        return True

    def check_arbitrage_opportunities(self):
        """检查套利机会"""
        if not self.all_token_ids:
            return

        logger.info(f"🔍 检查 {len(self.all_token_ids)} 个token的套利机会...")

        # 获取订单簿数据
        orderbooks = self.orderbook_fetcher.get_orderbooks(self.all_token_ids)

        opportunities = []

        for token_id, book_data in orderbooks.items():
            try:
                bids = book_data.get("bids", [])
                asks = book_data.get("asks", [])

                if not bids or not asks:
                    continue

                # 获取最优买卖价
                best_bid = float(bids[0]["price"])
                best_ask = float(asks[-1]["price"])

                # 计算价差
                spread = best_ask - best_bid

                # 检查套利条件
                if (
                    spread < self.spread_limit
                    and best_ask >= self.price_in_limit
                    and token_id not in self.positions
                ):
                    market_info = self.token_to_market.get(token_id, {})
                    opportunity = {
                        "token_id": token_id,
                        "market_slug": market_info.get("slug", "Unknown"),
                        "question": market_info.get("question", "Unknown"),
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "spread": spread,
                        "timestamp": time.time(),
                    }
                    opportunities.append(opportunity)

                    logger.info(
                        f"🎯 发现套利机会: {token_id[:8]}... "
                        f"Bid: {best_bid:.3f}, Ask: {best_ask:.3f}, "
                        f"Spread: {spread:.3f}"
                    )

            except Exception as e:
                logger.error(f"❌ 处理token {token_id[:8]}... 时出错: {e}")
                continue

        # 异步执行套利交易
        # if opportunities:
        # self.execute_arbitrage_trades_async(opportunities)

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

        logger.info(f"🚀 异步执行 {len(available_opportunities)} 个套利交易...")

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
                        logger.info(f"✅ 异步交易完成: {token_id[:8]}...")
                    else:
                        logger.warning(f"⚠️ 异步交易失败: {token_id[:8]}...")
                except Exception as e:
                    logger.error(f"❌ 异步交易异常: {token_id[:8]}... {e}")

        # 清理已完成的任务
        for token_id in completed_tokens:
            self.pending_trades.discard(token_id)
            del self.active_futures[token_id]

    def execute_arbitrage_trade(self, opportunity):
        """执行套利交易"""
        token_id = opportunity["token_id"]
        best_ask = opportunity["best_ask"]
        market_slug = opportunity["market_slug"]

        try:
            logger.info(f"🚀 执行套利交易: {token_id[:8]}... @ {best_ask:.3f}")

            # 创建市价买单
            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=self.amount,
                side=BUY,
            )

            signed_order = self.client.create_market_order(order_args)
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if resp.get("success"):
                order_id = resp.get("orderID")
                volume = self.amount / best_ask

                # 记录持仓
                self.positions[token_id] = {
                    "volume": volume,
                    "entry_price": best_ask,
                    "order_id": order_id,
                    "market_slug": market_slug,
                    "timestamp": time.time(),
                }

                # 记录交易
                trade_record = {
                    "action": "ARBITRAGE_BUY",
                    "token_id": token_id,
                    "order_id": order_id,
                    "price": best_ask,
                    "volume": volume,
                    "amount": self.amount,
                    "market_slug": market_slug,
                    "question": opportunity["question"],
                    "spread": opportunity["spread"],
                    "timestamp": time.time(),
                    "datetime": datetime.now(pytz.timezone("Asia/Shanghai")),
                }

                self.trade_history.append(trade_record)

                logger.info(f"✅ 套利交易成功: {token_id[:8]}... Order ID: {order_id}")

                # 保存交易记录
                self.save_trade_record(trade_record)

                return True

            else:
                logger.error(f"❌ 套利交易失败: {token_id[:8]}... {resp}")
                return False

        except Exception as e:
            logger.error(f"❌ 执行套利交易时出错: {e}")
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

    def run(self):
        """运行套利机器人"""
        logger.info("🚀 启动全市场套利机器人...")

        self.running = True

        try:
            while self.running:
                # 加载市场数据
                if not self.load_markets():
                    logger.error("❌ 无法加载市场数据")
                    time.sleep(self.check_interval)
                    continue

                # 检查套利机会
                self.check_arbitrage_opportunities()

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

        # 关闭线程池
        logger.info("🛑 正在关闭线程池...")
        self.executor.shutdown(wait=True)
        logger.info("✅ 线程池已关闭")


def main():
    minutes = 20
    min_volume = 100
    tags = None
    spread_limit = 0.10
    price_in_limit = 0.8
    amount = 1.0
    check_interval = 5

    # 创建套利机器人
    bot = AllMarketArbitrageBot(
        minutes=minutes,
        min_volume=min_volume,
        tags=tags,
        spread_limit=spread_limit,
        price_in_limit=price_in_limit,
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
