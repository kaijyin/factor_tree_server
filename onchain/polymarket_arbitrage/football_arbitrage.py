#!/usr/bin/env python3
"""
足球比赛套利交易机器人
基于FIFA API实时监控足球比赛比分变化，执行套利策略
"""

import requests
import json
import time
import logging
import pandas as pd
import os
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import pytz
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import MarketOrderArgs, OrderType, TradeParams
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

file_handler = logging.FileHandler(f"{LOG_DIR}/football_arbitrage.log")
file_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[stream_handler, file_handler],
)
logger = logging.getLogger(__name__)


class FIFAAPIFetcher:
    """FIFA API数据获取器"""

    def __init__(self):
        self.base_url = "https://api.fifa.com/api/v3/live/football"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json",
            }
        )

    def get_match_data(self, match_id):
        """
        获取比赛数据

        Args:
            match_id: 比赛ID

        Returns:
            dict: 比赛数据
        """
        url = f"{self.base_url}/{match_id}"
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ 获取比赛数据失败 {match_id}: {e}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"❌ 解析比赛数据失败 {match_id}: {e}")
            return None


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


class FootballArbitrageBot:
    """足球比赛套利交易机器人"""

    def __init__(self, arbitrage_pairs, amount=1.0, check_interval=1):
        """
        初始化足球套利机器人

        Args:
            arbitrage_pairs: 套利对配置
            amount: 交易金额
            check_interval: 检查间隔（秒）
        """
        self.arbitrage_pairs = arbitrage_pairs
        self.amount = amount
        self.check_interval = check_interval

        # 数据获取器
        self.fifa_fetcher = FIFAAPIFetcher()
        self.orderbook_fetcher = PolymarketOrderbookFetcher()

        # 比赛状态存储
        self.match_states = (
            {}
        )  # {match_id: {"home_score": int, "away_score": int, "last_update": timestamp}}
        self.positions = {}  # {token_id: position_info}
        self.trade_history = []

        # 数据保存配置
        self.data_save_interval = 300  # 5分钟保存一次
        self.last_save_time = time.time()
        self.data_dir = os.path.join(LOG_DIR, "football_arbitrage_data")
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

        # 运行状态
        self.running = False

        # 异步处理配置
        self.max_workers = 10  # 最大并发处理数
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.active_tasks = {}  # {match_id: future} 活跃的任务

        logger.info(f"🤖 足球套利机器人初始化完成")
        logger.info(f"📊 监控 {len(arbitrage_pairs)} 场比赛")
        logger.info(f"💰 交易金额: ${amount}")
        logger.info(f"🚀 最大并发处理数: {self.max_workers}")

    def get_all_token_ids(self):
        """获取所有token IDs"""
        token_ids = []
        for match_id, pair in self.arbitrage_pairs.items():
            token_ids.extend(
                [pair["home_team_id"], pair["away_team_id"], pair["draw_id"]]
            )
        return token_ids

    def process_single_match(self, match_id):
        """处理单个比赛的异步方法"""
        try:
            # 获取比赛数据
            match_data = self.fifa_fetcher.get_match_data(match_id)
            if not match_data:
                return None

            event_slug = self.arbitrage_pairs[match_id]["event_slug"]
            home_score = match_data["HomeTeam"]["Score"] or 0
            away_score = match_data["AwayTeam"]["Score"] or 0

            logger.info(
                f"🔍 处理比赛 {match_id} {event_slug} 比分: {home_score}-{away_score}"
            )

            # 分析比分变化
            change_info, change_type = self.analyze_score_change(match_id, match_data)

            if change_type == "SCORE_CHANGE":
                logger.warning(
                    f"🎯 检测到比分变化: {event_slug} "
                    f"({change_info['prev_home']}-{change_info['prev_away']} -> "
                    f"{change_info['current_home']}-{change_info['current_away']}) "
                    f"Winner: {change_info['prev_winner']} -> {change_info['current_winner']}"
                )

                # 执行套利交易
                self.execute_arbitrage_trade(match_id, change_info)
                return change_info
            else:
                return None

        except Exception as e:
            logger.error(f"❌ 处理比赛 {match_id} 时出错: {e}")
            return None

    def cleanup_completed_tasks(self):
        """清理已完成的任务"""
        completed_matches = []

        for match_id, future in self.active_tasks.items():
            if future.done():
                completed_matches.append(match_id)
                try:
                    result = future.result()
                    if result:
                        logger.info(f"✅ 比赛 {match_id} 处理完成，检测到比分变化")
                    else:
                        logger.debug(f"📊 比赛 {match_id} 处理完成，无比分变化")
                except Exception as e:
                    logger.error(f"❌ 比赛 {match_id} 处理异常: {e}")

        # 清理已完成的任务
        for match_id in completed_matches:
            del self.active_tasks[match_id]

    def analyze_score_change(self, match_id, current_data):
        """分析比分变化"""
        home_score = current_data["HomeTeam"]["Score"]
        away_score = current_data["AwayTeam"]["Score"]

        # 处理None值
        if home_score is None:
            home_score = 0
        if away_score is None:
            away_score = 0

        # 获取之前的状态
        if match_id not in self.match_states:
            self.match_states[match_id] = {
                "home_score": home_score,
                "away_score": away_score,
                "last_update": time.time(),
            }
            return None, "INITIAL"

        prev_state = self.match_states[match_id]
        prev_home = prev_state["home_score"]
        prev_away = prev_state["away_score"]

        # 检查是否有比分变化
        if home_score != prev_home or away_score != prev_away:
            # 更新状态
            self.match_states[match_id] = {
                "home_score": home_score,
                "away_score": away_score,
                "last_update": time.time(),
            }

            # 分析状态变化
            prev_winner = self.get_winner(prev_home, prev_away)
            current_winner = self.get_winner(home_score, away_score)

            if prev_winner != current_winner:
                return {
                    "match_id": match_id,
                    "prev_home": prev_home,
                    "prev_away": prev_away,
                    "current_home": home_score,
                    "current_away": away_score,
                    "prev_winner": prev_winner,
                    "current_winner": current_winner,
                }, "SCORE_CHANGE"

        return None, "NO_CHANGE"

    def get_winner(self, home_score, away_score):
        """判断比赛结果"""
        if home_score > away_score:
            return "HOME"
        elif away_score > home_score:
            return "AWAY"
        else:
            return "DRAW"

    def get_token_id_for_winner(self, match_id, winner):
        """根据获胜方获取对应的token ID"""
        pair = self.arbitrage_pairs[match_id]
        if winner == "HOME":
            return pair["home_team_id"]
        elif winner == "AWAY":
            return pair["away_team_id"]
        else:  # DRAW
            return pair["draw_id"]

    def execute_arbitrage_trade(self, match_id, change_info):
        """执行套利交易"""
        try:
            pair = self.arbitrage_pairs[match_id]
            event_slug = pair["event_slug"]

            # 获取当前获胜方对应的token
            current_winner_token = self.get_token_id_for_winner(
                match_id, change_info["current_winner"]
            )
            # 买入新的获胜方token
            self.buy_token(current_winner_token, event_slug, change_info, match_id)
            # 先平掉所有相关持仓
            self.close_all_positions_for_match(match_id)

            logger.info(
                f"🎯 套利机会执行完成: {event_slug} "
                f"({change_info['prev_home']}-{change_info['prev_away']} -> "
                f"{change_info['current_home']}-{change_info['current_away']}) "
                f"Winner: {change_info['prev_winner']} -> {change_info['current_winner']}"
            )

        except Exception as e:
            logger.error(f"❌ 执行套利交易失败: {e}")

    def close_all_positions_for_match(self, match_id):
        """平掉指定比赛的所有持仓"""
        pair = self.arbitrage_pairs[match_id]
        match_tokens = [pair["home_team_id"], pair["away_team_id"], pair["draw_id"]]

        for token_id in match_tokens:
            if token_id in self.positions:
                self.sell_token(token_id, "POSITION_CLOSE")

    def buy_token(self, token_id, event_slug, change_info, match_id):
        """买入token"""
        try:
            # 创建市价买单
            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=self.amount,
                side=BUY,
            )

            signed_order = self.client.create_market_order(order_args)
            timestamp = int(time.time()) - 1
            resp = self.client.post_order(signed_order, OrderType.FAK)

            logger.info(f"🚀 买入token: {event_slug} ")

            if not resp.get("success"):
                logger.error(f"❌ 买入失败: {resp}")
                return False

            # 获取实际交易数据
            trades = self.client.get_trades(
                TradeParams(asset_id=token_id, after=timestamp)
            )
            if not trades or len(trades) == 0:
                logger.error(f"❌ 获取交易数据失败: {trades}")
                return False

            trade = trades[-1]
            price = float(trade["price"])
            volume = float(trade["size"])
            timestamp = int(trade["match_time"])
            transaction_hash = trade["transaction_hash"]
            trade_hash = trade["id"]

            # 记录持仓
            self.positions[token_id] = {
                "volume": volume,
                "amount": self.amount,
                "entry_price": price,
                "order_id": resp.get("orderID"),
                "event_slug": event_slug,
                "match_id": match_id,
                "timestamp": timestamp,
            }

            # 记录交易
            trade_record = {
                "action": "FOOTBALL_ARBITRAGE_BUY",
                "token_id": token_id,
                "order_id": resp.get("orderID"),
                "price": price,
                "volume": volume,
                "amount": self.amount,
                "entry_price": price,
                "entry_amount": self.amount,
                "pnl": 0.0,
                "event_slug": event_slug,
                "match_id": match_id,
                "change_info": json.dumps(change_info),
                "transaction_hash": transaction_hash,
                "trade_hash": trade_hash,
                "timestamp": timestamp,
                "real_time": int(time.time() * 1000),
            }

            self.trade_history.append(trade_record)
            logger.info(f"✅ 买入成功: {event_slug} @ {price:.3f}")

            return True

        except Exception as e:
            logger.error(f"❌ 买入token失败: {e}")
            return False

    def sell_token(self, token_id, reason):
        """卖出token"""
        try:
            position = self.positions.get(token_id)
            if not position:
                return False

            logger.info(f"🔻 卖出token: {position['event_slug']} ({reason})")

            # 创建市价卖单
            order_args = MarketOrderArgs(
                token_id=token_id,
                amount=position["volume"],
                side=SELL,
            )

            signed_order = self.client.create_market_order(order_args)
            timestamp = int(time.time()) - 1
            resp = self.client.post_order(signed_order, OrderType.FAK)

            if not resp.get("success"):
                logger.error(f"❌ 卖出失败: {resp}")
                return False

            # 获取实际交易数据
            trades = self.client.get_trades(
                TradeParams(asset_id=token_id, after=timestamp)
            )
            if not trades or len(trades) == 0:
                logger.error(f"❌ 获取交易数据失败: {trades}")
                return False

            trade = trades[-1]
            price = float(trade["price"])
            volume = float(trade["size"])
            timestamp = int(trade["match_time"])
            transaction_hash = trade["transaction_hash"]
            trade_hash = trade["id"]

            # 计算盈亏
            exit_amount = volume * price
            entry_amount = position["amount"]
            pnl = exit_amount - entry_amount

            # 记录交易
            trade_record = {
                "action": f"FOOTBALL_ARBITRAGE_SELL_{reason}",
                "token_id": token_id,
                "order_id": resp.get("orderID"),
                "price": price,
                "volume": volume,
                "amount": exit_amount,
                "entry_price": position["entry_price"],
                "entry_amount": entry_amount,
                "pnl": pnl,
                "event_slug": position["event_slug"],
                "match_id": position["match_id"],
                "transaction_hash": transaction_hash,
                "trade_hash": trade_hash,
                "timestamp": timestamp,
                "real_time": int(time.time() * 1000),
            }

            self.trade_history.append(trade_record)

            # 移除持仓
            del self.positions[token_id]

            logger.info(
                f"✅ 卖出成功: {position['event_slug']} @ {price:.3f}, PnL: {pnl:.4f}"
            )

            return True

        except Exception as e:
            logger.error(f"❌ 卖出token失败: {e}")
            return False

    def check_and_save_data(self):
        """检查并保存数据到文件"""
        current_time = time.time()
        if current_time - self.last_save_time >= self.data_save_interval:
            self.save_all_data_to_files()
            self.last_save_time = current_time

    def save_all_data_to_files(self):
        """保存交易数据到文件"""
        try:
            logger.info("💾 开始保存足球套利交易数据...")

            # 保存交易数据
            if self.trade_history:
                trades_file = os.path.join(
                    self.data_dir, "football_arbitrage_trades.parquet"
                )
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
            logger.error(f"❌ 保存交易数据失败: {e}")

    def print_status(self):
        """打印当前状态"""
        if not self.positions and not self.trade_history:
            return

        status_msg = []
        status_msg.append("=" * 60)
        status_msg.append("⚽ 足球套利机器人状态")
        status_msg.append("=" * 60)

        # 显示当前持仓
        status_msg.append(f"📈 当前持仓: {len(self.positions)} 个")
        for token_id, pos in self.positions.items():
            status_msg.append(
                f"  {pos['event_slug']} Entry: {pos['entry_price']:.3f}, "
                f"Volume: {pos['volume']:.2f}"
            )

        # 显示最近交易
        if self.trade_history:
            status_msg.append(f"📋 交易历史: {len(self.trade_history)} 笔")
            recent_trades = self.trade_history[-3:]  # 显示最近3笔交易
            for trade in recent_trades:
                pnl_str = f", PnL: {trade.get('pnl', 0):.4f}" if "pnl" in trade else ""
                status_msg.append(
                    f"  {trade['action']} {trade['event_slug']} @ {trade['price']:.3f}{pnl_str}"
                )

        status_msg.append("=" * 60)

        # 使用 logger 输出状态信息
        for msg in status_msg:
            logger.info(msg)

    def run(self):
        """运行足球套利机器人"""
        logger.info("🚀 启动足球套利机器人...")

        self.running = True
        status_counter = 0

        try:
            while self.running:
                # 清理已完成的任务
                self.cleanup_completed_tasks()

                # 提交新的异步任务处理所有比赛
                for match_id in self.arbitrage_pairs.keys():
                    # 如果该比赛没有正在处理的任务，则提交新任务
                    if match_id not in self.active_tasks:
                        future = self.executor.submit(
                            self.process_single_match, match_id
                        )
                        self.active_tasks[match_id] = future

                # 检查是否需要保存数据
                self.check_and_save_data()

                # 每10次循环打印一次状态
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
            logger.info("🛑 足球套利机器人已停止")

    def stop(self):
        """停止机器人"""
        self.running = False

        # 等待所有任务完成
        logger.info("🛑 等待所有任务完成...")
        for match_id, future in self.active_tasks.items():
            try:
                future.result(timeout=5)  # 最多等待5秒
            except Exception as e:
                logger.error(f"❌ 任务 {match_id} 完成时出错: {e}")

        # 关闭线程池
        logger.info("🛑 正在关闭线程池...")
        self.executor.shutdown(wait=True)
        logger.info("✅ 线程池已关闭")

        # 保存剩余数据
        if self.trade_history:
            logger.info("💾 保存剩余交易数据...")
            self.save_all_data_to_files()


def main():
    # 套利对配置
    arbitrage_pairs = {
        "400021065": {
            "event_slug": "caf-moz-gui-2025-10-09",
            "home_team_id": "51510169207344037272459402265952289412483751823272632682045305169667792923034",
            "away_team_id": "41212443604711135251529006143988876298194069764693315213580279805425510074432",
            "draw_id": "34823910215352741888760221841511308185443070256167567762262533176798779809020",
        },
        "400021068": {
            "event_slug": "caf-som-alg-2025-10-09",
            "away_team_id": "69413724574370190637792635219297472256731983203195236497438837500068601777541",
            "draw_id": "103729730916468568836491828077939612964075563177482467424885438386069904951367",
            "home_team_id": "57527283336714528708641908658509703511975842509568953829918215896011032858752",
        },
        "400021073": {
            "event_slug": "caf-lbr-nam-2025-10-09",
            "home_team_id": "12001051337104701147001472376792017630532712436167555062121399156150329905692",
            "away_team_id": "42420882289300685319571077703744583589964998304616582650028298504997767906",
            "draw_id": "104880686980340780571470066101570560023361788629253008282090769658773982375601",
        },
        "400021064": {
            "event_slug": "caf-bot-uga-2025-10-09",
            "draw_id": "19250662576248185277088321251546723050777664356913480568757752806878861898132",
            "home_team_id": "52158271231516610498663941257284735576470945328808715961257116217859984553610",
            "away_team_id": "31620061673358817358535650627329805250407740062682778620742881505591263953894",
        },
        "400021074": {
            "event_slug": "caf-mal-eqg-2025-10-09",
            "draw_id": "59756462131680099747236890205122394056546984366636141777465281508353864016904",
            "home_team_id": "94504898218852886407250197712118872520160446341334505320600395150546487087665",
            "away_team_id": "105115310197800047818728948416855315965959867584913213373816667646751773963396",
        },
    }
    # TODO:这个因为流动性原因，pm只能提供少部分流动性，并且在事件发生后，流动性会进一步降低。
    # 所以只有第一波吃到流动性，后面就吃不到了，必须要最快的那波才能吃到。

    amount = 5.0
    check_interval = 1

    # 创建足球套利机器人
    bot = FootballArbitrageBot(
        arbitrage_pairs=arbitrage_pairs,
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
