#!/usr/bin/env python3
"""
足球数据保存脚本
专门处理订单簿数据和比赛得分的保存
"""

import requests
import json
import time
import logging
import pandas as pd
import os
from datetime import datetime, timedelta
import pytz
from env_config import LOG_DIR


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

file_handler = logging.FileHandler(f"{LOG_DIR}/save_football_data.log")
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


class FootballDataSaver:
    """足球数据保存器"""

    def __init__(self, arbitrage_pairs, save_interval=60):
        """
        初始化足球数据保存器

        Args:
            arbitrage_pairs: 套利对配置
            save_interval: 保存间隔（秒）
        """
        self.arbitrage_pairs = arbitrage_pairs
        self.save_interval = save_interval

        # 数据获取器
        self.fifa_fetcher = FIFAAPIFetcher()
        self.orderbook_fetcher = PolymarketOrderbookFetcher()

        # 数据存储
        self.orderbook_history = {}  # {token_id: [snapshot1, snapshot2, ...]}
        self.match_scores_history = {}  # {match_id: [score1, score2, ...]}

        # 数据保存配置
        self.data_dir = os.path.join(LOG_DIR, "football_data")
        os.makedirs(self.data_dir, exist_ok=True)

        # 运行状态
        self.running = False

        logger.info(f"🤖 足球数据保存器初始化完成")
        logger.info(f"📊 监控 {len(arbitrage_pairs)} 场比赛")
        logger.info(f"💾 保存间隔: {save_interval}秒")

    def get_all_token_ids(self):
        """获取所有token IDs"""
        token_ids = []
        for match_id, pair in self.arbitrage_pairs.items():
            token_ids.extend(
                [pair["home_team_id"], pair["away_team_id"], pair["draw_id"]]
            )
        return token_ids

    def collect_match_scores(self):
        """收集所有比赛的比分数据"""
        match_scores = {}

        for match_id in self.arbitrage_pairs.keys():
            try:
                match_data = self.fifa_fetcher.get_match_data(match_id)
                if match_data:
                    home_score = match_data["HomeTeam"]["Score"] or 0
                    away_score = match_data["AwayTeam"]["Score"] or 0

                    event_slug = self.arbitrage_pairs[match_id]["event_slug"]

                    score_data = {
                        "timestamp": int(time.time() * 1000),
                        "datetime": datetime.now(pytz.timezone("Asia/Shanghai")),
                        "match_id": match_id,
                        "event_slug": event_slug,
                        "home_score": home_score,
                        "away_score": away_score,
                        "home_team": match_data["HomeTeam"]["TeamName"][0][
                            "Description"
                        ],
                        "away_team": match_data["AwayTeam"]["TeamName"][0][
                            "Description"
                        ],
                        "match_time": match_data.get("MatchTime", "0'"),
                        "period": match_data.get("Period", 0),
                        "match_status": match_data.get("MatchStatus", 0),
                    }

                    match_scores[match_id] = score_data

                    # 存储到历史记录
                    if match_id not in self.match_scores_history:
                        self.match_scores_history[match_id] = []
                    self.match_scores_history[match_id].append(score_data)

            except Exception as e:
                logger.error(f"❌ 收集比赛 {match_id} 比分失败: {e}")

        return match_scores

    def collect_orderbook_data(self, match_scores):
        """收集订单簿数据"""
        all_token_ids = self.get_all_token_ids()
        orderbooks = self.orderbook_fetcher.get_orderbooks(all_token_ids)

        for token_id, book_data in orderbooks.items():
            try:
                # 找到对应的比赛信息
                match_id = None
                event_slug = "unknown"
                for mid, pair in self.arbitrage_pairs.items():
                    if token_id in [
                        pair["home_team_id"],
                        pair["away_team_id"],
                        pair["draw_id"],
                    ]:
                        match_id = mid
                        event_slug = pair["event_slug"]
                        break

                if not match_id:
                    continue

                # 获取当前比分
                current_score = match_scores.get(
                    match_id, {"home_score": 0, "away_score": 0}
                )

                bids = book_data.get("bids", [])
                asks = book_data.get("asks", [])

                if not bids or not asks:
                    continue

                # 获取前三档数据
                top_bids = bids[:3] if len(bids) >= 3 else bids
                top_asks = asks[-3:] if len(asks) >= 3 else asks

                # 构建快照数据
                snapshot = {
                    "timestamp": book_data.get("timestamp", int(time.time() * 1000)),
                    "datetime": datetime.now(pytz.timezone("Asia/Shanghai")),
                    "token_id": token_id,
                    "event_slug": event_slug,
                    "match_id": match_id,
                    "home_score": current_score.get("home_score", 0),
                    "away_score": current_score.get("away_score", 0),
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
                logger.info(
                    f"💾 收集token {token_id} 订单簿数据成功，event_slug: {event_slug} snapshot: {snapshot}"
                )

            except Exception as e:
                logger.error(f"❌ 收集token {token_id} 订单簿数据失败: {e}")

    def save_orderbook_data(self):
        """保存订单簿数据到文件"""
        try:
            logger.info("💾 开始保存订单簿数据...")

            for token_id, history_list in self.orderbook_history.items():
                if not history_list:
                    continue

                # 找到对应的比赛信息
                event_slug = "unknown"
                for pair in self.arbitrage_pairs.values():
                    if token_id in [
                        pair["home_team_id"],
                        pair["away_team_id"],
                        pair["draw_id"],
                    ]:
                        event_slug = pair["event_slug"]
                        break

                # 创建文件名：{event_slug}_{token_id}
                filename = f"{event_slug}_{token_id}.parquet"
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

        except Exception as e:
            logger.error(f"❌ 保存订单簿数据失败: {e}")

    def save_match_scores(self):
        """保存比赛比分数据到文件"""
        try:
            logger.info("💾 开始保存比赛比分数据...")

            for match_id, history_list in self.match_scores_history.items():
                if not history_list:
                    continue

                event_slug = self.arbitrage_pairs[match_id]["event_slug"]

                # 创建文件名：{event_slug}_scores.parquet
                filename = f"{event_slug}_scores.parquet"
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
                logger.info(f"💾 保存了 {len(history_list)} 条比分数据到 {filename}")

                # 清空该 match_id 的历史数据
                self.match_scores_history[match_id] = []

        except Exception as e:
            logger.error(f"❌ 保存比赛比分数据失败: {e}")

    def save_all_data(self):
        """保存所有数据"""
        self.save_orderbook_data()
        self.save_match_scores()

    def run(self):
        """运行数据保存器"""
        logger.info("🚀 启动足球数据保存器...")

        self.running = True
        last_save_time = time.time()

        try:
            while self.running:
                # 收集比分数据
                match_scores = self.collect_match_scores()

                # 收集订单簿数据
                self.collect_orderbook_data(match_scores)

                # 检查是否需要保存数据
                current_time = time.time()
                if current_time - last_save_time >= self.save_interval:
                    self.save_all_data()
                    last_save_time = current_time

                # 等待下次收集
                time.sleep(1)  # 每秒收集一次数据

        except KeyboardInterrupt:
            logger.warning("⚠️ 用户中断，正在停止...")
        except Exception as e:
            logger.error(f"❌ 运行时错误: {e}")
        finally:
            self.running = False
            # 保存剩余数据
            self.save_all_data()
            logger.info("🛑 足球数据保存器已停止")

    def stop(self):
        """停止数据保存器"""
        self.running = False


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

    save_interval = 60  # 60秒保存一次

    # 创建数据保存器
    saver = FootballDataSaver(
        arbitrage_pairs=arbitrage_pairs,
        save_interval=save_interval,
    )

    try:
        saver.run()
    except KeyboardInterrupt:
        logger.warning("⚠️ 程序被用户中断")
    except Exception as e:
        logger.error(f"❌ 程序异常: {e}")
    finally:
        saver.stop()


if __name__ == "__main__":
    main()
