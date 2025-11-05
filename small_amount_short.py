#!/usr/bin/env python3
"""
Small Amount Short Strategy - 做空小成交额代币策略
策略逻辑：
1. 每月根据成交额排名，等权做空排名倒数前N的币
2. 同时做多BTC做对冲
3. 每月末调仓
4. 按天计算收益曲线
5. 包含手续费计算
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime
from util.evaluate import PortfolioMetrics

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import (
    get_month_range,
    serialize_for_json,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)
from load_data.trades_field_loader import get_trade_field_by_month

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SmallAmountShortStrategy:
    """
    做空小成交额代币策略

    策略逻辑：
    1. 每月计算所有符合条件标的的成交额排名
    2. 选择成交额排名倒数N个的币进行做空
    3. 用M月的排名，在M+1月初调仓
    4. 同时做多BTC进行对冲
    5. 计算手续费

    注意：第一个月只计算排名，从第二个月开始才有实际持仓和收益
    """

    def __init__(
        self,
        start_month: str,
        end_month: str,
        symbols_file_path: str,
        frequency: str = "1d",
        n_short: int = 100,
        hedge_ratio: float = 1.0,
        fee_rate: float = 0.0005,
        delay_month: int = 3,
        append_new_symbol: bool = True,
        rebalance: bool = True,
        rebalance_days: int = 30,
        short_strategy: str = "small_amount",
        leverage: float = 1.0,
    ):
        """
        初始化策略

        Args:
            start_month: 开始月份 (YYYYMM) - 注意：第一个周期只用于计算排名，不产生收益
            end_month: 结束月份 (YYYYMM)
            symbols_file_path: symbols.csv文件路径
            frequency: 数据频率 (用于日收益计算，默认"1d")
            n_short: 做空币的数量 (默认100)
            hedge_ratio: BTC对冲比例 (默认1.0，即100%对冲)
            fee_rate: 手续费率 (默认0.0005，即0.05%)
            delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 3)
            append_new_symbol: 是否在回测中添加新上市的币 (默认: True)
                - True: 动态更新标的池，新上市的币满足条件后可以加入
                - False: 只使用start_month时就已存在的币，不添加新币
            rebalance: 是否定期调仓 (默认: True)
                - True: 每rebalance_days天根据新的排名调仓
                - False: 只在第一个周期后建仓一次，后续不再调仓（买入持有）
            rebalance_days: 调仓周期（天数），默认30天
            short_strategy: 做空策略选择 (默认: "small_amount")
                - "small_amount": 选择成交额最小的标的做空
                - "amount_decay": 选择成交额衰减比率最大的标的做空（当期相对上期的衰减）
                - "amount_decay_accelerate": 选择成交额衰减加速度最大的标的做空（三期都衰减且加速衰减）
                - "price_decay": 选择价格下跌最多的标的做空（当期收益率最负）
                - "price_decay_accelerate": 选择价格下跌加速度最大的标的做空（两期都下跌且加速下跌）
            leverage: 杠杆率 (默认: 1.0，即无杠杆)
                - 收益率会乘以杠杆率，例如leverage=2时，收益率为原来的2倍
                - 同时也会放大风险，亏损也会翻倍
        """
        self.start_month = start_month
        self.end_month = end_month
        self.symbols_file_path = symbols_file_path
        self.frequency = frequency
        self.n_short = n_short
        self.hedge_ratio = hedge_ratio
        self.fee_rate = fee_rate
        self.delay_month = delay_month
        self.append_new_symbol = append_new_symbol
        self.rebalance = rebalance
        self.rebalance_days = rebalance_days
        self.short_strategy = short_strategy
        self.leverage = leverage

        # 验证策略参数
        if self.short_strategy not in [
            "small_amount",
            "amount_decay",
            "amount_decay_accelerate",
            "price_decay",
            "price_decay_accelerate",
        ]:
            raise ValueError(
                f"不支持的做空策略: {self.short_strategy}. "
                f"请选择 'small_amount'、'amount_decay'、'amount_decay_accelerate'、'price_decay' 或 'price_decay_accelerate'"
            )

        # 加载symbols及其上市日期
        self.symbols_df = load_symbols_with_listing_date(symbols_file_path)
        logger.info(f"加载 {len(self.symbols_df)} 个交易对信息")

        # 如果不添加新币，则固定标的池为start_month时就已存在的币
        if not self.append_new_symbol:
            self.fixed_symbols = get_symbols_listed_before_month(
                self.symbols_df, self.start_month, self.delay_month
            )
            logger.info(
                f"固定标的池模式: 只使用{self.start_month}之前上市的 {len(self.fixed_symbols)} 个币"
            )

        # 结果存储
        self.monthly_rankings = {}  # 每月的成交额排名
        self.positions = {}  # 每月的持仓
        self.daily_returns = []  # 每日收益率
        self.daily_returns_short = []  # 做空部分的每日收益率
        self.daily_returns_hedge = []  # 对冲部分的每日收益率
        self.rebalance_dates = []  # 调仓日期
        self.transaction_costs = []  # 交易成本

    def calculate_monthly_amount_ranking(self, month: str) -> pd.DataFrame:
        """
        计算某月的成交额排名（只包含符合上市时间要求的标的）

        Args:
            month: 月份 (YYYYMM)

        Returns:
            DataFrame: 包含 symbol, total_amount, rank 的数据框
        """
        # 获取该月符合条件的标的（考虑上市时间和delay_month）
        if self.append_new_symbol:
            # 动态模式：每月重新筛选符合条件的标的
            valid_symbols = get_symbols_listed_before_month(
                self.symbols_df, month, self.delay_month
            )
        else:
            # 固定模式：只使用固定标的池中的币
            valid_symbols = self.fixed_symbols

        logger.info(
            f"计算 {month} 月份的成交额排名，"
            f"{'动态' if self.append_new_symbol else '固定'}标的池: {len(valid_symbols)} 个..."
        )
        amount_data = []

        for symbol in valid_symbols:
            try:
                # 读取该月该币的30m数据
                df = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=month,
                    end_month=month,
                    frequency="30m",
                    columns=["amount"],
                    print_info=False,
                )

                if df.empty or "amount" not in df.columns:
                    continue

                # 计算该月总成交额（直接对30m数据求和）
                total_amount = df["amount"].sum()

                if total_amount > 0:
                    amount_data.append({"symbol": symbol, "total_amount": total_amount})

            except Exception as e:
                logger.warning(f"读取 {symbol} 在 {month} 的数据失败: {e}")
                continue

        # 创建DataFrame并排名
        df_ranking = pd.DataFrame(amount_data)
        if df_ranking.empty:
            logger.warning(f"{month} 月份没有有效的成交额数据")
            return df_ranking

        # 按成交额从大到小排序
        df_ranking = df_ranking.sort_values(
            "total_amount", ascending=False
        ).reset_index(drop=True)
        df_ranking["rank"] = range(1, len(df_ranking) + 1)

        logger.info(
            f"{month} 月份成交额排名完成，共 {len(df_ranking)} 个币，"
            f"成交额范围: {df_ranking['total_amount'].min():.2f} - {df_ranking['total_amount'].max():.2f}"
        )

        return df_ranking

    def get_short_positions(self, df_ranking: pd.DataFrame) -> list:
        """
        获取做空的标的列表

        根据short_strategy参数选择不同的做空逻辑：
        - "small_amount": 选择排名倒数N个（成交额最小）
        - "amount_decay": 已在df_ranking中计算好衰减比率，选择衰减最大的N个
        - "price_decay": 已在df_ranking中计算好价格收益率，选择下跌最多的N个

        Args:
            df_ranking: 成交额排名数据框

        Returns:
            list: 做空标的列表
        """
        if df_ranking.empty:
            return []

        n = min(self.n_short, len(df_ranking))

        if self.short_strategy == "small_amount":
            # 获取排名倒数N个（成交额最小的N个）
            short_symbols = df_ranking.tail(n)["symbol"].tolist()
            logger.info(
                f"[small_amount策略] 选出做空标的 {len(short_symbols)} 个，"
                f"成交额范围: {df_ranking.tail(n)['total_amount'].min():.2f} - "
                f"{df_ranking.tail(n)['total_amount'].max():.2f}"
            )

        elif self.short_strategy == "amount_decay":
            # 检查是否有decay_ratio列（第一个周期可能没有）
            if "decay_ratio" in df_ranking.columns:
                # 选择衰减比率最大的N个（decay_ratio列中最大的）
                # df_ranking已按decay_ratio降序排列
                short_symbols = df_ranking.head(n)["symbol"].tolist()
                logger.info(
                    f"[amount_decay策略] 选出做空标的 {len(short_symbols)} 个，"
                    f"衰减比率范围: {df_ranking.head(n)['decay_ratio'].min():.4f} - "
                    f"{df_ranking.head(n)['decay_ratio'].max():.4f}"
                )
            else:
                # 第一个周期没有decay_ratio，使用small_amount作为回退策略
                short_symbols = df_ranking.tail(n)["symbol"].tolist()
                logger.info(
                    f"[amount_decay策略-首周期] 由于没有前期数据，使用成交额最小策略，"
                    f"选出做空标的 {len(short_symbols)} 个，"
                    f"成交额范围: {df_ranking.tail(n)['total_amount'].min():.2f} - "
                    f"{df_ranking.tail(n)['total_amount'].max():.2f}"
                )

        elif self.short_strategy == "amount_decay_accelerate":
            # 检查是否有amount_decay_accelerate列
            if "amount_decay_accelerate" in df_ranking.columns:
                # 选择衰减加速度最大的N个
                # df_ranking已按amount_decay_accelerate降序排列
                short_symbols = df_ranking.head(n)["symbol"].tolist()
                logger.info(
                    f"[amount_decay_accelerate策略] 选出做空标的 {len(short_symbols)} 个，"
                    f"衰减加速度范围: {df_ranking.head(n)['amount_decay_accelerate'].min():.4f} - "
                    f"{df_ranking.head(n)['amount_decay_accelerate'].max():.4f}, "
                    f"当期衰减比率范围: {df_ranking.head(n)['decay_ratio_current'].min():.4f} - "
                    f"{df_ranking.head(n)['decay_ratio_current'].max():.4f}"
                )
            else:
                # 没有足够数据，使用small_amount作为回退策略
                short_symbols = df_ranking.tail(n)["symbol"].tolist()
                logger.info(
                    f"[amount_decay_accelerate策略-回退] 由于没有足够数据，使用成交额最小策略，"
                    f"选出做空标的 {len(short_symbols)} 个，"
                    f"成交额范围: {df_ranking.tail(n)['total_amount'].min():.2f} - "
                    f"{df_ranking.tail(n)['total_amount'].max():.2f}"
                )

        elif self.short_strategy == "price_decay":
            # 检查是否有price_return列
            if "price_return" in df_ranking.columns:
                # 选择价格下跌最多的N个（price_return最负的）
                # df_ranking已按price_return升序排列
                short_symbols = df_ranking.head(n)["symbol"].tolist()
                logger.info(
                    f"[price_decay策略] 选出做空标的 {len(short_symbols)} 个，"
                    f"收益率范围: {df_ranking.head(n)['price_return'].min():.4%} - "
                    f"{df_ranking.head(n)['price_return'].max():.4%}"
                )
            else:
                # 没有price_return，使用small_amount作为回退策略
                short_symbols = df_ranking.tail(n)["symbol"].tolist()
                logger.info(
                    f"[price_decay策略-回退] 由于没有价格数据，使用成交额最小策略，"
                    f"选出做空标的 {len(short_symbols)} 个，"
                    f"成交额范围: {df_ranking.tail(n)['total_amount'].min():.2f} - "
                    f"{df_ranking.tail(n)['total_amount'].max():.2f}"
                )

        elif self.short_strategy == "price_decay_accelerate":
            # 检查是否有price_accelerate列
            if "price_accelerate" in df_ranking.columns:
                # 选择下跌加速度最大的N个（price_accelerate最大的）
                # df_ranking已按price_accelerate降序排列
                short_symbols = df_ranking.head(n)["symbol"].tolist()
                logger.info(
                    f"[price_decay_accelerate策略] 选出做空标的 {len(short_symbols)} 个，"
                    f"下跌加速度范围: {df_ranking.head(n)['price_accelerate'].min():.4f} - "
                    f"{df_ranking.head(n)['price_accelerate'].max():.4f}, "
                    f"当期收益率范围: {df_ranking.head(n)['price_return'].min():.4%} - "
                    f"{df_ranking.head(n)['price_return'].max():.4%}"
                )
            else:
                # 没有price_accelerate，使用small_amount作为回退策略
                short_symbols = df_ranking.tail(n)["symbol"].tolist()
                logger.info(
                    f"[price_decay_accelerate策略-回退] 由于没有足够数据，使用成交额最小策略，"
                    f"选出做空标的 {len(short_symbols)} 个，"
                    f"成交额范围: {df_ranking.tail(n)['total_amount'].min():.2f} - "
                    f"{df_ranking.tail(n)['total_amount'].max():.2f}"
                )

        return short_symbols

    def calculate_period_amount_ranking(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        prev_start_date: pd.Timestamp = None,
        prev_end_date: pd.Timestamp = None,
        prev_prev_start_date: pd.Timestamp = None,
        prev_prev_end_date: pd.Timestamp = None,
    ) -> pd.DataFrame:
        """
        计算指定时间段内的成交额排名

        如果提供了prev_start_date和prev_end_date，则计算成交额衰减比率
        衰减比率 = (prev_amount - current_amount) / prev_amount

        如果提供了prev_prev_start_date和prev_prev_end_date，则计算成交额衰减加速度

        Args:
            start_date: 当前周期开始日期
            end_date: 当前周期结束日期
            prev_start_date: 前一周期开始日期（可选，用于计算衰减比率）
            prev_end_date: 前一周期结束日期（可选，用于计算衰减比率）
            prev_prev_start_date: 前前周期开始日期（可选，用于计算衰减加速度）
            prev_prev_end_date: 前前周期结束日期（可选，用于计算衰减加速度）

        Returns:
            DataFrame: 包含symbol和amount的排名数据
                     如果计算衰减，还包含decay_ratio列
                     如果计算加速度，还包含amount_decay_accelerate列
        """
        # 获取当前周期的月份范围（用于确定有效标的）
        current_month = end_date.strftime("%Y%m")

        # 获取有效标的
        valid_symbols = get_symbols_listed_before_month(
            self.symbols_df,
            current_month,
            self.delay_month,
        )

        if not valid_symbols:
            logger.warning(
                f"{start_date.date()} - {end_date.date()} 没有符合条件的标的"
            )
            return pd.DataFrame(columns=["symbol", "total_amount"])

        logger.info(
            f"计算 {start_date.date()} - {end_date.date()} 期间成交额排名，"
            f"符合条件的标的: {len(valid_symbols)} 个"
        )

        # 计算每个标的在该时间段的总成交额
        amounts = []
        for symbol in valid_symbols:
            try:
                # 获取该时间段的数据（30m频率）
                start_month = start_date.strftime("%Y%m")
                end_month = end_date.strftime("%Y%m")

                df = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency="30m",
                    columns=["amount"],
                    print_info=False,
                )

                if not df.empty:
                    # 过滤出该时间段内的数据
                    df = df[(df.index >= start_date) & (df.index <= end_date)]
                    total_amount = df["amount"].sum()
                    amounts.append({"symbol": symbol, "total_amount": total_amount})
            except Exception as e:
                logger.debug(f"获取 {symbol} 成交额失败: {e}")
                continue

        if not amounts:
            logger.warning(
                f"{start_date.date()} - {end_date.date()} 没有可用的成交额数据"
            )
            return pd.DataFrame(columns=["symbol", "total_amount"])

        df_ranking = pd.DataFrame(amounts)

        # 如果使用amount_decay_accelerate策略，计算成交额衰减加速度
        if (
            self.short_strategy == "amount_decay_accelerate"
            and prev_start_date is not None
            and prev_end_date is not None
            and prev_prev_start_date is not None
            and prev_prev_end_date is not None
        ):
            logger.info(
                f"计算三个周期的成交额衰减加速度: "
                f"{prev_prev_start_date.date()}-{prev_prev_end_date.date()}, "
                f"{prev_start_date.date()}-{prev_end_date.date()}, "
                f"{start_date.date()}-{end_date.date()}"
            )

            # 计算前前周期和前一周期的成交额
            prev_amounts = {}
            prev_prev_amounts = {}

            for symbol in valid_symbols:
                # 计算前一周期成交额
                try:
                    prev_start_month = prev_start_date.strftime("%Y%m")
                    prev_end_month = prev_end_date.strftime("%Y%m")

                    df_prev = get_trade_field_by_month(
                        symbol=symbol,
                        start_month=prev_start_month,
                        end_month=prev_end_month,
                        frequency="30m",
                        columns=["amount"],
                        print_info=False,
                    )

                    if not df_prev.empty:
                        df_prev = df_prev[
                            (df_prev.index >= prev_start_date)
                            & (df_prev.index <= prev_end_date)
                        ]
                        prev_total = df_prev["amount"].sum()
                        prev_amounts[symbol] = prev_total
                except Exception as e:
                    logger.debug(f"获取 {symbol} 前期成交额失败: {e}")
                    continue

                # 计算前前周期成交额
                try:
                    prev_prev_start_month = prev_prev_start_date.strftime("%Y%m")
                    prev_prev_end_month = prev_prev_end_date.strftime("%Y%m")

                    df_prev_prev = get_trade_field_by_month(
                        symbol=symbol,
                        start_month=prev_prev_start_month,
                        end_month=prev_prev_end_month,
                        frequency="30m",
                        columns=["amount"],
                        print_info=False,
                    )

                    if not df_prev_prev.empty:
                        df_prev_prev = df_prev_prev[
                            (df_prev_prev.index >= prev_prev_start_date)
                            & (df_prev_prev.index <= prev_prev_end_date)
                        ]
                        prev_prev_total = df_prev_prev["amount"].sum()
                        prev_prev_amounts[symbol] = prev_prev_total
                except Exception as e:
                    logger.debug(f"获取 {symbol} 前前期成交额失败: {e}")
                    continue

            # 计算衰减比率和衰减加速度
            decay_ratio_1_list = []  # 前前期到前期的衰减比率
            decay_ratio_2_list = []  # 前期到当期的衰减比率
            decay_accelerate_list = []  # 衰减加速度

            for _, row in df_ranking.iterrows():
                symbol = row["symbol"]
                current_amount = row["total_amount"]

                if (
                    symbol in prev_amounts
                    and symbol in prev_prev_amounts
                    and prev_amounts[symbol] > 0
                    and prev_prev_amounts[symbol] > 0
                    and current_amount > 0
                ):
                    prev_amount = prev_amounts[symbol]
                    prev_prev_amount = prev_prev_amounts[symbol]

                    # 衰减比率1: (前前期 - 前期) / 前前期
                    decay_ratio_1 = (prev_prev_amount - prev_amount) / prev_prev_amount

                    # 衰减比率2: (前期 - 当期) / 前期
                    decay_ratio_2 = (prev_amount - current_amount) / prev_amount

                    # 衰减加速度 = 衰减比率2 - 衰减比率1
                    # 正值表示衰减在加速
                    decay_accelerate = decay_ratio_2 - decay_ratio_1

                    decay_ratio_1_list.append(decay_ratio_1)
                    decay_ratio_2_list.append(decay_ratio_2)
                    decay_accelerate_list.append(decay_accelerate)
                else:
                    decay_ratio_1_list.append(np.nan)
                    decay_ratio_2_list.append(np.nan)
                    decay_accelerate_list.append(np.nan)

            df_ranking["decay_ratio_prev"] = decay_ratio_1_list
            df_ranking["decay_ratio_current"] = decay_ratio_2_list
            df_ranking["amount_decay_accelerate"] = decay_accelerate_list

            # 筛选条件：三个周期都必须衰减（衰减比率都为正）
            df_ranking = df_ranking[df_ranking["decay_ratio_prev"] > 0]
            df_ranking = df_ranking[df_ranking["decay_ratio_current"] > 0].copy()

            # 筛选条件：衰减在加速（加速度为正）
            df_ranking = df_ranking[df_ranking["amount_decay_accelerate"] > 0].copy()

            # 移除没有完整数据的标的
            df_ranking = df_ranking.dropna(
                subset=[
                    "amount_decay_accelerate",
                    "decay_ratio_current",
                    "decay_ratio_prev",
                ]
            )

            # 按衰减加速度降序排列（衰减加速最大的排在前面）
            df_ranking = df_ranking.sort_values(
                "amount_decay_accelerate", ascending=False
            ).reset_index(drop=True)

            logger.info(
                f"成交额衰减加速度计算完成: {len(df_ranking)} 个标的（三期均衰减且加速）, "
                f"衰减加速度范围: {df_ranking['amount_decay_accelerate'].min():.4f} - {df_ranking['amount_decay_accelerate'].max():.4f}, "
                f"当期衰减比率范围: {df_ranking['decay_ratio_current'].min():.4f} - {df_ranking['decay_ratio_current'].max():.4f}"
            )

        # 如果使用price_decay_accelerate策略，计算价格加速度
        elif (
            self.short_strategy == "price_decay_accelerate"
            and prev_start_date is not None
            and prev_end_date is not None
        ):
            logger.info(
                f"计算 {start_date.date()} - {end_date.date()} 期间价格收益率和加速度"
            )

            # 计算当前周期和前一周期的价格收益率
            price_returns_current = []
            price_returns_prev = []

            for _, row in df_ranking.iterrows():
                symbol = row["symbol"]

                # 计算当前周期收益率
                try:
                    start_month = start_date.strftime("%Y%m")
                    end_month = end_date.strftime("%Y%m")

                    df_price = get_trade_field_by_month(
                        symbol=symbol,
                        start_month=start_month,
                        end_month=end_month,
                        frequency="30m",
                        columns=["close"],
                        print_info=False,
                    )

                    if not df_price.empty:
                        df_price = df_price[
                            (df_price.index >= start_date)
                            & (df_price.index <= end_date)
                        ]

                        if len(df_price) >= 2:
                            start_price = df_price["close"].iloc[0]
                            end_price = df_price["close"].iloc[-1]

                            if start_price > 0:
                                price_return = (end_price - start_price) / start_price
                                price_returns_current.append(price_return)
                            else:
                                price_returns_current.append(np.nan)
                        else:
                            price_returns_current.append(np.nan)
                    else:
                        price_returns_current.append(np.nan)
                except Exception as e:
                    logger.debug(f"获取 {symbol} 当期价格数据失败: {e}")
                    price_returns_current.append(np.nan)

                # 计算前一周期收益率
                try:
                    prev_start_month = prev_start_date.strftime("%Y%m")
                    prev_end_month = prev_end_date.strftime("%Y%m")

                    df_price_prev = get_trade_field_by_month(
                        symbol=symbol,
                        start_month=prev_start_month,
                        end_month=prev_end_month,
                        frequency="30m",
                        columns=["close"],
                        print_info=False,
                    )

                    if not df_price_prev.empty:
                        df_price_prev = df_price_prev[
                            (df_price_prev.index >= prev_start_date)
                            & (df_price_prev.index <= prev_end_date)
                        ]

                        if len(df_price_prev) >= 2:
                            prev_start_price = df_price_prev["close"].iloc[0]
                            prev_end_price = df_price_prev["close"].iloc[-1]

                            if prev_start_price > 0:
                                prev_price_return = (
                                    prev_end_price - prev_start_price
                                ) / prev_start_price
                                price_returns_prev.append(prev_price_return)
                            else:
                                price_returns_prev.append(np.nan)
                        else:
                            price_returns_prev.append(np.nan)
                    else:
                        price_returns_prev.append(np.nan)
                except Exception as e:
                    logger.debug(f"获取 {symbol} 前期价格数据失败: {e}")
                    price_returns_prev.append(np.nan)

            df_ranking["price_return"] = price_returns_current
            df_ranking["price_return_prev"] = price_returns_prev

            # 计算价格加速度：当期收益率 - 前期收益率
            # 如果当期-10%，前期-5%，加速度=-10%-(-5%)=-5%，负值表示下跌加速
            # 我们需要找下跌加速的，即当期收益率更负，加速度为负值
            # 为了方便排序，我们取相反数，即 前期收益率 - 当期收益率
            # 这样加速度为正表示下跌加速
            df_ranking["price_accelerate"] = (
                df_ranking["price_return_prev"] - df_ranking["price_return"]
            )

            # 筛选条件：两个周期都必须下跌（收益率都为负）
            df_ranking = df_ranking[
                (df_ranking["price_return"] < 0) & (df_ranking["price_return_prev"] < 0)
            ].copy()

            # 筛选条件：加速度为正
            df_ranking = df_ranking[df_ranking["price_accelerate"] >= 0].copy()

            # 移除没有完整数据的标的
            df_ranking = df_ranking.dropna(
                subset=["price_accelerate", "price_return", "price_return_prev"]
            )

            # 按加速度降序排列（下跌加速最大的排在前面）
            df_ranking = df_ranking.sort_values(
                "price_accelerate", ascending=False
            ).reset_index(drop=True)

            logger.info(
                f"价格加速度计算完成: {len(df_ranking)} 个标的（两期均下跌）, "
                f"加速度范围: {df_ranking['price_accelerate'].min():.4f} - {df_ranking['price_accelerate'].max():.4f}, "
                f"当期收益率范围: {df_ranking['price_return'].min():.4%} - {df_ranking['price_return'].max():.4%}"
            )

        # 如果使用price_decay策略，计算价格收益率
        elif self.short_strategy == "price_decay":
            logger.info(f"计算 {start_date.date()} - {end_date.date()} 期间价格收益率")

            # 计算每个标的在该时间段的价格收益率
            price_returns = []
            for _, row in df_ranking.iterrows():
                symbol = row["symbol"]
                try:
                    start_month = start_date.strftime("%Y%m")
                    end_month = end_date.strftime("%Y%m")

                    df_price = get_trade_field_by_month(
                        symbol=symbol,
                        start_month=start_month,
                        end_month=end_month,
                        frequency="30m",
                        columns=["close"],
                        print_info=False,
                    )

                    if not df_price.empty:
                        df_price = df_price[
                            (df_price.index >= start_date)
                            & (df_price.index <= end_date)
                        ]

                        if len(df_price) >= 2:
                            # 计算收益率：(最后价格 - 第一价格) / 第一价格
                            start_price = df_price["close"].iloc[0]
                            end_price = df_price["close"].iloc[-1]

                            if start_price > 0:
                                price_return = (end_price - start_price) / start_price
                                price_returns.append(price_return)
                            else:
                                price_returns.append(np.nan)
                        else:
                            price_returns.append(np.nan)
                    else:
                        price_returns.append(np.nan)
                except Exception as e:
                    logger.debug(f"获取 {symbol} 价格数据失败: {e}")
                    price_returns.append(np.nan)

            df_ranking["price_return"] = price_returns

            # 移除没有价格数据的标的
            df_ranking = df_ranking.dropna(subset=["price_return"])

            # 按价格收益率升序排列（下跌最多的排在前面）
            df_ranking = df_ranking.sort_values(
                "price_return", ascending=True
            ).reset_index(drop=True)

            logger.info(
                f"价格收益率计算完成: {len(df_ranking)} 个标的, "
                f"收益率范围: {df_ranking['price_return'].min():.4%} - {df_ranking['price_return'].max():.4%}"
            )

        # 如果使用amount_decay策略且提供了前一周期数据，计算衰减比率
        elif (
            self.short_strategy == "amount_decay"
            and prev_start_date is not None
            and prev_end_date is not None
        ):
            logger.info(
                f"计算 {prev_start_date.date()} - {prev_end_date.date()} 期间成交额（用于衰减比率计算）"
            )

            # 计算前一周期的成交额
            prev_amounts = {}
            for symbol in valid_symbols:
                try:
                    prev_start_month = prev_start_date.strftime("%Y%m")
                    prev_end_month = prev_end_date.strftime("%Y%m")

                    df_prev = get_trade_field_by_month(
                        symbol=symbol,
                        start_month=prev_start_month,
                        end_month=prev_end_month,
                        frequency="30m",
                        columns=["amount"],
                        print_info=False,
                    )

                    if not df_prev.empty:
                        df_prev = df_prev[
                            (df_prev.index >= prev_start_date)
                            & (df_prev.index <= prev_end_date)
                        ]
                        prev_total = df_prev["amount"].sum()
                        prev_amounts[symbol] = prev_total
                except Exception as e:
                    logger.debug(f"获取 {symbol} 前期成交额失败: {e}")
                    continue

            # 计算衰减比率
            decay_ratios = []
            for _, row in df_ranking.iterrows():
                symbol = row["symbol"]
                current_amount = row["total_amount"]

                if symbol in prev_amounts and prev_amounts[symbol] > 0:
                    prev_amount = prev_amounts[symbol]
                    # 衰减比率 = (prev - current) / prev
                    # 正值表示衰减，负值表示增长
                    decay_ratio = (prev_amount - current_amount) / prev_amount
                    decay_ratios.append(decay_ratio)
                else:
                    # 如果没有前期数据，设为NaN或最小值
                    decay_ratios.append(np.nan)

            df_ranking["decay_ratio"] = decay_ratios

            # 移除没有衰减比率数据的标的
            df_ranking = df_ranking.dropna(subset=["decay_ratio"])

            # 按衰减比率降序排列（衰减最大的排在前面）
            df_ranking = df_ranking.sort_values(
                "decay_ratio", ascending=False
            ).reset_index(drop=True)

            logger.info(
                f"衰减比率计算完成: {len(df_ranking)} 个标的, "
                f"衰减比率范围: {df_ranking['decay_ratio'].min():.4f} - {df_ranking['decay_ratio'].max():.4f}"
            )
        else:
            # small_amount策略，按成交额升序排列
            df_ranking = df_ranking.sort_values(
                "total_amount", ascending=True
            ).reset_index(drop=True)

            logger.info(
                f"成交额排名完成: {len(df_ranking)} 个标的, "
                f"最小成交额: {df_ranking['total_amount'].min():.2f}, "
                f"最大成交额: {df_ranking['total_amount'].max():.2f}"
            )

        return df_ranking

    def calculate_transaction_cost(
        self, old_positions: list, new_positions: list
    ) -> float:
        """
        计算调仓的交易成本（考虑等权仓位、对冲比例和杠杆率）

        逻辑：
        - 总资金分配：(1-hedge_ratio) 用于做空，hedge_ratio 用于对冲
        - 做空部分：等权分配给n个标的，每个标的权重 = (1-hedge_ratio)/n
        - 调仓时：
          * 平仓一个标的，交易规模 = (1-hedge_ratio)/n_old
          * 开仓一个标的，交易规模 = (1-hedge_ratio)/n_new
          * 手续费 = 交易规模 * fee_rate * leverage（杠杆倍数）

        注意：使用杠杆时，实际交易的名义金额会增加，手续费也相应增加

        Args:
            old_positions: 旧持仓列表
            new_positions: 新持仓列表

        Returns:
            float: 交易成本（占总组合的比例）
        """
        if not old_positions:
            # 首次建仓，所有标的都需要交易
            if len(new_positions) == 0:
                return 0

            # 开仓所有标的，每个标的权重为 1/len(new_positions)
            # 总交易规模 = len(new_positions) * (1/len(new_positions)) = 1（相对于做空部分）
            # 做空部分占总资金的 (1-hedge_ratio)，手续费 = (1-hedge_ratio) * fee_rate
            # BTC对冲部分占总资金的 hedge_ratio，手续费 = hedge_ratio * fee_rate
            # 总成本 = (1-hedge_ratio) * fee_rate + hedge_ratio * fee_rate = fee_rate
            # 使用杠杆时，交易的名义金额增加，所以手续费也要乘以杠杆率
            transaction_cost = self.fee_rate * self.leverage

            logger.info(
                f"首次建仓成本计算: 开仓{len(new_positions)}个标的, "
                f"做空比例={(1-self.hedge_ratio):.2%}, 对冲比例={self.hedge_ratio:.2%}, "
                f"杠杆率={self.leverage:.1f}x, "
                f"总成本={transaction_cost:.4%}"
            )
            return transaction_cost

        # 计算需要调整的标的数量
        old_set = set(old_positions)
        new_set = set(new_positions)

        # 需要平仓的标的
        to_close = old_set - new_set
        # 需要开仓的标的
        to_open = new_set - old_set

        if len(to_close) == 0 and len(to_open) == 0:
            return 0

        # 使用新仓位数量作为分母（因为这是目标持仓数）
        n_positions = (
            len(new_positions) if len(new_positions) > 0 else len(old_positions)
        )

        # 平仓交易规模：每个标的权重为 1/old_count
        close_volume = (
            len(to_close) / len(old_positions) if len(old_positions) > 0 else 0
        )
        # 开仓交易规模：每个标的权重为 1/new_count
        open_volume = len(to_open) / len(new_positions) if len(new_positions) > 0 else 0

        # 总交易规模（做空部分）
        total_volume = close_volume + open_volume

        # 总手续费 = 交易规模 * 手续费率 * 做空占比 * 杠杆率
        # 因为做空部分只占总资金的 (1-hedge_ratio)
        # 使用杠杆时，交易的名义金额增加，所以手续费也要乘以杠杆率
        transaction_cost = (
            total_volume * self.fee_rate * (1 - self.hedge_ratio) * self.leverage
        )

        logger.info(
            f"调仓成本计算: 平仓{len(to_close)}个(规模{close_volume:.2%}), "
            f"开仓{len(to_open)}个(规模{open_volume:.2%}), "
            f"做空占比={(1-self.hedge_ratio):.2%}, "
            f"杠杆率={self.leverage:.1f}x, "
            f"总成本={transaction_cost:.4%}"
        )

        return transaction_cost

    def calculate_daily_returns(self) -> pd.DataFrame:
        """
        计算每日收益率

        调仓逻辑：
        - 使用前N天的成交额排名，在第N+1天调仓
        - 例如：第1-30天的排名 -> 第31天调仓，持有rebalance_days天
        - 第一个周期只计算排名，不进行交易
        - 从第二个周期开始才会有持仓和收益

        收益率说明：
        - return: 组合策略收益（应用杠杆，扣除交易成本）
        - short_return: 纯做空收益（不带杠杆，用于对照）
        - hedge_return: BTC对冲收益（不带杠杆，用于对照）

        Returns:
            DataFrame: 包含日期和收益率的数据框
        """
        logger.info("开始计算每日收益率...")

        # 获取所有月份（用于数据加载）
        months = get_month_range(self.start_month, self.end_month)

        # 构建完整的日期索引
        logger.info("构建交易日历...")
        all_dates = []
        for month in months:
            try:
                # 使用BTC作为参考，获取交易日历（从30m数据转换）
                df_btc_30m = get_trade_field_by_month(
                    symbol="BTCUSDT",
                    start_month=month,
                    end_month=month,
                    frequency="30m",
                    columns=["close"],
                    print_info=False,
                )
                if not df_btc_30m.empty:
                    # 转换为目标频率
                    df_btc_resampled = df_btc_30m.resample(self.frequency).last()
                    df_btc_resampled.dropna(inplace=True)
                    all_dates.extend(df_btc_resampled.index.tolist())
            except Exception as e:
                logger.warning(f"获取 {month} 交易日历失败: {e}")

        all_dates = sorted(set(all_dates))
        logger.info(f"共 {len(all_dates)} 个交易日")

        if len(all_dates) == 0:
            logger.error("没有可用的交易日数据")
            return pd.DataFrame()

        # 计算调仓日期和对应的持仓
        rebalance_schedule = {}  # {date: positions}

        if self.rebalance:
            # 定期调仓模式：每rebalance_days天计算一次排名
            logger.info(f"定期调仓模式: 每{self.rebalance_days}天调仓一次")

            period_idx = 0
            while period_idx * self.rebalance_days < len(all_dates):
                # 计算排名周期的起止日期
                ranking_start_idx = period_idx * self.rebalance_days
                ranking_end_idx = min(
                    (period_idx + 1) * self.rebalance_days - 1, len(all_dates) - 1
                )

                ranking_start_date = all_dates[ranking_start_idx]
                ranking_end_date = all_dates[ranking_end_idx]

                # 对于需要前期数据的策略，准备前期日期
                prev_start_date = None
                prev_end_date = None
                prev_prev_start_date = None
                prev_prev_end_date = None

                if (
                    self.short_strategy in ["amount_decay", "price_decay_accelerate"]
                    and period_idx > 0
                ):
                    # 需要一个前期周期
                    prev_start_idx = (period_idx - 1) * self.rebalance_days
                    prev_end_idx = min(
                        period_idx * self.rebalance_days - 1, len(all_dates) - 1
                    )
                    prev_start_date = all_dates[prev_start_idx]
                    prev_end_date = all_dates[prev_end_idx]

                if self.short_strategy == "amount_decay_accelerate" and period_idx > 1:
                    # 需要两个前期周期
                    prev_start_idx = (period_idx - 1) * self.rebalance_days
                    prev_end_idx = min(
                        period_idx * self.rebalance_days - 1, len(all_dates) - 1
                    )
                    prev_start_date = all_dates[prev_start_idx]
                    prev_end_date = all_dates[prev_end_idx]

                    prev_prev_start_idx = (period_idx - 2) * self.rebalance_days
                    prev_prev_end_idx = min(
                        (period_idx - 1) * self.rebalance_days - 1, len(all_dates) - 1
                    )
                    prev_prev_start_date = all_dates[prev_prev_start_idx]
                    prev_prev_end_date = all_dates[prev_prev_end_idx]

                # 计算该周期的排名
                df_ranking = self.calculate_period_amount_ranking(
                    ranking_start_date,
                    ranking_end_date,
                    prev_start_date,
                    prev_end_date,
                    prev_prev_start_date,
                    prev_prev_end_date,
                )

                if not df_ranking.empty:
                    short_positions = self.get_short_positions(df_ranking)

                    # 下一个周期的第一天使用这个排名
                    next_period_start_idx = (period_idx + 1) * self.rebalance_days
                    if next_period_start_idx < len(all_dates):
                        rebalance_date = all_dates[next_period_start_idx]
                        rebalance_schedule[rebalance_date] = short_positions

                        logger.info(
                            f"周期{period_idx}: {ranking_start_date.date()} - {ranking_end_date.date()} "
                            f"排名完成，将在 {rebalance_date.date()} 调仓，"
                            f"做空 {len(short_positions)} 个币"
                        )

                period_idx += 1
        else:
            # 买入持有模式：只计算第一个周期的排名
            logger.info(
                f"买入持有模式: 使用前{self.rebalance_days}天的排名，后续不再调仓"
            )

            if len(all_dates) >= self.rebalance_days:
                ranking_start_date = all_dates[0]
                ranking_end_date = all_dates[self.rebalance_days - 1]

                # 对于需要前期数据的策略，买入持有模式需要特殊处理
                prev_start_date = None
                prev_end_date = None
                prev_prev_start_date = None
                prev_prev_end_date = None

                if self.short_strategy in ["amount_decay", "price_decay_accelerate"]:
                    if len(all_dates) >= 2 * self.rebalance_days:
                        # 使用第一个周期作为prev，第二个周期作为current
                        prev_start_date = all_dates[0]
                        prev_end_date = all_dates[self.rebalance_days - 1]
                        ranking_start_date = all_dates[self.rebalance_days]
                        ranking_end_date = all_dates[2 * self.rebalance_days - 1]
                        logger.info(
                            f"{self.short_strategy}策略在买入持有模式下，需要两个周期的数据进行比较"
                        )
                    else:
                        logger.warning(
                            f"{self.short_strategy}策略需要至少{2 * self.rebalance_days}天的数据，"
                            f"当前只有{len(all_dates)}天，无法使用"
                        )

                if self.short_strategy == "amount_decay_accelerate":
                    if len(all_dates) >= 3 * self.rebalance_days:
                        # 需要三个周期的数据
                        prev_prev_start_date = all_dates[0]
                        prev_prev_end_date = all_dates[self.rebalance_days - 1]
                        prev_start_date = all_dates[self.rebalance_days]
                        prev_end_date = all_dates[2 * self.rebalance_days - 1]
                        ranking_start_date = all_dates[2 * self.rebalance_days]
                        ranking_end_date = all_dates[3 * self.rebalance_days - 1]
                        logger.info(
                            f"{self.short_strategy}策略在买入持有模式下，需要三个周期的数据进行比较"
                        )
                    else:
                        logger.warning(
                            f"{self.short_strategy}策略需要至少{3 * self.rebalance_days}天的数据，"
                            f"当前只有{len(all_dates)}天，无法使用"
                        )

                df_ranking = self.calculate_period_amount_ranking(
                    ranking_start_date,
                    ranking_end_date,
                    prev_start_date,
                    prev_end_date,
                    prev_prev_start_date,
                    prev_prev_end_date,
                )

                if not df_ranking.empty:
                    short_positions = self.get_short_positions(df_ranking)
                    # 在排名周期结束后调仓，后续不再改变
                    if (
                        self.short_strategy == "amount_decay_accelerate"
                        and len(all_dates) >= 3 * self.rebalance_days
                    ):
                        rebalance_date = all_dates[3 * self.rebalance_days]
                    elif (
                        self.short_strategy
                        in ["amount_decay", "price_decay_accelerate"]
                        and len(all_dates) >= 2 * self.rebalance_days
                    ):
                        rebalance_date = all_dates[2 * self.rebalance_days]
                    else:
                        rebalance_date = all_dates[self.rebalance_days]

                    if rebalance_date:
                        rebalance_schedule[rebalance_date] = short_positions

                        logger.info(
                            f"排名周期: {ranking_start_date.date()} - {ranking_end_date.date()}, "
                            f"将在 {rebalance_date.date()} 建仓，"
                            f"做空 {len(short_positions)} 个币，后续不再调仓"
                        )

        if not rebalance_schedule:
            logger.error("没有生成任何调仓计划")
            return pd.DataFrame()

        # 获取所有需要加载数据的标的，并记录每个标的第一次出现的日期
        symbol_first_date = {}
        for date, positions in sorted(rebalance_schedule.items()):
            for symbol in positions:
                if symbol not in symbol_first_date:
                    symbol_first_date[symbol] = date

        logger.info(f"需要加载数据的标的数量: {len(symbol_first_date)}")

        # 加载标的数据
        symbol_data = {}
        for symbol, first_date in symbol_first_date.items():
            try:
                # 从该标的第一次出现的月份开始加载数据
                first_month = first_date.strftime("%Y%m")

                df_30m = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=first_month,
                    end_month=self.end_month,
                    frequency="30m",
                    columns=["close"],
                    print_info=False,
                )
                if not df_30m.empty:
                    # 转换为目标频率
                    df = df_30m.resample(self.frequency).last()
                    df.dropna(inplace=True)

                    if not df.empty:
                        # 计算收益率
                        df["return"] = df["close"].pct_change()
                        symbol_data[symbol] = df
                        logger.debug(
                            f"{symbol}: 从{first_month}加载数据，共{len(df)}条记录"
                        )
            except Exception as e:
                logger.warning(f"加载 {symbol} 数据失败: {e}")

        # 加载BTC数据用于对冲
        logger.info("加载BTC数据用于对冲...")
        try:
            # 从30m数据加载
            df_btc_30m = get_trade_field_by_month(
                symbol="BTCUSDT",
                start_month=self.start_month,
                end_month=self.end_month,
                frequency="30m",
                columns=["close"],
                print_info=False,
            )
            # 转换为目标频率
            df_btc = df_btc_30m.resample(self.frequency).last()
            df_btc.dropna(inplace=True)
            df_btc["return"] = df_btc["close"].pct_change()
        except Exception as e:
            logger.error(f"加载BTC数据失败: {e}")
            return pd.DataFrame()

        # 计算每日收益
        daily_returns = []
        daily_returns_short = []
        daily_returns_hedge = []
        rebalance_dates = []
        transaction_costs = []

        current_positions = []

        for i, date in enumerate(all_dates):
            # 检查是否是调仓日
            rebalanced = False
            if date in rebalance_schedule:
                new_positions = rebalance_schedule[date]

                # 检查是否需要调仓
                if set(new_positions) != set(current_positions):
                    # 计算变动的标的
                    old_set = set(current_positions)
                    new_set = set(new_positions)
                    to_close = old_set - new_set  # 需要平仓的
                    to_open = new_set - old_set  # 需要开仓的
                    to_keep = old_set & new_set  # 继续持有的

                    # 计算交易成本
                    txn_cost = self.calculate_transaction_cost(
                        current_positions, new_positions
                    )
                    transaction_costs.append(txn_cost)
                    rebalance_dates.append(date)
                    current_positions = new_positions
                    rebalanced = True

                    # 区分首次建仓和后续调仓
                    if not old_set:
                        logger.info(
                            f"{date.strftime('%Y-%m-%d')} 首次建仓: "
                            f"开仓={len(to_open)}个标的, "
                            f"交易成本={txn_cost:.4%}"
                        )
                    else:
                        logger.info(
                            f"{date.strftime('%Y-%m-%d')} 调仓: "
                            f"总持仓={len(current_positions)}, "
                            f"平仓={len(to_close)}, 开仓={len(to_open)}, 保持={len(to_keep)}, "
                            f"交易成本={txn_cost:.4%}"
                        )

            # 如果没有持仓，跳过（第一个月会出现这种情况）
            if not current_positions:
                daily_returns.append(0)
                daily_returns_short.append(0)
                daily_returns_hedge.append(0)
                continue

            # 计算当日做空部分的收益（等权）
            short_return = 0
            valid_count = 0

            for symbol in current_positions:
                if symbol in symbol_data:
                    df_symbol = symbol_data[symbol]
                    if date in df_symbol.index:
                        ret = df_symbol.loc[date, "return"]
                        if not np.isnan(ret):
                            short_return += -ret  # 做空，收益取反
                            valid_count += 1

            if valid_count > 0:
                short_return /= valid_count
            else:
                short_return = 0

            # 计算当日BTC对冲部分的收益
            hedge_return = 0
            if date in df_btc.index:
                btc_ret = df_btc.loc[date, "return"]
                if not np.isnan(btc_ret):
                    hedge_return = btc_ret

            # 总收益 = 做空部分 + 对冲部分
            total_return = (
                short_return * (1 - self.hedge_ratio) + hedge_return * self.hedge_ratio
            )

            # 应用杠杆率（仅对组合策略应用）
            # 注意：纯做空和BTC对照保持原始收益，便于对比杠杆效果
            total_return_with_leverage = total_return * self.leverage

            # 减去交易成本（如果是调仓日）
            # 注意：交易成本已在calculate_transaction_cost中考虑了杠杆率
            if rebalanced and transaction_costs:
                total_return_with_leverage -= transaction_costs[-1]

            # 保存收益率
            # total_return - 应用杠杆的组合策略收益
            # short_return - 纯做空收益（不带杠杆，作为对照）
            # hedge_return - BTC对冲收益（不带杠杆，作为对照）
            daily_returns.append(total_return_with_leverage)
            daily_returns_short.append(short_return)
            daily_returns_hedge.append(hedge_return)

        # 创建结果DataFrame
        df_returns = pd.DataFrame(
            {
                "date": all_dates,
                "return": daily_returns,
                "short_return": daily_returns_short,
                "hedge_return": daily_returns_hedge,
            }
        )
        df_returns.set_index("date", inplace=True)

        self.daily_returns = daily_returns
        self.daily_returns_short = daily_returns_short
        self.daily_returns_hedge = daily_returns_hedge
        self.rebalance_dates = rebalance_dates
        self.transaction_costs = transaction_costs

        logger.info(f"收益计算完成，共 {len(daily_returns)} 个交易日")
        logger.info(f"调仓次数: {len(rebalance_dates)}")
        logger.info(f"总交易成本: {sum(transaction_costs):.4%}")

        # 统计实际有持仓的天数
        non_zero_days = sum(
            1 for ret in daily_returns if ret != 0 or len(current_positions) > 0
        )
        logger.info(f"实际交易天数: {non_zero_days} (第一个月无持仓)")

        if rebalance_dates:
            logger.info(f"首次调仓日期: {rebalance_dates[0].strftime('%Y-%m-%d')}")
            logger.info(f"最后调仓日期: {rebalance_dates[-1].strftime('%Y-%m-%d')}")

        return df_returns

    def run_backtest(self) -> dict:
        """
        运行回测

        注意：由于使用M月排名在M+1月交易，实际收益从第二个月开始计算

        Returns:
            dict: 回测结果
        """
        logger.info("=" * 80)
        logger.info("开始运行小成交额做空策略回测")
        logger.info(f"回测期间: {self.start_month} - {self.end_month}")
        logger.info(f"做空策略: {self.short_strategy}")
        logger.info(f"做空数量: {self.n_short}")
        logger.info(f"对冲比例: {self.hedge_ratio:.2%}")
        logger.info(f"杠杆率: {self.leverage:.1f}x")
        logger.info(f"手续费率: {self.fee_rate:.4%}")
        logger.info(f"上市延迟: {self.delay_month} 个月")
        logger.info(f"标的池模式: {'动态' if self.append_new_symbol else '固定'}")
        logger.info(f"调仓模式: {'定期调仓' if self.rebalance else '买入持有'}")
        logger.info(f"调仓周期: {self.rebalance_days} 天")
        if self.rebalance:
            logger.info(
                f"策略说明: 使用前{self.rebalance_days}天排名，在下个周期开始时调仓并持有"
            )
        else:
            logger.info(f"策略说明: 使用前{self.rebalance_days}天排名，建仓后不再调仓")
        logger.info("=" * 80)

        # 计算每日收益
        df_returns = self.calculate_daily_returns()

        if df_returns.empty:
            logger.error("收益计算失败，回测终止")
            return {}

        # 计算绩效指标
        logger.info("\n计算绩效指标...")

        # 计算总策略的指标
        portfolio_metrics = PortfolioMetrics(
            sig=pd.DataFrame(df_returns["return"]),
            pnl=pd.DataFrame(df_returns["return"]),
        )
        portfolio_metrics.calculate_pnl_metrics()

        # 计算纯做空的指标
        short_metrics = PortfolioMetrics(
            sig=pd.DataFrame(df_returns["short_return"]),
            pnl=pd.DataFrame(df_returns["short_return"]),
        )
        short_metrics.calculate_pnl_metrics()

        # 计算BTC对冲的指标
        btc_metrics = PortfolioMetrics(
            sig=pd.DataFrame(df_returns["hedge_return"]),
            pnl=pd.DataFrame(df_returns["hedge_return"]),
        )
        btc_metrics.calculate_pnl_metrics()

        results = {
            "strategy_params": {
                "start_month": self.start_month,
                "end_month": self.end_month,
                "short_strategy": self.short_strategy,
                "n_short": self.n_short,
                "hedge_ratio": self.hedge_ratio,
                "fee_rate": self.fee_rate,
                "frequency": self.frequency,
                "delay_month": self.delay_month,
                "append_new_symbol": self.append_new_symbol,
                "rebalance": self.rebalance,
                "rebalance_days": self.rebalance_days,
                "leverage": self.leverage,
            },
            "performance_metrics": {
                "annualized_return": portfolio_metrics.metrics["Annualized Return"],
                "sharpe_ratio": portfolio_metrics.metrics["Sharpe Ratio"],
                "sortino_ratio": portfolio_metrics.metrics["Sortino Ratio"],
                "max_drawdown": portfolio_metrics.metrics["Max Drawdown"],
                "max_drawdown_days": portfolio_metrics.metrics["Max Drawdown Days"],
                "calmar_ratio": portfolio_metrics.metrics["Calmar Ratio"],
                "return_std": portfolio_metrics.metrics["Std"],
                "return_skew": portfolio_metrics.metrics["Skew"],
                "return_kurt": portfolio_metrics.metrics["Kurt"],
                "total_return": df_returns["return"].sum(),
                "avg_daily_return": df_returns["return"].mean(),
            },
            "short_metrics": {
                "annualized_return": short_metrics.metrics["Annualized Return"],
                "sharpe_ratio": short_metrics.metrics["Sharpe Ratio"],
                "sortino_ratio": short_metrics.metrics["Sortino Ratio"],
                "max_drawdown": short_metrics.metrics["Max Drawdown"],
                "max_drawdown_days": short_metrics.metrics["Max Drawdown Days"],
                "calmar_ratio": short_metrics.metrics["Calmar Ratio"],
                "return_std": short_metrics.metrics["Std"],
                "return_skew": short_metrics.metrics["Skew"],
                "return_kurt": short_metrics.metrics["Kurt"],
                "total_return": df_returns["short_return"].sum(),
                "avg_daily_return": df_returns["short_return"].mean(),
            },
            "btc_metrics": {
                "annualized_return": btc_metrics.metrics["Annualized Return"],
                "sharpe_ratio": btc_metrics.metrics["Sharpe Ratio"],
                "sortino_ratio": btc_metrics.metrics["Sortino Ratio"],
                "max_drawdown": btc_metrics.metrics["Max Drawdown"],
                "max_drawdown_days": btc_metrics.metrics["Max Drawdown Days"],
                "calmar_ratio": btc_metrics.metrics["Calmar Ratio"],
                "return_std": btc_metrics.metrics["Std"],
                "return_skew": btc_metrics.metrics["Skew"],
                "return_kurt": btc_metrics.metrics["Kurt"],
                "total_return": df_returns["hedge_return"].sum(),
                "avg_daily_return": df_returns["hedge_return"].mean(),
            },
            "trading_stats": {
                "n_rebalances": len(self.rebalance_dates),
                "total_transaction_cost": sum(self.transaction_costs),
                "avg_transaction_cost": (
                    np.mean(self.transaction_costs) if self.transaction_costs else 0
                ),
            },
            "returns": df_returns,
        }

        # 打印结果
        logger.info("\n" + "=" * 80)
        logger.info("策略对比分析")
        logger.info("=" * 80)
        logger.info(f"\n说明：")
        logger.info(f"  - 对冲策略：应用{self.leverage:.1f}x杠杆，包含交易成本")
        logger.info(f"  - 纯做空对照：不带杠杆，用于对比杠杆效果")
        logger.info(f"  - BTC对照：不带杠杆，用于对比杠杆效果")

        # 1. 总策略（对冲后）
        logger.info("\n" + "=" * 60)
        logger.info(f"对冲策略 (Hedged Strategy, {self.leverage:.1f}x杠杆)")
        logger.info("=" * 60)
        logger.info(
            f"年化收益率:        {results['performance_metrics']['annualized_return']:.4%}"
        )
        logger.info(
            f"夏普比率:          {results['performance_metrics']['sharpe_ratio']:.4f}"
        )
        logger.info(
            f"索提诺比率:        {results['performance_metrics']['sortino_ratio']:.4f}"
        )
        logger.info(
            f"最大回撤:          {results['performance_metrics']['max_drawdown']:.4%}"
        )
        logger.info(
            f"最大回撤天数:      {results['performance_metrics']['max_drawdown_days']:.0f}"
        )
        logger.info(
            f"卡玛比率:          {results['performance_metrics']['calmar_ratio']:.4f}"
        )
        logger.info(
            f"收益标准差:        {results['performance_metrics']['return_std']:.4%}"
        )
        logger.info(
            f"收益偏度:          {results['performance_metrics']['return_skew']:.4f}"
        )
        logger.info(
            f"收益峰度:          {results['performance_metrics']['return_kurt']:.4f}"
        )
        logger.info(
            f"总收益:            {results['performance_metrics']['total_return']:.4%}"
        )
        logger.info(
            f"平均日收益:        {results['performance_metrics']['avg_daily_return']:.6%}"
        )

        # 2. 纯做空策略
        logger.info("\n" + "=" * 60)
        logger.info("纯做空策略 (Short Only Strategy, 不含杠杆对照)")
        logger.info("=" * 60)
        logger.info(
            f"年化收益率:        {results['short_metrics']['annualized_return']:.4%}"
        )
        logger.info(
            f"夏普比率:          {results['short_metrics']['sharpe_ratio']:.4f}"
        )
        logger.info(
            f"索提诺比率:        {results['short_metrics']['sortino_ratio']:.4f}"
        )
        logger.info(
            f"最大回撤:          {results['short_metrics']['max_drawdown']:.4%}"
        )
        logger.info(
            f"最大回撤天数:      {results['short_metrics']['max_drawdown_days']:.0f}"
        )
        logger.info(
            f"卡玛比率:          {results['short_metrics']['calmar_ratio']:.4f}"
        )
        logger.info(f"收益标准差:        {results['short_metrics']['return_std']:.4%}")
        logger.info(f"收益偏度:          {results['short_metrics']['return_skew']:.4f}")
        logger.info(f"收益峰度:          {results['short_metrics']['return_kurt']:.4f}")
        logger.info(
            f"总收益:            {results['short_metrics']['total_return']:.4%}"
        )
        logger.info(
            f"平均日收益:        {results['short_metrics']['avg_daily_return']:.6%}"
        )

        # 3. BTC对冲部分
        logger.info("\n" + "=" * 60)
        logger.info("BTC做多策略 (BTC Long Strategy, 不含杠杆对照)")
        logger.info("=" * 60)
        logger.info(
            f"年化收益率:        {results['btc_metrics']['annualized_return']:.4%}"
        )
        logger.info(f"夏普比率:          {results['btc_metrics']['sharpe_ratio']:.4f}")
        logger.info(f"索提诺比率:        {results['btc_metrics']['sortino_ratio']:.4f}")
        logger.info(f"最大回撤:          {results['btc_metrics']['max_drawdown']:.4%}")
        logger.info(
            f"最大回撤天数:      {results['btc_metrics']['max_drawdown_days']:.0f}"
        )
        logger.info(f"卡玛比率:          {results['btc_metrics']['calmar_ratio']:.4f}")
        logger.info(f"收益标准差:        {results['btc_metrics']['return_std']:.4%}")
        logger.info(f"收益偏度:          {results['btc_metrics']['return_skew']:.4f}")
        logger.info(f"收益峰度:          {results['btc_metrics']['return_kurt']:.4f}")
        logger.info(f"总收益:            {results['btc_metrics']['total_return']:.4%}")
        logger.info(
            f"平均日收益:        {results['btc_metrics']['avg_daily_return']:.6%}"
        )

        # 4. 交易统计
        logger.info("\n" + "=" * 60)
        logger.info("交易统计")
        logger.info("=" * 60)
        logger.info(f"调仓次数:          {results['trading_stats']['n_rebalances']}")
        logger.info(
            f"总交易成本:        {results['trading_stats']['total_transaction_cost']:.4%}"
        )
        logger.info(
            f"平均交易成本:      {results['trading_stats']['avg_transaction_cost']:.4%}"
        )
        logger.info("=" * 80)

        return results

    def plot_results(self, results: dict, output_dir: str = None):
        """
        绘制回测结果图表

        Args:
            results: 回测结果字典
            output_dir: 输出目录
        """
        if not results or "returns" not in results:
            logger.error("没有可绘制的结果")
            return

        df_returns = results["returns"]

        # 创建图表
        fig, axes = plt.subplots(3, 1, figsize=(16, 12))

        # 1. 累计收益曲线
        ax1 = axes[0]
        cumulative_return = df_returns["return"].cumsum()
        cumulative_short = df_returns["short_return"].cumsum()
        cumulative_hedge = df_returns["hedge_return"].cumsum()

        ax1.plot(df_returns.index, cumulative_return, label="Total", linewidth=2)
        ax1.plot(
            df_returns.index,
            cumulative_short,
            label="Short Only",
            linewidth=1.5,
            alpha=0.7,
        )
        ax1.plot(
            df_returns.index,
            cumulative_hedge,
            label="Hedge (BTC)",
            linewidth=1.5,
            alpha=0.7,
        )

        # 标注调仓日期
        for rebalance_date in self.rebalance_dates:
            ax1.axvline(
                x=rebalance_date, color="red", linestyle="--", alpha=0.3, linewidth=0.5
            )

        ax1.set_title(
            f"Cumulative Returns (Short Top {self.n_short} by Amount, Hedge Ratio: {self.hedge_ratio:.0%})",
            fontsize=12,
            fontweight="bold",
        )
        ax1.set_ylabel("Cumulative Return")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)

        # 2. 每日收益率
        ax2 = axes[1]
        ax2.plot(df_returns.index, df_returns["return"], linewidth=0.5, alpha=0.7)
        ax2.axhline(y=0, color="black", linestyle="--", linewidth=0.5)
        ax2.set_title("Daily Returns", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Daily Return")
        ax2.grid(True, alpha=0.3)

        # 3. 回撤曲线
        ax3 = axes[2]
        cumulative = (1 + df_returns["return"]).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max

        ax3.fill_between(df_returns.index, drawdown, 0, alpha=0.3, color="red")
        ax3.plot(df_returns.index, drawdown, color="red", linewidth=1)
        ax3.set_title("Drawdown", fontsize=12, fontweight="bold")
        ax3.set_ylabel("Drawdown")
        ax3.set_xlabel("Date")
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图表
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            plot_path = os.path.join(output_dir, "backtest_results.png")
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存至: {plot_path}")

        plt.close()

    def save_results(self, results: dict, output_dir: str):
        """
        保存回测结果

        Args:
            results: 回测结果字典
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)

        # 保存收益率数据
        if "returns" in results:
            df_returns = results["returns"]
            returns_path = os.path.join(output_dir, "daily_returns.csv")
            df_returns.to_csv(returns_path)
            logger.info(f"收益率数据已保存至: {returns_path}")

        # 保存绩效指标
        metrics = {
            "strategy_params": results.get("strategy_params", {}),
            "performance_metrics": results.get("performance_metrics", {}),
            "trading_stats": results.get("trading_stats", {}),
        }

        # 序列化为JSON
        metrics_serialized = serialize_for_json(metrics, decimals=6)

        metrics_path = os.path.join(output_dir, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_serialized, f, indent=4, ensure_ascii=False)
        logger.info(f"绩效指标已保存至: {metrics_path}")

        # 保存每月排名信息
        rankings_data = []
        for month, df_ranking in self.monthly_rankings.items():
            if not df_ranking.empty:
                df_ranking_copy = df_ranking.copy()
                df_ranking_copy["month"] = month
                rankings_data.append(df_ranking_copy)

        if rankings_data:
            df_all_rankings = pd.concat(rankings_data, ignore_index=True)
            rankings_path = os.path.join(output_dir, "monthly_rankings.csv")
            df_all_rankings.to_csv(rankings_path, index=False)
            logger.info(f"每月排名已保存至: {rankings_path}")


# 调仓日期
# 251103 日级别交易额调仓
def main():
    """
    主函数

    注意：由于使用M月排名在M+1月交易
    如果想从202406开始有持仓，start_month应该设置为202405
    """
    # 设置参数
    start_month = "202405"  # 第一个周期只计算排名，从第二个周期开始交易
    end_month = "202509"
    frequency = "1d"
    short_strategy = "small_amount"  # 做空策略: "small_amount"、"amount_decay"、"amount_decay_accelerate"、"price_decay" 或 "price_decay_accelerate"
    n_short = 100  # 做空数量
    hedge_ratio = 0.65  # BTC对冲比例
    fee_rate = 0.0005  # 手续费率
    delay_month = 3  # 上市延迟月数
    append_new_symbol = True  # 是否添加新上市的币
    rebalance = True  # 是否定期调仓
    rebalance_days = 7  # 调仓周期（天）
    leverage = 2.0  # 杠杆率

    # 7 天sharpe最高2.2，1天sharpe2.1，30天sharpe2.0

    # 读取symbols列表
    symbols_file = config.binance_symbols_file_path
    if not os.path.exists(symbols_file):
        logger.error(f"symbols文件不存在: {symbols_file}")
        return

    # 创建策略实例
    strategy = SmallAmountShortStrategy(
        start_month=start_month,
        end_month=end_month,
        symbols_file_path=symbols_file,
        frequency=frequency,
        n_short=n_short,
        hedge_ratio=hedge_ratio,
        fee_rate=fee_rate,
        delay_month=delay_month,
        append_new_symbol=append_new_symbol,
        rebalance=rebalance,
        rebalance_days=rebalance_days,
        short_strategy=short_strategy,
        leverage=leverage,
    )

    # 运行回测
    results = strategy.run_backtest()

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    append_flag = "dynamic" if append_new_symbol else "fixed"
    rebalance_flag = "rebal" if rebalance else "hold"

    # 根据策略类型设置文件名后缀
    if short_strategy == "small_amount":
        strategy_suffix = "amt"
    elif short_strategy == "amount_decay":
        strategy_suffix = "adecay"
    elif short_strategy == "amount_decay_accelerate":
        strategy_suffix = "adecay_acc"
    elif short_strategy == "price_decay":
        strategy_suffix = "pdecay"
    elif short_strategy == "price_decay_accelerate":
        strategy_suffix = "pdecay_acc"
    else:
        strategy_suffix = "unknown"

    output_dir = os.path.join(
        config.outputdir,
        "small_amount_short",
        f"{start_month}_{end_month}_{strategy_suffix}_n{n_short}_hedge{int(hedge_ratio*100)}_{append_flag}_{rebalance_flag}_d{rebalance_days}_{timestamp}",
    )

    strategy.save_results(results, output_dir)
    strategy.plot_results(results, output_dir)

    logger.info(f"\n回测完成！结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
