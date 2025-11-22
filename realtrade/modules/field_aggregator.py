"""字段聚合器"""

import logging
from datetime import datetime
from typing import List, Tuple
import polars as pl
import pandas as pd
import numpy as np

from ..core.bucket_threshold import BucketThresholdLoader
from ..core.data_types import Trade

logger = logging.getLogger(__name__)

# 全局忽略 divide / invalid 的 RuntimeWarning
np.seterr(divide="ignore", invalid="ignore")

# 分桶配置（与回测保持一致）
SIZE_BUCKET_LABELS = ["small", "mid", "large", "big", "huge"]


class FieldAggregator:
    """
    字段聚合器

    从trades数据聚合计算字段，用于后续的因子计算。
    计算逻辑与回测时完全一致。
    """

    def __init__(self, threshold_loader: BucketThresholdLoader, frequency: str = "30m"):
        """
        初始化

        Args:
            threshold_loader: 分桶阈值加载器
            frequency: 数据频率
        """
        self.threshold_loader = threshold_loader
        self.frequency = frequency

    def aggregate_period(
        self, symbol: str, trades: List[Trade], period_start: datetime
    ) -> pl.DataFrame:
        """
        聚合单个周期的字段数据

        Args:
            symbol: 交易对
            trades: Trade对象列表
            period_start: 周期开始时间

        Returns:
            字段DataFrame（只包含一行）
        """
        if len(trades) == 0:
            logger.warning(f"{symbol} 该周期没有trades数据")
            return None

        # 转换为Polars DataFrame
        df = pl.DataFrame(
            [
                {
                    "timestamp": t.timestamp,
                    "price": t.price,
                    "qty": t.qty,
                    "amount": t.amount,
                    "is_buyer_maker": t.is_buyer_maker,
                }
                for t in trades
            ]
        )

        # 添加收益率列（用于相关性和波动率计算）
        df = df.with_columns(
            [(pl.col("price") / pl.col("price").shift(1) - 1).alias("ret")]
        )

        # 获取分桶阈值
        thresholds = self.threshold_loader.get_thresholds(symbol)

        # 添加分桶标签
        df = self._add_bucket_labels(df, thresholds)

        # 聚合字段
        field_df = self._aggregate_fields(df, period_start)

        return field_df

    def _add_bucket_labels(
        self, df: pl.DataFrame, thresholds: Tuple[float, ...]
    ) -> pl.DataFrame:
        """
        添加分桶标签

        注意：阈值应该是4个值，对应分位数 [0.20, 0.95, 0.99, 0.999]
        """
        if len(thresholds) != 4:
            logger.warning(
                f"阈值数量不正确：期望4个，实际{len(thresholds)}，使用默认值"
            )
            thresholds = (100.0, 5000.0, 50000.0, 500000.0)

        q20, q95, q99, q999 = thresholds

        df = df.with_columns(
            [
                pl.when(pl.col("amount") <= q20)
                .then(pl.lit("small"))
                .when(pl.col("amount") <= q95)
                .then(pl.lit("mid"))
                .when(pl.col("amount") <= q99)
                .then(pl.lit("large"))
                .when(pl.col("amount") <= q999)
                .then(pl.lit("big"))
                .otherwise(pl.lit("huge"))
                .alias("size_bucket")
            ]
        )

        return df

    def _aggregate_fields(
        self, df: pl.DataFrame, period_start: datetime
    ) -> pl.DataFrame:
        """
        聚合字段（与回测逻辑完全一致）

        包括：
        - 基础价量数据（open, high, low, close, volume, amount, count）
        - 买卖分解指标（buy_cnt, sell_cnt, buy_vol, sell_vol, buy_amt, sell_amt）
        - 统计指标（vwap, pv_corr, p_acorr, ret_acorr）
        - 订单流指标（amt_imb, cnt_imb, ret_oc, ret_rv）
        - 分桶指标（small_*, mid_*, large_*, big_*, huge_*）

        Args:
            df: 包含trades数据和分桶标签的DataFrame
            period_start: 周期开始时间

        Returns:
            包含所有字段的单行DataFrame
        """
        # 基础统计
        basic_stats = {
            "timestamp": period_start,
            "open": df["price"][0] if len(df) > 0 else None,
            "high": df["price"].max(),
            "low": df["price"].min(),
            "close": df["price"][-1] if len(df) > 0 else None,
            "volume": df["qty"].sum(),
            "amount": df["amount"].sum(),
            "count": len(df),
        }

        # 买卖分解
        buy_mask = ~df["is_buyer_maker"]
        sell_mask = df["is_buyer_maker"]

        buy_sell_stats = {
            "buy_cnt": buy_mask.sum(),
            "sell_cnt": sell_mask.sum(),
            "buy_vol": df.filter(buy_mask)["qty"].sum() if buy_mask.any() else 0,
            "sell_vol": df.filter(sell_mask)["qty"].sum() if sell_mask.any() else 0,
            "buy_amt": df.filter(buy_mask)["amount"].sum() if buy_mask.any() else 0,
            "sell_amt": df.filter(sell_mask)["amount"].sum() if sell_mask.any() else 0,
        }

        # VWAP
        vwap = (
            basic_stats["amount"] / basic_stats["volume"]
            if basic_stats["volume"] > 0
            else 0
        )

        # 不平衡度
        def calc_imbalance(buy, sell):
            total = buy + sell
            if total == 0:
                return 0
            return (buy - sell) / total

        imbalance_stats = {
            "amt_imb": calc_imbalance(
                buy_sell_stats["buy_amt"], buy_sell_stats["sell_amt"]
            ),
            "cnt_imb": calc_imbalance(
                buy_sell_stats["buy_cnt"], buy_sell_stats["sell_cnt"]
            ),
        }

        # 收益率相关
        ret_oc = (
            (basic_stats["close"] / basic_stats["open"] - 1)
            if basic_stats["open"] and basic_stats["open"] > 0
            else 0
        )

        # 计算相关性和波动率（使用Pandas以保持与回测一致）
        corr_vola_stats = self._compute_correlation_and_volatility(df)

        return_stats = {
            "vwap": vwap,
            "ret_oc": ret_oc,
            **corr_vola_stats,
        }

        # 分桶统计
        bucket_stats = {}
        for bucket_name in SIZE_BUCKET_LABELS:
            bucket_df = df.filter(pl.col("size_bucket") == bucket_name)
            if len(bucket_df) > 0:
                buy_bucket = bucket_df.filter(~bucket_df["is_buyer_maker"])
                sell_bucket = bucket_df.filter(bucket_df["is_buyer_maker"])

                bucket_stats[f"{bucket_name}_cnt"] = len(bucket_df)
                bucket_stats[f"{bucket_name}_vol"] = bucket_df["qty"].sum()
                bucket_stats[f"{bucket_name}_amt"] = bucket_df["amount"].sum()
                bucket_stats[f"{bucket_name}_buy_cnt"] = len(buy_bucket)
                bucket_stats[f"{bucket_name}_sell_cnt"] = len(sell_bucket)
                bucket_stats[f"{bucket_name}_buy_vol"] = (
                    buy_bucket["qty"].sum() if len(buy_bucket) > 0 else 0
                )
                bucket_stats[f"{bucket_name}_sell_vol"] = (
                    sell_bucket["qty"].sum() if len(sell_bucket) > 0 else 0
                )
                bucket_stats[f"{bucket_name}_buy_amt"] = (
                    buy_bucket["amount"].sum() if len(buy_bucket) > 0 else 0
                )
                bucket_stats[f"{bucket_name}_sell_amt"] = (
                    sell_bucket["amount"].sum() if len(sell_bucket) > 0 else 0
                )
            else:
                # 如果该桶没有数据，填充0
                bucket_stats[f"{bucket_name}_cnt"] = 0
                bucket_stats[f"{bucket_name}_vol"] = 0
                bucket_stats[f"{bucket_name}_amt"] = 0
                bucket_stats[f"{bucket_name}_buy_cnt"] = 0
                bucket_stats[f"{bucket_name}_sell_cnt"] = 0
                bucket_stats[f"{bucket_name}_buy_vol"] = 0
                bucket_stats[f"{bucket_name}_sell_vol"] = 0
                bucket_stats[f"{bucket_name}_buy_amt"] = 0
                bucket_stats[f"{bucket_name}_sell_amt"] = 0

        # 合并所有统计
        all_stats = {
            **basic_stats,
            **buy_sell_stats,
            **return_stats,
            **imbalance_stats,
            **bucket_stats,
        }

        # 转换为DataFrame
        result_df = pl.DataFrame([all_stats])

        return result_df

    def _compute_correlation_and_volatility(self, df: pl.DataFrame) -> dict:
        """
        计算相关性和波动率指标（与回测逻辑完全一致）

        Args:
            df: 包含price, qty, ret列的DataFrame

        Returns:
            包含pv_corr, p_acorr, ret_acorr, ret_rv的字典
        """
        n = len(df)
        result = {}

        # 转换为Pandas进行计算（与回测保持一致）
        prices = df["price"].to_numpy()
        volumes = df["qty"].to_numpy()
        rets = df["ret"].to_numpy()

        # 价格-成交量相关
        if n > 2:
            try:
                prices_series = pd.Series(prices)
                volumes_series = pd.Series(volumes)
                result["pv_corr"] = prices_series.corr(volumes_series)
            except:
                result["pv_corr"] = np.nan
        else:
            result["pv_corr"] = np.nan

        # 价格与时间序列相关
        if n > 2:
            try:
                prices_series = pd.Series(prices)
                time_series = pd.Series(np.arange(1, n + 1))
                result["p_acorr"] = prices_series.corr(time_series)
            except:
                result["p_acorr"] = np.nan
        else:
            result["p_acorr"] = np.nan

        # 收益率自相关
        if n > 2:
            try:
                rets_series = pd.Series(rets)
                result["ret_acorr"] = rets_series.autocorr()
            except:
                result["ret_acorr"] = np.nan
        else:
            result["ret_acorr"] = np.nan

        # 已实现波动率
        if n > 1:
            try:
                rets_series = pd.Series(rets)
                result["ret_rv"] = np.sqrt((rets_series**2).sum())
            except:
                result["ret_rv"] = np.nan
        else:
            result["ret_rv"] = np.nan

        return result
