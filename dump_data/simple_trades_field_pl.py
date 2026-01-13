import os
import sys
import logging
import polars as pl
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import gc

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import (
    get_month_range,
    create_complete_time_index,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)

logger = logging.getLogger(__name__)

# 全局忽略 divide / invalid 的 RuntimeWarning
np.seterr(divide="ignore", invalid="ignore")


# 支持的频率映射
FREQUENCY_MAP = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1H",
    "4h": "4H",
    "1d": "1D",
}

# Polars 频率映射
POLARS_FREQUENCY_MAP = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

# 尺寸分桶配置
SIZE_BUCKET_LABELS = ["small", "mid", "big", "large", "huge"]
SIZE_BUCKET_QUANTILES = [0.20, 0.95, 0.99, 0.999]  # 分位阈值


# 字段分组定义
BASE_FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "count",
    "buy_cnt",
    "sell_cnt",
    "buy_vol",
    "sell_vol",
    "buy_amt",
    "sell_amt",
]

CORR_FIELDS = [
    # "pv_corr",  # 价格-成交量相关
    # "p_acorr",  # 价格与时间顺序(1..n)相关,如果相关性强，说明趋势强,相关性弱，说明在震荡
    # "ret_acorr",  # 收益的自相关
]

VOLA_FIELDS = [
    # "ret_rv",  # 已实现波动率
]


def _get_bucket_fields() -> list[str]:
    """获取分桶字段列表"""
    cols: list[str] = []
    for b in SIZE_BUCKET_LABELS:
        cols += [
            f"{b}_cnt",
            f"{b}_vol",
            f"{b}_amt",
            f"{b}_buy_cnt",
            f"{b}_sell_cnt",
            f"{b}_buy_vol",
            f"{b}_sell_vol",
            f"{b}_buy_amt",
            f"{b}_sell_amt",
        ]
    return cols


BUCKET_FIELDS = _get_bucket_fields()

# 最终输出列（顺序即为输出文件列顺序）
OUTPUT_COLUMNS: list[str] = BASE_FIELDS + CORR_FIELDS + VOLA_FIELDS + BUCKET_FIELDS


def _load_trades_df(month: str, symbol: str) -> pl.DataFrame:
    origin_trades_base = os.path.join(
        config.datadir, config.market, config.market_type, "trades", "origin"
    )
    file_path = os.path.join(origin_trades_base, month, f"{symbol}.parquet")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 trades 源文件: {file_path}")

    # polars不包含索引列，但也会自动读取索引列作为普通列
    df = pl.read_parquet(file_path)
    df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    # 只需要确保id列排序
    if "id" in df.columns and not df["id"].is_sorted():
        logger.error(f"{symbol} {month} id 索引不连续，已根据 id 排序")
        df = df.sort("id")

    # 数量
    vol_col = "qty"
    # 金额
    amt_col = "quote_qty"
    # 方向标签（isBuyerMaker: True => 卖方为taker，认为是"主动卖出"；False => 买方为taker，认为是"主动买入"）
    maker_col = "is_buyer_maker"

    df = df.with_columns(
        [
            pl.col(vol_col).cast(pl.Float64).alias("volume"),
            pl.col(amt_col).cast(pl.Float64).alias("amount"),
            pl.col(maker_col).cast(pl.Boolean).alias("is_buyer_maker"),
        ]
    )

    # 衍生列
    df = df.with_columns(
        [
            pl.when(~pl.col("is_buyer_maker")).then(1).otherwise(0).alias("buy_cnt"),
            pl.when(pl.col("is_buyer_maker")).then(1).otherwise(0).alias("sell_cnt"),
            pl.when(~pl.col("is_buyer_maker"))
            .then(pl.col("volume"))
            .otherwise(0.0)
            .alias("buy_vol"),
            pl.when(pl.col("is_buyer_maker"))
            .then(pl.col("volume"))
            .otherwise(0.0)
            .alias("sell_vol"),
            pl.when(~pl.col("is_buyer_maker"))
            .then(pl.col("amount"))
            .otherwise(0.0)
            .alias("buy_amt"),
            pl.when(pl.col("is_buyer_maker"))
            .then(pl.col("amount"))
            .otherwise(0.0)
            .alias("sell_amt"),
        ]
    )
    logger.info(f"加载 trades 数据: {symbol} {month}, 行数: {len(df)}")

    return df


def _prepare_trades_data_for_aggregation(
    month: str, symbol: str, frequency: str, need_bucket: bool = True
) -> tuple[pl.DataFrame, tuple[float, ...] | None]:
    """
    准备trades数据用于聚合，包括分桶阈值计算

    内存优化：
    1. 延迟创建衍生列，只在需要时创建
    2. 使用 Int8 代替 Int32 存储布尔标记
    3. 批量创建列减少中间DataFrame

    Args:
        month: 月份
        symbol: 交易对
        frequency: 频率
        need_bucket: 是否需要分桶字段

    Returns:
        (df, quantiles): 处理后的DataFrame和分位数元组
    """
    df = _load_trades_df(month, symbol)
    polars_freq = POLARS_FREQUENCY_MAP[frequency]

    # 添加辅助列
    df = df.with_columns(
        [
            (pl.col("price") / pl.col("price").shift(1) - 1).alias("ret"),
        ]
    )

    # 对齐到指定频率
    df = df.with_columns([pl.col("timestamp").dt.truncate(polars_freq).alias("period")])

    if not need_bucket:
        return df, None

    # 计算分位数阈值
    start_date = pd.to_datetime(month, format="%Y%m")
    end_date = start_date + pd.DateOffset(days=5)
    start_date_pl = pl.lit(start_date).cast(pl.Datetime("ms", "UTC"))
    end_date_pl = pl.lit(end_date).cast(pl.Datetime("ms", "UTC"))

    # 内存优化：只取 amount 列计算分位数
    amount_for_quantile = df.filter(
        (pl.col("timestamp") >= start_date_pl) & (pl.col("timestamp") <= end_date_pl)
    )["amount"]

    if len(amount_for_quantile) == 0:
        raise ValueError(f"前5天数据为空: {symbol} {month}")
    # 分桶计算只需要0.2s，不需要优化
    # 使用 linear 插值方法与 Pandas 保持一致
    qs = (
        amount_for_quantile.quantile(SIZE_BUCKET_QUANTILES[0], interpolation="linear"),
        amount_for_quantile.quantile(SIZE_BUCKET_QUANTILES[1], interpolation="linear"),
        amount_for_quantile.quantile(SIZE_BUCKET_QUANTILES[2], interpolation="linear"),
        amount_for_quantile.quantile(SIZE_BUCKET_QUANTILES[3], interpolation="linear"),
    )
    del amount_for_quantile  # 释放内存

    logger.info(
        f"总数据量: {len(df)}，使用前5天数据计算 {month} 的分位数进行分桶: {symbol} amt quantiles: {qs} "
    )

    # 内存优化：使用数值型 bucket_idx 代替字符串，并批量创建所有衍生列
    # bucket_idx: 0=small, 1=mid, 2=large, 3=big, 4=huge
    df = df.with_columns(
        [
            pl.when(pl.col("amount") <= qs[0])
            .then(pl.lit(0, dtype=pl.Int8))
            .when(pl.col("amount") <= qs[1])
            .then(pl.lit(1, dtype=pl.Int8))
            .when(pl.col("amount") <= qs[2])
            .then(pl.lit(2, dtype=pl.Int8))
            .when(pl.col("amount") <= qs[3])
            .then(pl.lit(3, dtype=pl.Int8))
            .otherwise(pl.lit(4, dtype=pl.Int8))
            .alias("bucket_idx")
        ]
    )

    # 内存优化：批量创建所有分桶衍生列，避免多次 with_columns 调用
    bucket_columns = []
    for idx, b in enumerate(SIZE_BUCKET_LABELS):
        is_bucket = pl.col("bucket_idx") == idx
        bucket_columns.extend(
            [
                is_bucket.cast(pl.Int8).alias(f"is_{b}"),
                (pl.col("volume") * is_bucket.cast(pl.Float64)).alias(f"vol_{b}"),
                (pl.col("amount") * is_bucket.cast(pl.Float64)).alias(f"amt_{b}"),
                (pl.col("buy_cnt") * is_bucket.cast(pl.Int32)).alias(f"buy_cnt_{b}"),
                (pl.col("sell_cnt") * is_bucket.cast(pl.Int32)).alias(f"sell_cnt_{b}"),
                (pl.col("buy_vol") * is_bucket.cast(pl.Float64)).alias(f"buy_vol_{b}"),
                (pl.col("sell_vol") * is_bucket.cast(pl.Float64)).alias(
                    f"sell_vol_{b}"
                ),
                (pl.col("buy_amt") * is_bucket.cast(pl.Float64)).alias(f"buy_amt_{b}"),
                (pl.col("sell_amt") * is_bucket.cast(pl.Float64)).alias(
                    f"sell_amt_{b}"
                ),
            ]
        )

    df = df.with_columns(bucket_columns)

    # 删除临时的 bucket_idx 列
    df = df.drop("bucket_idx")

    return df, qs


def _aggregate_to_frequency_chunked(
    month: str,
    symbol: str,
    frequency: str,
    fields_to_compute: set[str] | None = None,
    chunk_days: int = 7,
) -> pl.DataFrame:
    """
    分块聚合版本 - 用于超大文件的内存优化处理

    将一个月的数据按天分块处理，大幅减少峰值内存使用。
    适用于单个月份数据量超大的情况。

    Args:
        month: 月份
        symbol: 交易对
        frequency: 频率
        fields_to_compute: 需要计算的字段集合，None表示计算所有字段
        chunk_days: 每块处理的天数，默认7天

    Returns:
        聚合后的DataFrame，包含timestamp列和计算的字段
    """
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    # 如果未指定字段，计算所有字段
    if fields_to_compute is None:
        fields_to_compute = set(OUTPUT_COLUMNS)

    # 确定需要计算的字段组
    need_base = bool(fields_to_compute & set(BASE_FIELDS))
    need_bucket = bool(fields_to_compute & set(BUCKET_FIELDS))
    need_corr_vola = bool(fields_to_compute & (set(CORR_FIELDS) | set(VOLA_FIELDS)))

    # 只加载一次全量数据
    df_full = _load_trades_df(month, symbol)

    # 计算分位数（如果需要分桶）
    qs = None
    if need_bucket:
        start_date = pd.to_datetime(month, format="%Y%m")
        end_date_quantile = start_date + pd.DateOffset(days=5)
        start_date_pl = pl.lit(start_date).cast(pl.Datetime("ms", "UTC"))
        end_date_pl = pl.lit(end_date_quantile).cast(pl.Datetime("ms", "UTC"))

        amount_for_quantile = df_full.filter(
            (pl.col("timestamp") >= start_date_pl)
            & (pl.col("timestamp") <= end_date_pl)
        )["amount"]

        if len(amount_for_quantile) == 0:
            raise ValueError(f"前5天数据为空: {symbol} {month}")

        qs = (
            amount_for_quantile.quantile(
                SIZE_BUCKET_QUANTILES[0], interpolation="linear"
            ),
            amount_for_quantile.quantile(
                SIZE_BUCKET_QUANTILES[1], interpolation="linear"
            ),
            amount_for_quantile.quantile(
                SIZE_BUCKET_QUANTILES[2], interpolation="linear"
            ),
            amount_for_quantile.quantile(
                SIZE_BUCKET_QUANTILES[3], interpolation="linear"
            ),
        )
        del amount_for_quantile
        logger.info(f"分块处理: {symbol} {month} 分位数: {qs}")

    # 生成日期范围
    start_date = pd.to_datetime(month, format="%Y%m")
    # 获取月末
    if start_date.month == 12:
        end_date = pd.Timestamp(
            year=start_date.year + 1, month=1, day=1
        ) - pd.Timedelta(days=1)
    else:
        end_date = pd.Timestamp(
            year=start_date.year, month=start_date.month + 1, day=1
        ) - pd.Timedelta(days=1)

    # 分块处理
    all_results = []
    current_date = start_date

    while current_date <= end_date:
        chunk_end = min(current_date + pd.Timedelta(days=chunk_days - 1), end_date)

        # 过滤这一块的数据
        chunk_start_pl = pl.lit(current_date).cast(pl.Datetime("ms", "UTC"))
        chunk_end_pl = pl.lit(chunk_end + pd.Timedelta(days=1)).cast(
            pl.Datetime("ms", "UTC")
        )

        df_chunk = df_full.filter(
            (pl.col("timestamp") >= chunk_start_pl)
            & (pl.col("timestamp") < chunk_end_pl)
        )

        if len(df_chunk) == 0:
            current_date = chunk_end + pd.Timedelta(days=1)
            continue

        polars_freq = POLARS_FREQUENCY_MAP[frequency]

        # 添加辅助列
        df_chunk = df_chunk.with_columns(
            [
                (pl.col("price") / pl.col("price").shift(1) - 1).alias("ret"),
                pl.col("timestamp").dt.truncate(polars_freq).alias("period"),
            ]
        )

        # 如果需要分桶，添加分桶列
        if need_bucket and qs is not None:
            df_chunk = df_chunk.with_columns(
                [
                    pl.when(pl.col("amount") <= qs[0])
                    .then(pl.lit(0, dtype=pl.Int8))
                    .when(pl.col("amount") <= qs[1])
                    .then(pl.lit(1, dtype=pl.Int8))
                    .when(pl.col("amount") <= qs[2])
                    .then(pl.lit(2, dtype=pl.Int8))
                    .when(pl.col("amount") <= qs[3])
                    .then(pl.lit(3, dtype=pl.Int8))
                    .otherwise(pl.lit(4, dtype=pl.Int8))
                    .alias("bucket_idx")
                ]
            )

            bucket_columns = []
            for idx, b in enumerate(SIZE_BUCKET_LABELS):
                is_bucket = pl.col("bucket_idx") == idx
                bucket_columns.extend(
                    [
                        is_bucket.cast(pl.Int8).alias(f"is_{b}"),
                        (pl.col("volume") * is_bucket.cast(pl.Float64)).alias(
                            f"vol_{b}"
                        ),
                        (pl.col("amount") * is_bucket.cast(pl.Float64)).alias(
                            f"amt_{b}"
                        ),
                        (pl.col("buy_cnt") * is_bucket.cast(pl.Int32)).alias(
                            f"buy_cnt_{b}"
                        ),
                        (pl.col("sell_cnt") * is_bucket.cast(pl.Int32)).alias(
                            f"sell_cnt_{b}"
                        ),
                        (pl.col("buy_vol") * is_bucket.cast(pl.Float64)).alias(
                            f"buy_vol_{b}"
                        ),
                        (pl.col("sell_vol") * is_bucket.cast(pl.Float64)).alias(
                            f"sell_vol_{b}"
                        ),
                        (pl.col("buy_amt") * is_bucket.cast(pl.Float64)).alias(
                            f"buy_amt_{b}"
                        ),
                        (pl.col("sell_amt") * is_bucket.cast(pl.Float64)).alias(
                            f"sell_amt_{b}"
                        ),
                    ]
                )
            df_chunk = df_chunk.with_columns(bucket_columns)
            df_chunk = df_chunk.drop("bucket_idx")

        # 收集这一块的计算结果
        chunk_parts = []

        if need_base:
            base_df = _compute_base_fields(df_chunk)
            base_fields_to_select = ["period"] + [
                f for f in BASE_FIELDS if f in fields_to_compute
            ]
            base_df = base_df.select(base_fields_to_select)
            chunk_parts.append(base_df)

        if need_bucket:
            bucket_df = _compute_bucket_fields(df_chunk)
            bucket_fields_to_select = ["period"] + [
                f for f in BUCKET_FIELDS if f in fields_to_compute
            ]
            bucket_df = bucket_df.select(bucket_fields_to_select)
            chunk_parts.append(bucket_df)

        # if need_corr_vola:
        #     corr_vola_df = _compute_correlation_and_volatility_fields(df_chunk)
        #     corr_vola_fields_to_select = ["period"] + [
        #         f for f in CORR_FIELDS + VOLA_FIELDS if f in fields_to_compute
        #     ]
        #     corr_vola_df = corr_vola_df.select(corr_vola_fields_to_select)
        #     chunk_parts.append(corr_vola_df)

        # 合并这一块的结果
        if len(chunk_parts) > 0:
            if len(chunk_parts) == 1:
                chunk_result = chunk_parts[0]
            else:
                # 所有 chunk_parts 都是对同一份数据按相同 period 聚合的，period 必然一致
                # 验证 period 一致性（防御性检查）
                base_period = chunk_parts[0]["period"]
                for i, part in enumerate(chunk_parts[1:], start=1):
                    if not base_period.equals(part["period"]):
                        raise ValueError(
                            f"分块聚合结果的 period 不一致: part[0] 有 {len(base_period)} 行, "
                            f"part[{i}] 有 {len(part)} 行"
                        )

                # 直接水平拼接，避免 join 的开销
                chunk_result = pl.concat(
                    [chunk_parts[0]]
                    + [part.drop("period") for part in chunk_parts[1:]],
                    how="horizontal",
                )
            all_results.append(chunk_result)

        # 释放内存
        del df_chunk, chunk_parts
        gc.collect()

        current_date = chunk_end + pd.Timedelta(days=1)

    # 合并所有块的结果
    if len(all_results) == 0:
        full_index = create_complete_time_index(
            start_month=month, end_month=month, frequency=frequency
        )
        return pl.DataFrame({"timestamp": full_index})

    agg_result = pl.concat(all_results, how="vertical")
    del all_results
    gc.collect()

    # 重命名period为timestamp
    agg_result = agg_result.rename({"period": "timestamp"})

    # 用完整的时间索引重新对齐
    # 确保时区与聚合结果一致 (UTC, ms精度)
    full_index = create_complete_time_index(
        start_month=month, end_month=month, frequency=frequency
    )
    full_index_df = pl.DataFrame({"timestamp": full_index})

    agg_result = full_index_df.join(agg_result, on="timestamp", how="left")

    return agg_result


def _compute_base_fields(df: pl.DataFrame) -> pl.DataFrame:
    """计算基础字段"""
    agg_exprs = [
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
        pl.col("amount").sum().alias("amount"),
        pl.col("price").count().alias("count"),
        pl.col("buy_cnt").sum().alias("buy_cnt"),
        pl.col("sell_cnt").sum().alias("sell_cnt"),
        pl.col("buy_vol").sum().alias("buy_vol"),
        pl.col("sell_vol").sum().alias("sell_vol"),
        pl.col("buy_amt").sum().alias("buy_amt"),
        pl.col("sell_amt").sum().alias("sell_amt"),
    ]
    return df.group_by("period", maintain_order=True).agg(agg_exprs)


def _compute_bucket_fields(df: pl.DataFrame) -> pl.DataFrame:
    """计算分桶字段"""
    agg_exprs = []
    for b in SIZE_BUCKET_LABELS:
        agg_exprs.extend(
            [
                pl.col(f"is_{b}").sum().alias(f"{b}_cnt"),
                pl.col(f"vol_{b}").sum().alias(f"{b}_vol"),
                pl.col(f"amt_{b}").sum().alias(f"{b}_amt"),
                pl.col(f"buy_vol_{b}").sum().alias(f"{b}_buy_vol"),
                pl.col(f"sell_vol_{b}").sum().alias(f"{b}_sell_vol"),
                pl.col(f"buy_amt_{b}").sum().alias(f"{b}_buy_amt"),
                pl.col(f"sell_amt_{b}").sum().alias(f"{b}_sell_amt"),
                pl.col(f"buy_cnt_{b}").sum().alias(f"{b}_buy_cnt"),
                pl.col(f"sell_cnt_{b}").sum().alias(f"{b}_sell_cnt"),
            ]
        )
    return df.group_by("period", maintain_order=True).agg(agg_exprs)


def _compute_correlation_and_volatility_fields(df: pl.DataFrame) -> pl.DataFrame:
    """计算相关性字段和波动率字段"""
    # 聚合中间数据
    agg_exprs = [
        pl.col("price").alias("_prices"),
        pl.col("volume").alias("_volumes"),
        pl.col("ret").alias("_rets"),
    ]
    agg_base = df.group_by("period", maintain_order=True).agg(agg_exprs)

    # 转换为Pandas计算
    temp_df = agg_base.select(["_prices", "_volumes", "_rets"]).to_pandas()

    def _compute_advanced_metrics_pd(row):
        """计算所有高级指标（Pandas版本）"""
        prices = row["_prices"]
        volumes = row["_volumes"]
        rets = row["_rets"]

        n = len(prices)
        result = {}

        # 价格-成交量相关
        if n > 2:
            prices_series = pd.Series(prices)
            volumes_series = pd.Series(volumes)
            result["pv_corr"] = prices_series.corr(volumes_series)
        else:
            result["pv_corr"] = np.nan

        # 价格与时间序列相关
        if n > 2:
            prices_series = pd.Series(prices)
            time_series = pd.Series(np.arange(1, n + 1))
            result["p_acorr"] = prices_series.corr(time_series)
        else:
            result["p_acorr"] = np.nan

        # 收益率自相关
        if n > 2:
            rets_series = pd.Series(rets)
            result["ret_acorr"] = rets_series.autocorr()
        else:
            result["ret_acorr"] = np.nan

        # 已实现波动率
        if n > 1:
            rets_series = pd.Series(rets)
            result["ret_rv"] = np.sqrt((rets_series**2).sum())
        else:
            result["ret_rv"] = np.nan

        return pd.Series(result)

    metrics_pd = temp_df.apply(_compute_advanced_metrics_pd, axis=1)
    metrics_pl = pl.from_pandas(metrics_pd)

    # 合并到原始聚合结果
    result = pl.concat([agg_base.select(["period"]), metrics_pl], how="horizontal")
    return result


def _aggregate_to_frequency(
    month: str, symbol: str, frequency: str, fields_to_compute: set[str] | None = None
) -> pl.DataFrame:
    """
    按指定频率聚合trades数据，支持增量计算

    Args:
        month: 月份
        symbol: 交易对
        frequency: 频率
        fields_to_compute: 需要计算的字段集合，None表示计算所有字段

    Returns:
        聚合后的DataFrame，包含timestamp列和计算的字段
    """
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    # 如果未指定字段，计算所有字段
    if fields_to_compute is None:
        fields_to_compute = set(OUTPUT_COLUMNS)

    # 确定需要计算的字段组
    need_base = bool(fields_to_compute & set(BASE_FIELDS))
    need_bucket = bool(fields_to_compute & set(BUCKET_FIELDS))
    need_corr_vola = bool(fields_to_compute & (set(CORR_FIELDS) | set(VOLA_FIELDS)))

    # 内存优化：只在需要分桶时才计算分桶数据
    df, _ = _prepare_trades_data_for_aggregation(
        month, symbol, frequency, need_bucket=need_bucket
    )

    # 收集所有计算结果
    result_parts = []

    # 计算基础字段
    if need_base:
        base_df = _compute_base_fields(df)
        # 只选择需要的字段
        base_fields_to_select = ["period"] + [
            f for f in BASE_FIELDS if f in fields_to_compute
        ]
        base_df = base_df.select(base_fields_to_select)
        result_parts.append(base_df)

    # 计算分桶字段
    if need_bucket:
        bucket_df = _compute_bucket_fields(df)
        # 只选择需要的字段
        bucket_fields_to_select = ["period"] + [
            f for f in BUCKET_FIELDS if f in fields_to_compute
        ]
        bucket_df = bucket_df.select(bucket_fields_to_select)
        result_parts.append(bucket_df)

    # 计算相关性和波动率字段
    # if need_corr_vola:
    #     corr_vola_df = _compute_correlation_and_volatility_fields(df)
    #     # 只选择需要的字段
    #     corr_vola_fields_to_select = ["period"] + [
    #         f for f in CORR_FIELDS + VOLA_FIELDS if f in fields_to_compute
    #     ]
    #     corr_vola_df = corr_vola_df.select(corr_vola_fields_to_select)
    #     result_parts.append(corr_vola_df)

    # 内存优化：释放原始数据
    del df
    gc.collect()

    # 合并所有结果
    if len(result_parts) == 0:
        # 如果没有需要计算的字段，返回只有timestamp的DataFrame
        full_index = create_complete_time_index(
            start_month=month,
            end_month=month,
            frequency=frequency,
        )
        return pl.DataFrame({"timestamp": full_index})

    # 合并所有部分
    if len(result_parts) == 1:
        agg_result = result_parts[0]
    else:
        # 所有 result_parts 都是对同一份数据按相同 period 聚合的，period 必然一致
        # 验证 period 一致性（防御性检查）
        base_period = result_parts[0]["period"]
        for i, part in enumerate(result_parts[1:], start=1):
            if not base_period.equals(part["period"]):
                raise ValueError(
                    f"聚合结果的 period 不一致: part[0] 有 {len(base_period)} 行, "
                    f"part[{i}] 有 {len(part)} 行"
                )

        # 直接水平拼接，避免 join 的开销
        # 第一个 part 保留 period 列，后续 part 去掉 period 列
        agg_result = pl.concat(
            [result_parts[0]] + [part.drop("period") for part in result_parts[1:]],
            how="horizontal",
        )

    # 重命名period为timestamp
    agg_result = agg_result.rename({"period": "timestamp"})

    # 用完整的时间索引重新对齐
    full_index = create_complete_time_index(
        start_month=month,
        end_month=month,
        frequency=frequency,
    )

    # 创建完整索引的 DataFrame
    full_index_df = pl.DataFrame({"timestamp": full_index})

    # 左连接以填充缺失的时间点
    agg_result = full_index_df.join(agg_result, on="timestamp", how="left")

    return agg_result


def aggregate_and_save_trades_field_for_month(
    month: str,
    symbol: str,
    frequency: str = "1m",
    force: bool = False,
):
    """
    聚合并保存指定月份、品种、频率的trades字段数据
    支持增量计算：只计算缺失的字段，并与已有文件合并
    """
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    month_dir = os.path.join(
        config.datadir,
        config.market,
        config.market_type,
        "trades",
        "field",
        frequency,
        month,
    )
    os.makedirs(month_dir, exist_ok=True)

    out_path = os.path.join(month_dir, f"{symbol}.parquet")
    not_finish_flag = out_path + ".not_finish"

    # 检查已有文件并确定需要计算的字段
    existing_df = None
    fields_to_compute = None

    if os.path.exists(out_path) and not os.path.exists(not_finish_flag):
        if force:
            logger.info(f"强制重新计算: {out_path}")
            fields_to_compute = set(OUTPUT_COLUMNS)
        else:
            # 读取现有文件检查列
            try:
                import pyarrow.parquet as pq

                parquet_file = pq.ParquetFile(out_path)
                existing_columns = set(parquet_file.schema.names)
                # 检查OUTPUT_COLUMNS是否都在parquet文件中
                required_columns = set(OUTPUT_COLUMNS)
                missing_columns = required_columns - existing_columns

                if not missing_columns:
                    logger.info(f"所有字段已存在，跳过: {out_path}")
                    return
                else:
                    logger.info(
                        f"发现 {len(missing_columns)} 个新字段需要计算: {sorted(missing_columns)}"
                    )
                    # 只计算缺失的字段（排除timestamp，它只是合并键）
                    fields_to_compute = missing_columns - {"timestamp"}
                    if not fields_to_compute:
                        # 理论上不应该到这里，但为了安全
                        logger.info(f"没有需要计算的字段，跳过: {out_path}")
                        return
                    # 读取已有数据用于后续合并
                    existing_df = pl.read_parquet(out_path)
            except Exception as e:
                logger.warning(f"读取现有文件失败，将重新计算: {e}")
                fields_to_compute = set(OUTPUT_COLUMNS)
    else:
        # 文件不存在或正在处理中，计算所有字段
        fields_to_compute = set(OUTPUT_COLUMNS)

    with open(not_finish_flag, "w") as f:
        f.write("aggregating...")

    logger.info(f"开始聚合 {symbol} {month} {frequency} 到 {out_path}")
    if fields_to_compute and len(fields_to_compute) < len(OUTPUT_COLUMNS):
        logger.info(f"增量计算模式: 只计算 {len(fields_to_compute)} 个缺失字段")
    start_ts = time.perf_counter()
    try:
        # 只计算需要的字段
        new_fields_df = _aggregate_to_frequency_chunked(
            month=month,
            symbol=symbol,
            frequency=frequency,
            fields_to_compute=fields_to_compute,
        )

        # 如果已有文件，合并新旧数据
        if existing_df is not None:
            # 确保timestamp列类型一致
            if "timestamp" in existing_df.columns:
                existing_df = existing_df.with_columns(
                    pl.col("timestamp").cast(pl.Datetime("ms", "UTC"))
                )
            if "timestamp" in new_fields_df.columns:
                new_fields_df = new_fields_df.with_columns(
                    pl.col("timestamp").cast(pl.Datetime("ms", "UTC"))
                )

            # 按timestamp合并：保留已有字段，添加新字段
            # 使用coalesce确保新字段覆盖旧字段（如果有冲突）
            merged_df = existing_df.join(
                new_fields_df, on="timestamp", how="full", coalesce=True
            )

            # 确保列顺序：timestamp + OUTPUT_COLUMNS
            columns_to_select = ["timestamp"] + [
                col for col in OUTPUT_COLUMNS if col in merged_df.columns
            ]
            merged_df = merged_df.select(columns_to_select)

            # 按timestamp排序
            timestamp_series = merged_df["timestamp"]
            if not timestamp_series.is_sorted():
                logger.info(
                    f"{symbol} {month} {frequency} timestamp 未排序，已根据 timestamp 排序"
                )
                merged_df = merged_df.sort("timestamp")
        else:
            # 没有已有文件，直接使用新计算的数据
            merged_df = new_fields_df
            # 确保列顺序
            columns_to_select = ["timestamp"] + [
                col for col in OUTPUT_COLUMNS if col in merged_df.columns
            ]
            merged_df = merged_df.select(columns_to_select)

        # 保存结果
        merged_df.write_parquet(out_path, compression="zstd")

        elapse = time.perf_counter() - start_ts
        logger.info(
            f"保存完成: {out_path}, 行数: {len(merged_df)}, 字段数: {len(merged_df.columns)-1}, "
            f"频率: {frequency}, 耗时: {elapse:.2f}秒"
        )

        # 内存优化：释放内存
        del merged_df, new_fields_df
        if existing_df is not None:
            del existing_df
        gc.collect()

    except Exception as e:
        logger.error(f"聚合失败 {symbol} {month} {frequency}: {e}")
        raise

    os.remove(not_finish_flag)


def process_trades_fields_by_month(
    start_month: str,
    end_month: str,
    symbols: list[str],
    frequency: str = "1m",
    force: bool = False,
    thread_num: int = 1,
):
    """批量处理trades字段聚合"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    months = get_month_range(start_month, end_month)
    logger.info(
        f"开始聚合 trades->fields: months={months}, symbols={symbols}, freq={frequency}"
    )

    futures = []
    with ProcessPoolExecutor(max_workers=thread_num) as executor:
        for symbol in symbols:
            for month in months:
                futures.append(
                    executor.submit(
                        aggregate_and_save_trades_field_for_month,
                        month,
                        symbol,
                        frequency,
                        force,
                    )
                )

        completed = 0
        failed = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="聚合进度"):
            try:
                future.result()
                completed += 1
            except Exception as e:
                logger.error(f"任务失败: {e}")
                failed.append(f"{symbol} {month} {frequency} error: {e}")

        logger.info(f"聚合完成: 成功 {completed} 个，失败 {len(failed)} 个")
        logger.info(f"失败列表: {failed}")


def process_trades_fields_by_month_with_listing_filter(
    start_month: str,
    end_month: str,
    symbols_file_path: str,
    frequency: str = "1m",
    force: bool = False,
    delay_month: int = 0,
    thread_num: int = 1,
):
    """
    按月处理trades字段聚合，每个月只处理在该月1号之前上市的币的数据

    Args:
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols_file_path: symbols.csv文件路径
        frequency: 聚合频率
        force: 是否强制重新计算
        delay_month: 上市延迟月数，只聚合上市超过delay_month之后的数据，避免刚上市时的极端情况 (默认: 0)
    """
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    # 加载symbols及其上市日期
    logger.info(f"正在从 {symbols_file_path} 加载symbols及上市日期信息...")
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

    # 生成所有需要处理的月份
    months = get_month_range(start_month, end_month)
    logger.info(f"准备处理 {len(months)} 个月的数据")
    logger.info(f"月份范围: {months}")
    if delay_month > 0:
        logger.info(
            f"上市延迟: {delay_month} 个月 (跳过新上市币种的前 {delay_month} 个月数据)"
        )

    # 对每个月份，获取符合条件的symbols并处理
    for month in months:
        # 获取在该月1号之前上市的symbols (考虑delay_month)
        month_symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

        logger.info(f"\n处理月份 {month}:")
        logger.info(f"  符合条件的交易对数量: {len(month_symbols)}")
        logger.info(f"  交易对列表: {month_symbols}")

        if not month_symbols:
            logger.warning(f"月份 {month} 没有符合条件的交易对，跳过")
            continue

        # 处理该月的所有符合条件的symbols
        with ProcessPoolExecutor(max_workers=thread_num) as executor:
            futures = []
            for symbol in month_symbols:
                futures.append(
                    executor.submit(
                        aggregate_and_save_trades_field_for_month,
                        month,
                        symbol,
                        frequency,
                        force,
                    )
                )

            completed = 0
            failed = 0
            for future in tqdm(
                as_completed(futures), total=len(futures), desc=f"聚合 {month} 进度"
            ):
                try:
                    future.result()
                    completed += 1
                except Exception as e:
                    logger.error(f"任务失败: {e}")
                    failed += 1

            logger.info(f"月份 {month} 聚合完成: 成功 {completed} 个，失败 {failed} 个")

    logger.info(f"\n所有月份聚合完成！")


if __name__ == "__main__":
    # 获取symbols.csv文件路径
    symbols_file_path = config.binance_symbols_file_path
    market = "binance"
    start_month = "202405"
    end_month = "202512"
    frequencies = ["1m"]
    thread_num = 2

    # 方法一：使用新函数，根据上市日期过滤处理（推荐）
    # process_trades_fields_by_month_with_listing_filter(
    #     start_month=start_month,
    #     end_month=end_month,
    #     symbols_file_path=symbols_file_path,
    #     frequency=frequency,
    #     force=False,
    #     delay_month=0,
    #     thread_num=thread_num,
    # )

    symbols = get_symbols_listed_before_month(
        load_symbols_with_listing_date(symbols_file_path), "202405", 0
    )
    for frequency in frequencies:
        # 方法二：传统方式，固定symbols列表处理
        process_trades_fields_by_month(
            start_month=start_month,
            end_month=end_month,
            symbols=symbols,
            frequency=frequency,
            force=False,
            thread_num=thread_num,
        )

        logger.info(
            f"trades字段聚合完成: {start_month} - {end_month}, frequency: {frequency}"
        )
