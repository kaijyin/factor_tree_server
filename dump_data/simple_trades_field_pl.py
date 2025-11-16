import os
import sys
import logging
import polars as pl
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd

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
# SIZE_BUCKET_LABELS = ["small", "mid", "large", "big", "huge"]
# SIZE_BUCKET_QUANTILES = [0.20, 0.95, 0.99, 0.999]  # 分位阈值
SIZE_BUCKET_LABELS = ["small", "mid", "large", "huge"]
SIZE_BUCKET_QUANTILES = [0.20, 0.95, 0.99]  # 分位阈值


def _base_output_columns() -> list[str]:
    base = [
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
    corrs = [
        "pv_corr",  # 价格-成交量相关
        "p_acorr",  # 价格与时间顺序(1..n)相关,如果相关性强，说明趋势强,相关性弱，说明在震荡
        "ret_acorr",  # 收益的自相关
    ]
    vola = [
        "ret_rv",  # 已实现波动率
    ]

    return base + corrs + vola


def _extend_output_columns_for_buckets() -> list[str]:
    cols: list[str] = []
    for b in SIZE_BUCKET_LABELS:
        cols += [
            # 汇总 - 桶名前置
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


# 最终输出列（顺序即为输出文件列顺序）
OUTPUT_COLUMNS: list[str] = (
    _base_output_columns() + _extend_output_columns_for_buckets()
)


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

    return df


def _aggregate_to_frequency(month: str, symbol: str, frequency: str) -> pl.DataFrame:
    """按指定频率聚合trades数据"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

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

    # 计算对数成交额并基于分位数打桶
    # 用前5天数据计算分位数
    start_date = pd.to_datetime(month, format="%Y%m")
    end_date = start_date + pd.DateOffset(days=5)
    start_date_pl = pl.lit(start_date).cast(pl.Datetime("ms", "UTC"))
    end_date_pl = pl.lit(end_date).cast(pl.Datetime("ms", "UTC"))

    df_for_quantile = df.filter(
        (pl.col("timestamp") >= start_date_pl) & (pl.col("timestamp") <= end_date_pl)
    )

    if len(df_for_quantile) == 0:
        raise ValueError(f"前5天数据为空: {symbol} {month}")
    # 分桶计算只需要0.2s，不需要优化
    # 使用 linear 插值方法与 Pandas 保持一致
    qs = (
        df_for_quantile["amount"].quantile(
            SIZE_BUCKET_QUANTILES[0], interpolation="linear"
        ),
        df_for_quantile["amount"].quantile(
            SIZE_BUCKET_QUANTILES[1], interpolation="linear"
        ),
        df_for_quantile["amount"].quantile(
            SIZE_BUCKET_QUANTILES[2], interpolation="linear"
        ),
        # df_for_quantile["amount"].quantile(
        #     SIZE_BUCKET_QUANTILES[3], interpolation="linear"
        # ),
    )
    logger.info(
        f"总数据量: {len(df)}，使用前5天数据计算 {month} 的分位数进行分桶: {symbol} amt quantiles: {qs} "
    )

    # 创建分桶
    df = df.with_columns(
        [
            pl.when(pl.col("amount") <= qs[0])
            .then(pl.lit("small"))
            .when(pl.col("amount") <= qs[1])
            .then(pl.lit("mid"))
            .when(pl.col("amount") <= qs[2])
            .then(pl.lit("large"))
            # .when(pl.col("amount") <= qs[3])
            # .then(pl.lit("big"))
            .otherwise(pl.lit("huge"))
            .alias("size_bucket")
        ]
    )

    # 为聚合准备各桶的衍生列
    for b in SIZE_BUCKET_LABELS:
        df = df.with_columns(
            [
                (pl.col("size_bucket") == b).cast(pl.Int32).alias(f"is_{b}"),
            ]
        )
        df = df.with_columns(
            [
                (pl.col("volume") * pl.col(f"is_{b}")).alias(f"vol_{b}"),
                (pl.col("amount") * pl.col(f"is_{b}")).alias(f"amt_{b}"),
                (pl.col("buy_cnt") * pl.col(f"is_{b}")).alias(f"buy_cnt_{b}"),
                (pl.col("sell_cnt") * pl.col(f"is_{b}")).alias(f"sell_cnt_{b}"),
                (pl.col("buy_vol") * pl.col(f"is_{b}")).alias(f"buy_vol_{b}"),
                (pl.col("sell_vol") * pl.col(f"is_{b}")).alias(f"sell_vol_{b}"),
                (pl.col("buy_amt") * pl.col(f"is_{b}")).alias(f"buy_amt_{b}"),
                (pl.col("sell_amt") * pl.col(f"is_{b}")).alias(f"sell_amt_{b}"),
            ]
        )

    # 基础聚合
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

    # 各桶聚合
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

    # 高级指标聚合 (使用 struct 来存储中间数据供后续计算)
    agg_exprs.extend(
        [
            pl.col("price").alias("_prices"),
            pl.col("volume").alias("_volumes"),
            pl.col("ret").alias("_rets"),
        ]
    )

    agg_base = df.group_by("period", maintain_order=True).agg(agg_exprs)

    # 计算高级指标 - 转换为Pandas使用apply（在这一步Pandas更快）

    # 只提取需要计算的列，转为Pandas
    temp_df = agg_base.select(["_prices", "_volumes", "_rets"]).to_pandas()

    # 使用Pandas的apply一次性计算所有指标（与Pandas版本逻辑一致）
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

    # 使用Pandas的apply计算
    metrics_pd = temp_df.apply(_compute_advanced_metrics_pd, axis=1)

    # 转回Polars并合并
    metrics_pl = pl.from_pandas(metrics_pd)
    agg_base = pl.concat([agg_base, metrics_pl], how="horizontal")

    # 删除中间列
    agg_base = agg_base.drop(["_prices", "_volumes", "_rets"])

    # 选定输出列并排序
    agg_base = agg_base.select(["period"] + OUTPUT_COLUMNS)
    agg_base = agg_base.rename({"period": "timestamp"})

    # 用完整的时间索引重新对齐
    full_index = create_complete_time_index(
        start_month=month,
        end_month=month,
        frequency=frequency,
    )

    # 创建完整索引的 DataFrame
    full_index_df = pl.DataFrame({"timestamp": full_index})

    # 左连接以填充缺失的时间点
    agg_base = full_index_df.join(agg_base, on="timestamp", how="left")

    # timestamp已经是普通列，无需额外处理

    return agg_base


def aggregate_and_save_trades_field_for_month(
    month: str,
    symbol: str,
    frequency: str = "1m",
    force: bool = False,
):
    """聚合并保存指定月份、品种、频率的trades字段数据"""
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

    if os.path.exists(out_path) and not os.path.exists(not_finish_flag):
        if force:
            logger.info(f"强制重新计算: {out_path}")
        else:
            # 读取现有文件检查列
            try:
                import pyarrow.parquet as pq

                parquet_file = pq.ParquetFile(out_path)
                existing_columns = set(parquet_file.schema.names)
                # 检查OUTPUT_COLUMNS和'timestamp'是否都在parquet文件中
                required_columns = set(OUTPUT_COLUMNS) | {"timestamp"}
                missing_columns = required_columns - existing_columns

                if not missing_columns:
                    logger.info(f"所有字段已存在，跳过: {out_path}")
                    return
                else:
                    logger.info(
                        f"发现 {len(missing_columns)} 个新字段需要计算: {sorted(missing_columns)}"
                    )
            except Exception as e:
                logger.warning(f"读取现有文件失败，将重新计算: {e}")
                missing_columns = set(OUTPUT_COLUMNS)

    with open(not_finish_flag, "w") as f:
        f.write("aggregating...")

    logger.info(f"开始聚合 {symbol} {month} {frequency} 到 {out_path}")
    start_ts = time.perf_counter()
    try:
        agg = _aggregate_to_frequency(month=month, symbol=symbol, frequency=frequency)

        # 直接用polars保存，timestamp已经是普通列
        agg.write_parquet(out_path, compression="zstd")

        elapse = time.perf_counter() - start_ts
        logger.info(
            f"保存完成: {out_path}, 行数: {len(agg)}, 频率: {frequency}, 耗时: {elapse:.2f}秒"
        )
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
    start_month = "202401"
    end_month = "202510"
    frequency = "30m"
    thread_num = 1

    # 方法一：使用新函数，根据上市日期过滤处理（推荐）
    process_trades_fields_by_month_with_listing_filter(
        start_month=start_month,
        end_month=end_month,
        symbols_file_path=symbols_file_path,
        frequency=frequency,
        force=False,
        delay_month=0,
        thread_num=thread_num,
    )

    # symbols = get_symbols_listed_before_month(
    #     load_symbols_with_listing_date(symbols_file_path), start_month, 0
    # )
    # 方法二：传统方式，固定symbols列表处理
    # process_trades_fields_by_month(
    #     start_month=start_month,
    #     end_month=end_month,
    #     symbols=symbols,
    #     frequency=frequency,
    #     force=False,
    #     thread_num=thread_num,
    # )

    logger.info(
        f"trades字段聚合完成: {start_month} - {end_month}, frequency: {frequency}"
    )
