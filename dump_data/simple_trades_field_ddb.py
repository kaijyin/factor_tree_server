import os
import sys
import logging
import duckdb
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

# DuckDB 频率映射（秒数）
DUCKDB_FREQUENCY_SECONDS = {
    "1m": 60,
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
    "1d": 24 * 60 * 60,
}

# 尺寸分桶配置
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
        "p_acorr",  # 价格与时间顺序相关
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


# 最终输出列
OUTPUT_COLUMNS: list[str] = (
    _base_output_columns() + _extend_output_columns_for_buckets()
)


def _aggregate_to_frequency(
    month: str, symbol: str, frequency: str, con: duckdb.DuckDBPyConnection
) -> pd.DataFrame:
    """使用 DuckDB 按指定频率聚合trades数据"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    # 构建文件路径
    origin_trades_base = os.path.join(
        config.datadir, config.market, config.market_type, "trades", "origin"
    )
    file_path = os.path.join(origin_trades_base, month, f"{symbol}.parquet")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 trades 源文件: {file_path}")

    freq_seconds = DUCKDB_FREQUENCY_SECONDS[frequency]

    # 1. 计算分位数（使用前5天数据）
    start_date = pd.to_datetime(month, format="%Y%m")
    end_date = start_date + pd.DateOffset(days=5)

    quantile_query = f"""
    WITH quantile_data AS (
        SELECT quote_qty as amount
        FROM read_parquet('{file_path}')
        WHERE timestamp >= TIMESTAMP '{start_date}'
          AND timestamp <= TIMESTAMP '{end_date}'
    )
    SELECT
        PERCENTILE_CONT({SIZE_BUCKET_QUANTILES[0]}) WITHIN GROUP (ORDER BY amount) as q20,
        PERCENTILE_CONT({SIZE_BUCKET_QUANTILES[1]}) WITHIN GROUP (ORDER BY amount) as q95,
        PERCENTILE_CONT({SIZE_BUCKET_QUANTILES[2]}) WITHIN GROUP (ORDER BY amount) as q99
    FROM quantile_data
    """

    quantiles = con.execute(quantile_query).fetchone()
    if quantiles is None or quantiles[0] is None:
        raise ValueError(f"无法计算分位数: {symbol} {month}")

    q20, q95, q99 = quantiles
    logger.info(
        f"使用前5天数据计算 {month} 的分位数进行分桶: {symbol} amt quantiles: ({q20}, {q95}, {q99})"
    )

    # 2. 主聚合查询
    # 构建分桶条件SQL片段
    bucket_case = f"""
        CASE
            WHEN quote_qty <= {q20} THEN 'small'
            WHEN quote_qty <= {q95} THEN 'mid'
            WHEN quote_qty <= {q99} THEN 'large'
            ELSE 'huge'
        END
    """

    # 构建各桶的聚合表达式
    bucket_aggs = []
    for b in SIZE_BUCKET_LABELS:
        bucket_aggs.extend(
            [
                f"SUM(CASE WHEN {bucket_case} = '{b}' THEN 1 ELSE 0 END) as {b}_cnt",
                f"SUM(CASE WHEN {bucket_case} = '{b}' THEN qty ELSE 0 END) as {b}_vol",
                f"SUM(CASE WHEN {bucket_case} = '{b}' THEN quote_qty ELSE 0 END) as {b}_amt",
                f"SUM(CASE WHEN {bucket_case} = '{b}' AND NOT is_buyer_maker THEN qty ELSE 0 END) as {b}_buy_vol",
                f"SUM(CASE WHEN {bucket_case} = '{b}' AND is_buyer_maker THEN qty ELSE 0 END) as {b}_sell_vol",
                f"SUM(CASE WHEN {bucket_case} = '{b}' AND NOT is_buyer_maker THEN quote_qty ELSE 0 END) as {b}_buy_amt",
                f"SUM(CASE WHEN {bucket_case} = '{b}' AND is_buyer_maker THEN quote_qty ELSE 0 END) as {b}_sell_amt",
                f"SUM(CASE WHEN {bucket_case} = '{b}' AND NOT is_buyer_maker THEN 1 ELSE 0 END) as {b}_buy_cnt",
                f"SUM(CASE WHEN {bucket_case} = '{b}' AND is_buyer_maker THEN 1 ELSE 0 END) as {b}_sell_cnt",
            ]
        )

    bucket_aggs_sql = ",\n        ".join(bucket_aggs)

    # 主查询 - 基础聚合
    # 使用时间戳秒数进行分桶（支持任意频率）
    main_query = f"""
    WITH base_data AS (
        SELECT
            timestamp,
            price,
            qty,
            quote_qty,
            is_buyer_maker,
            to_timestamp(floor(epoch(timestamp) / {freq_seconds}) * {freq_seconds}) as period,
            price / LAG(price, 1, price) OVER (ORDER BY timestamp) - 1 as ret,
            ROW_NUMBER() OVER (PARTITION BY to_timestamp(floor(epoch(timestamp) / {freq_seconds}) * {freq_seconds}) ORDER BY timestamp) as row_num
        FROM read_parquet('{file_path}')
        ORDER BY timestamp
    )
    SELECT
        period,
        -- 基础聚合
        FIRST(price) as open,
        MAX(price) as high,
        MIN(price) as low,
        LAST(price) as close,
        SUM(qty) as volume,
        SUM(quote_qty) as amount,
        COUNT(*) as count,
        SUM(CASE WHEN NOT is_buyer_maker THEN 1 ELSE 0 END) as buy_cnt,
        SUM(CASE WHEN is_buyer_maker THEN 1 ELSE 0 END) as sell_cnt,
        SUM(CASE WHEN NOT is_buyer_maker THEN qty ELSE 0 END) as buy_vol,
        SUM(CASE WHEN is_buyer_maker THEN qty ELSE 0 END) as sell_vol,
        SUM(CASE WHEN NOT is_buyer_maker THEN quote_qty ELSE 0 END) as buy_amt,
        SUM(CASE WHEN is_buyer_maker THEN quote_qty ELSE 0 END) as sell_amt,

        -- 分桶聚合
        {bucket_aggs_sql},

        -- 高级指标 - DuckDB 原生支持
        CORR(price, qty) as pv_corr,
        CORR(price, row_num) as p_acorr,

        -- 收集数据用于 Pandas 计算（自相关和波动率）
        LIST(price) as _prices,
        LIST(ret) as _rets

    FROM base_data
    GROUP BY period
    ORDER BY period
    """

    # 执行查询获取基础聚合
    agg_df = con.execute(main_query).df()

    # 使用 Pandas 计算复杂指标（自相关和波动率）
    def _compute_advanced_metrics(row):
        """计算自相关和波动率"""
        rets = row["_rets"]
        n = len(rets) if rets else 0

        result = {}

        # 收益率自相关
        if n > 2:
            rets_series = pd.Series(rets)
            result["ret_acorr"] = rets_series.autocorr()
        else:
            result["ret_acorr"] = None

        # 已实现波动率
        if n > 1:
            rets_series = pd.Series(rets)
            result["ret_rv"] = (rets_series**2).sum() ** 0.5
        else:
            result["ret_rv"] = None

        return pd.Series(result)

    # 应用计算
    advanced_metrics = agg_df[["_rets"]].apply(_compute_advanced_metrics, axis=1)

    # 合并结果
    agg_df["ret_acorr"] = advanced_metrics["ret_acorr"]
    agg_df["ret_rv"] = advanced_metrics["ret_rv"]

    # 删除中间列
    agg_df = agg_df.drop(columns=["_prices", "_rets"])

    # 重命名并选择输出列
    agg_df = agg_df.rename(columns={"period": "timestamp"})

    # 用完整的时间索引重新对齐
    full_index = create_complete_time_index(
        start_month=month,
        end_month=month,
        frequency=frequency,
    )

    # 创建完整索引的 DataFrame
    full_index_df = pd.DataFrame({"timestamp": full_index})

    # 左连接以填充缺失的时间点
    agg_df = full_index_df.merge(agg_df, on="timestamp", how="left")

    return agg_df


def aggregate_and_save_trades_field_for_month(
    month: str,
    symbol: str,
    frequency: str = "1m",
    force: bool = False,
):
    """聚合并保存指定月份、品种、频率的trades字段数据（DuckDB版本）"""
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
                missing_columns = set(OUTPUT_COLUMNS) - existing_columns

                if not missing_columns:
                    logger.info(f"所有字段已存在，跳过: {out_path}")
                    return
                else:
                    logger.info(
                        f"发现 {len(missing_columns)} 个新字段需要计算: {sorted(missing_columns)}"
                    )
            except Exception as e:
                logger.warning(f"读取现有文件失败，将重新计算: {e}")

    with open(not_finish_flag, "w") as f:
        f.write("aggregating...")

    logger.info(f"开始聚合 {symbol} {month} {frequency} 到 {out_path}")
    start_ts = time.perf_counter()

    try:
        # 创建 DuckDB 连接
        con = duckdb.connect(database=":memory:")

        # 执行聚合
        agg_df = _aggregate_to_frequency(
            month=month, symbol=symbol, frequency=frequency, con=con
        )

        # 关闭连接
        con.close()

        # 设置索引并保存（保持与原版本一致）
        agg_df = agg_df.set_index("timestamp")
        agg_df.to_parquet(out_path, compression="zstd", index=True)

        elapse = time.perf_counter() - start_ts
        logger.info(
            f"保存完成: {out_path}, 行数: {len(agg_df)}, 频率: {frequency}, 耗时: {elapse:.2f}秒"
        )
    except Exception as e:
        logger.error(f"聚合失败 {symbol} {month} {frequency}: {e}")
        raise
    finally:
        if os.path.exists(not_finish_flag):
            os.remove(not_finish_flag)


def process_trades_fields_by_month(
    start_month: str,
    end_month: str,
    symbols: list[str],
    frequency: str = "1m",
    force: bool = False,
):
    """批量处理trades字段聚合"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    months = get_month_range(start_month, end_month)
    logger.info(
        f"开始聚合 trades->fields (DuckDB): months={months}, symbols={symbols}, freq={frequency}"
    )

    futures = []
    with ProcessPoolExecutor(max_workers=1) as executor:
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
        failed = 0
        for future in tqdm(as_completed(futures), total=len(futures), desc="聚合进度"):
            try:
                future.result()
                completed += 1
            except Exception as e:
                logger.error(f"任务失败: {e}")
                failed += 1

        logger.info(f"聚合完成: 成功 {completed} 个，失败 {failed} 个")


def process_trades_fields_by_month_with_listing_filter(
    start_month: str,
    end_month: str,
    symbols_file_path: str,
    frequency: str = "1m",
    force: bool = False,
    delay_month: int = 0,
):
    """
    按月处理trades字段聚合，每个月只处理在该月1号之前上市的币的数据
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
    logger.info(f"准备处理 {len(months)} 个月的数据 (DuckDB版本)")
    logger.info(f"月份范围: {months}")
    if delay_month > 0:
        logger.info(
            f"上市延迟: {delay_month} 个月 (跳过新上市币种的前 {delay_month} 个月数据)"
        )

    # 对每个月份，获取符合条件的symbols并处理
    for month in months:
        # 获取在该月1号之前上市的symbols
        month_symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

        logger.info(f"\n处理月份 {month}:")
        logger.info(f"  符合条件的交易对数量: {len(month_symbols)}")
        logger.info(f"  交易对列表: {month_symbols}")

        if not month_symbols:
            logger.warning(f"月份 {month} 没有符合条件的交易对，跳过")
            continue

        # 处理该月的所有符合条件的symbols
        with ProcessPoolExecutor(max_workers=1) as executor:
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
    # 必须依赖于sql，对于复杂的定制化聚合，完全没法做到

    # 使用新函数，根据上市日期过滤处理
    process_trades_fields_by_month_with_listing_filter(
        start_month=config.end_month,
        end_month=config.end_month,
        symbols_file_path=symbols_file_path,
        frequency="30m",
        force=False,
        delay_month=0,
    )

    logger.info(
        f"trades字段聚合完成 (DuckDB): {config.start_month} - {config.end_month}, frequency: {config.field_frequency}"
    )
