from operator import not_
import os
import sys
import logging
import pandas as pd
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from datetime import datetime

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, create_complete_time_index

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
        "p_acorr",  # 价格与时间顺序(1..n)相关,如果相关性强，说明趋势强,相关性弱，说明在震荡
        "ret_acorr",  # 收益的自相关
    ]
    vola = [
        "dir_swt_rt",  # 价格方向切换比例, count of price direction switch / (count-1)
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


def _load_trades_df(month: str, symbol: str) -> pd.DataFrame:
    origin_trades_base = os.path.join(
        config.datadir, config.market_type, "trades", "origin"
    )
    file_path = os.path.join(origin_trades_base, month, f"{symbol}.parquet")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 trades 源文件: {file_path}")
    df = pd.read_parquet(file_path)

    if df.index.name != "timestamp":
        raise ValueError(f"{file_path} 缺少 timestamp 索引或列")

    if not df.index.is_monotonic_increasing:
        logger.error(f"{symbol} {month} 时间索引不连续，已排序")
        df = df.sort_index()

    # 数量
    vol_col = "qty"
    # 金额
    amt_col = "quote_qty"
    # 方向标签（isBuyerMaker: True => 卖方为taker，认为是"主动卖出"；False => 买方为taker，认为是"主动买入"）
    maker_col = "is_buyer_maker"

    df["volume"] = df[vol_col].astype(float)
    df["amount"] = df[amt_col].astype(float)
    df["is_buyer_maker"] = df[maker_col].astype(bool)
    # 衍生列

    df["buy_cnt"] = np.where(df["is_buyer_maker"] == False, 1, 0)
    df["sell_cnt"] = np.where(df["is_buyer_maker"] == True, 1, 0)
    df["buy_vol"] = np.where(df["is_buyer_maker"] == False, df["volume"], 0.0)
    df["sell_vol"] = np.where(df["is_buyer_maker"] == True, df["volume"], 0.0)
    df["buy_amt"] = np.where(df["is_buyer_maker"] == False, df["amount"], 0.0)
    df["sell_amt"] = np.where(df["is_buyer_maker"] == True, df["amount"], 0.0)

    return df


# 如果我不知道这个字段有什么用，就不要加入进去
# 编写的字段不能只在这个k线或者下根有用，是可以求和，求平均,可以被聚合的


def _aggregate_to_frequency(month: str, symbol: str, frequency: str) -> pd.DataFrame:
    """按指定频率聚合trades数据"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    df = _load_trades_df(month, symbol)
    pandas_freq = FREQUENCY_MAP[frequency]

    df["ret"] = df["price"].pct_change()
    df["price_diff_sign"] = np.sign(df["price"].diff())

    # 对齐到指定频率
    period = df.index.floor(pandas_freq)
    df["period"] = period

    # 计算对数成交额并基于分位数打桶
    amt = df["amount"]

    # 用前5天数据计算分位数，但不修改原始df
    start_date = pd.to_datetime(month, format="%Y%m")
    end_date = pd.to_datetime(month, format="%Y%m") + pd.DateOffset(days=5)

    # 确保时区匹配
    if df.index.tz is not None:
        start_date = start_date.tz_localize(df.index.tz)
        end_date = end_date.tz_localize(df.index.tz)

    df_for_quantile = df[(df.index >= start_date) & (df.index <= end_date)]
    if len(df_for_quantile) == 0:
        raise ValueError(f"前5天数据为空: {symbol} {month}")
    qs = df_for_quantile["amount"].quantile(SIZE_BUCKET_QUANTILES).to_numpy()
    edges = np.concatenate(([-np.inf], qs, [np.inf]))
    logger.info(
        f"使用前5天数据计算 {month} 的分位数进行分桶: {symbol} amt quantiles: {qs}"
    )
    df["size_bucket"] = pd.cut(
        amt, bins=edges, labels=SIZE_BUCKET_LABELS, include_lowest=True
    )
    # 为聚合准备各桶的衍生列
    for b in SIZE_BUCKET_LABELS:
        mask = (df["size_bucket"] == b).astype(int)
        df[f"is_{b}"] = mask
        df[f"vol_{b}"] = df["volume"] * mask
        df[f"amt_{b}"] = df["amount"] * mask

        df[f"buy_cnt_{b}"] = df["buy_cnt"] * mask
        df[f"sell_cnt_{b}"] = df["sell_cnt"] * mask
        df[f"buy_vol_{b}"] = df["buy_vol"] * mask
        df[f"sell_vol_{b}"] = df["sell_vol"] * mask
        df[f"buy_amt_{b}"] = df["buy_amt"] * mask
        df[f"sell_amt_{b}"] = df["sell_amt"] * mask

    grp = df.groupby("period", sort=False)
    # 只扫描一遍，计算metadata
    # 基础聚合 + 分布统计
    agg_base = grp.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("volume", "sum"),
        amount=("amount", "sum"),
        count=("price", "size"),
        buy_cnt=("buy_cnt", "sum"),
        sell_cnt=("sell_cnt", "sum"),
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        buy_amt=("buy_amt", "sum"),
        sell_amt=("sell_amt", "sum"),
        # 各桶聚合
        **{f"{b}_cnt": (f"is_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_vol": (f"vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_amt": (f"amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        # 买卖
        **{f"{b}_buy_vol": (f"buy_vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_sell_vol": (f"sell_vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_buy_amt": (f"buy_amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_sell_amt": (f"sell_amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_buy_cnt": (f"buy_cnt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_sell_cnt": (f"sell_cnt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
    )

    # 合并多个grp.apply()操作，提高计算效率
    def _compute_advanced_metrics(g):
        """一次性计算所有需要grp.apply的指标"""
        n = len(g)
        result = {}

        # 价格-成交量相关系数
        if n > 2:
            result["pv_corr"] = g["price"].corr(g["volume"])
        else:
            result["pv_corr"] = np.nan

        # 价格与时间序列相关系数
        if n > 2:
            time_series = pd.Series(np.arange(1, n + 1), index=g.index)
            result["p_acorr"] = g["price"].corr(time_series)
        else:
            result["p_acorr"] = np.nan

        # 收益率自相关
        if n > 2:
            result["ret_acorr"] = g["ret"].autocorr()
        else:
            result["ret_acorr"] = np.nan

        # 价格方向切换比例
        if n > 1:
            direction_changes = (g["price_diff_sign"].diff() != 0).sum()
            result["dir_swt_rt"] = direction_changes / n
        else:
            result["dir_swt_rt"] = np.nan

        # 已实现波动率
        if n > 1:
            result["ret_rv"] = np.sqrt((g["ret"] ** 2).sum())
        else:
            result["ret_rv"] = np.nan

        return pd.Series(result)

    # 一次性计算所有指标
    advanced_metrics = grp.apply(_compute_advanced_metrics, include_groups=False)

    # 将结果添加到agg_base
    for col in ["pv_corr", "p_acorr", "ret_acorr", "dir_swt_rt", "ret_rv"]:
        agg_base[col] = advanced_metrics[col]
    # 选定输出列并排序
    agg_base = agg_base[OUTPUT_COLUMNS]

    agg_base.index.name = "timestamp"
    if not isinstance(agg_base.index, pd.DatetimeIndex):
        agg_base.index = pd.to_datetime(agg_base.index, unit="ms", utc=True)

    # 用完整的时间索引重新对齐
    full_index = create_complete_time_index(
        start_month=month,
        end_month=month,
        frequency=frequency,
    )
    agg_base = agg_base.reindex(full_index)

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
        config.datadir, config.market_type, "trades", "field", frequency, month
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
                missing_columns = set(OUTPUT_COLUMNS)

    with open(not_finish_flag, "w") as f:
        f.write("aggregating...")

    logger.info(f"开始聚合 {symbol} {month} {frequency} 到 {out_path}")
    start_ts = time.perf_counter()
    try:
        agg = _aggregate_to_frequency(month=month, symbol=symbol, frequency=frequency)

        agg.to_parquet(out_path, compression="zstd", index=True)

        elapse = time.perf_counter() - start_ts
        logger.info(
            f"保存完成: {out_path}, 行数: {len(agg)}, 频率: {frequency}, 耗时: {elapse:.2f}秒"
        )
    except Exception as e:
        logger.error(f"聚合失败 {symbol} {month} {frequency}: {e}")
        raise

    os.remove(not_finish_flag)


def load_symbols_with_listing_date(symbols_file_path: str) -> pd.DataFrame:
    """
    从CSV文件加载symbols及其上市日期

    Args:
        symbols_file_path: symbols.csv文件路径

    Returns:
        包含symbol和listing_date列的DataFrame
    """
    df = pd.read_csv(symbols_file_path)

    # 确保必要的列存在
    if "symbol" not in df.columns or "listing_date" not in df.columns:
        raise ValueError("symbols.csv文件必须包含'symbol'和'listing_date'列")

    # 转换listing_date为datetime类型
    df["listing_date"] = pd.to_datetime(df["listing_date"])

    return df[["symbol", "listing_date"]]


def get_symbols_listed_before_month(
    symbols_df: pd.DataFrame, target_month: str
) -> list:
    """
    获取在指定月份1号之前上市的所有symbol

    Args:
        symbols_df: 包含symbol和listing_date的DataFrame
        target_month: 目标月份 (格式: YYYYMM)

    Returns:
        符合条件的symbol列表
    """
    # 解析目标月份，构建该月1号的日期
    year = int(target_month[:4])
    month = int(target_month[4:6])
    month_first_day = datetime(year, month, 1)

    # 过滤出在该月1号之前上市的symbols
    filtered_symbols = symbols_df[symbols_df["listing_date"] < month_first_day][
        "symbol"
    ].tolist()

    return filtered_symbols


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
        f"开始聚合 trades->fields: months={months}, symbols={symbols}, freq={frequency}"
    )

    futures = []
    with ProcessPoolExecutor(max_workers=2) as executor:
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
):
    """
    按月处理trades字段聚合，每个月只处理在该月1号之前上市的币的数据

    Args:
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols_file_path: symbols.csv文件路径
        frequency: 聚合频率
        force: 是否强制重新计算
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

    # 对每个月份，获取符合条件的symbols并处理
    for month in months:
        # 获取在该月1号之前上市的symbols
        month_symbols = get_symbols_listed_before_month(symbols_df, month)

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
    symbols_file_path = os.path.join(config.repositorydir, "symbols.csv")

    # 方法一：使用新函数，根据上市日期过滤处理（推荐）
    process_trades_fields_by_month_with_listing_filter(
        start_month=config.start_month,
        end_month=config.end_month,
        symbols_file_path=symbols_file_path,
        frequency=config.field_frequency,
        force=False,
    )

    # 方法二：传统方式，固定symbols列表处理（已注释）
    # process_trades_fields_by_month(
    #     start_month=config.start_month,
    #     end_month=config.end_month,
    #     symbols=config.cs_symbols_240501_full,
    #     frequency=config.field_frequency,
    #     force=True,
    # )

    logger.info(
        f"trades字段聚合完成: {config.start_month} - {config.end_month}, frequency: {config.field_frequency}"
    )
