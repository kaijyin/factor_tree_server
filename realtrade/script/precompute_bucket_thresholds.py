"""预计算分桶阈值脚本（Polars版本）"""

import os
import sys
import json
import logging
import argparse
from typing import List, Dict

import polars as pl
import pandas as pd

# 添加项目路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
import config

from util.helper import (
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)

logger = logging.getLogger(__name__)

# 实际使用的分桶分位数（与 simple_trades_field_pl.py 保持一致）
SIZE_BUCKET_QUANTILES = [0.20, 0.95, 0.99, 0.999]
SIZE_BUCKET_LABELS = ["small", "mid", "large", "big", "huge"]


def load_trades_for_symbol(
    symbol: str, month: str, data_dir: str = "data/trades"
) -> pl.DataFrame:
    """
    加载某个symbol某个月的trades数据（Polars版本）

    Args:
        symbol: 交易对
        month: 月份（格式：YYYYMM）
        data_dir: 数据目录

    Returns:
        Polars DataFrame with columns: [timestamp, price, qty, quote_qty, is_buyer_maker]
    """
    # 文件路径格式: data_dir/month/symbol.parquet
    file_path = os.path.join(data_dir, month, f"{symbol}.parquet")

    if not os.path.exists(file_path):
        logger.warning(f"数据文件不存在: {file_path}")
        return pl.DataFrame()

    try:
        df = pl.read_parquet(file_path, columns=["timestamp", "quote_qty"])

        # 确保timestamp列是datetime类型
        if "timestamp" in df.columns:
            df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

        # 确保有amount列（可能叫quote_qty）
        if "quote_qty" in df.columns and "amount" not in df.columns:
            df = df.with_columns(pl.col("quote_qty").alias("amount"))

        return df
    except Exception as e:
        logger.error(f"加载数据失败 {symbol} {month}: {e}")
        return pl.DataFrame()


def calculate_thresholds(
    symbols: List[str], month: str, data_dir: str = "data/trades"
) -> Dict[str, list]:
    """
    计算分桶阈值（Polars版本）

    Args:
        symbols: 交易对列表
        month: 月份
        data_dir: 数据目录

    Returns:
        {symbol: [q20, q95, q99, q999]} 字典
    """
    thresholds = {}

    # 前5天用于计算分位数（与simple_trades_field_pl.py保持一致）
    start_date = pd.to_datetime(month, format="%Y%m")
    end_date = start_date + pd.DateOffset(days=5)

    # 转换为Polars格式
    start_date_pl = pl.lit(start_date).cast(pl.Datetime("ms", "UTC"))
    end_date_pl = pl.lit(end_date).cast(pl.Datetime("ms", "UTC"))

    for symbol in symbols:
        logger.info(f"处理 {symbol}...")

        # 加载数据
        df = load_trades_for_symbol(symbol, month, data_dir)

        if df.is_empty():
            raise ValueError(f"{symbol} 没有数据，使用默认阈值")

        # 计算amount的分位数（使用前5天数据）
        try:
            # 筛选前5天数据
            df_for_quantile = df.filter(
                (pl.col("timestamp") >= start_date_pl)
                & (pl.col("timestamp") <= end_date_pl)
            )

            if len(df_for_quantile) == 0:
                raise ValueError(f"{symbol} 前5天数据为空，使用全月数据计算")
            amount_series = df_for_quantile["amount"]
            logger.info(
                f"{symbol} 使用前5天数据: {len(df_for_quantile)} 条记录 (总数据: {len(df)} 条)"
            )

            # 使用实际的分桶分位数（使用linear插值与Pandas保持一致）
            q20 = float(
                amount_series.quantile(SIZE_BUCKET_QUANTILES[0], interpolation="linear")
            )
            q95 = float(
                amount_series.quantile(SIZE_BUCKET_QUANTILES[1], interpolation="linear")
            )
            q99 = float(
                amount_series.quantile(SIZE_BUCKET_QUANTILES[2], interpolation="linear")
            )
            q999 = float(
                amount_series.quantile(SIZE_BUCKET_QUANTILES[3], interpolation="linear")
            )

            thresholds[symbol] = [q20, q95, q99, q999]

            logger.info(
                f"{symbol} 阈值: "
                f"q20={q20:.2f}, q95={q95:.2f}, q99={q99:.2f}, q999={q999:.2f}"
            )

        except Exception as e:
            raise ValueError(f"计算阈值失败 {symbol}: {e}")

    return thresholds


def main(
    month: str = None,
    symbols_file_path: str = None,
    delay_month: int = 0,
    output: str = None,
    data_dir: str = None,
):
    """
    主函数

    Args:
        month: 要计算阈值的月份（格式：YYYYMM），默认为202401
        symbols_file_path: symbols.csv文件路径，默认使用config.binance_symbols_file_path
        delay_month: 上市延迟月数，默认为0
        output: 输出文件路径，默认为 {config.repositorydir}/config/bucket_thresholds.json
        data_dir: 数据目录，默认使用 {config.datadir}/{config.market}/{config.market_type}/trades/origin
    """
    # 使用默认值
    if month is None:
        month = "202401"
    if symbols_file_path is None:
        symbols_file_path = config.binance_symbols_file_path
    if output is None:
        output = os.path.join(config.repositorydir, "config", "bucket_thresholds.json")
    if data_dir is None:
        data_dir = os.path.join(
            config.datadir, config.market, config.market_type, "trades", "origin"
        )

    logger.info(f"=" * 80)
    logger.info(f"开始计算分桶阈值")
    logger.info(f"月份: {month}")
    logger.info(f"数据目录: {data_dir}")
    logger.info(f"分桶分位数: {SIZE_BUCKET_QUANTILES}")
    logger.info(f"分桶标签: {SIZE_BUCKET_LABELS}")
    logger.info(f"=" * 80)

    # 获取该月份之前上市的所有symbols
    logger.info(f"正在从 {symbols_file_path} 加载symbols及上市日期信息...")
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

    logger.info(f"成功加载 {len(symbols)} 个符合条件的交易对")
    logger.info(f"交易对列表: {symbols[:10]}{'...' if len(symbols) > 10 else ''}")

    # 计算阈值
    thresholds = calculate_thresholds(symbols, month, data_dir)

    # 保存结果
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        json.dump(thresholds, f, indent=2)

    logger.info(f"=" * 80)
    logger.info(f"阈值已保存到: {output}")
    logger.info(f"共计算 {len(thresholds)} 个symbol的阈值")
    logger.info(f"=" * 80)


if __name__ == "__main__":

    month = "202510"
    symbols_file_path = config.binance_symbols_file_path
    delay_month = 0
    output = os.path.join(config.repositorydir, "config", "bucket_thresholds.json")
    data_dir = os.path.join(
        config.datadir, config.market, config.market_type, "trades", "origin"
    )
    # 执行主函数
    main(
        month=month,
        symbols_file_path=symbols_file_path,
        delay_month=delay_month,
        output=output,
        data_dir=data_dir,
    )
