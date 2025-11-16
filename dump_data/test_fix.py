#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
小范围测试 fix_all.py 的功能
用一个月的数据进行测试验证
"""

import os
import sys
import logging
import pandas as pd
import pyarrow.parquet as pq

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import load_symbols_with_listing_date, get_symbols_listed_before_month
from load_data.factor_loader import load_factor_mapping
from fix_all import (
    check_and_fix_parquet_file,
    fix_trades_file,
    fix_field_file,
    fix_factor_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def inspect_parquet_file(file_path: str) -> dict:
    """
    检查 parquet 文件的结构

    Returns:
        dict: 文件信息
    """
    if not os.path.exists(file_path):
        return {"exists": False, "error": "文件不存在"}

    try:
        # 读取 schema
        parquet_file = pq.ParquetFile(file_path)
        schema = parquet_file.schema

        # 读取数据
        df = pd.read_parquet(file_path)

        info = {
            "exists": True,
            "file_path": file_path,
            "file_size_mb": os.path.getsize(file_path) / (1024 * 1024),
            "columns": list(schema.names),
            "timestamp_in_columns": "timestamp" in schema.names,
            "index_name": df.index.name,
            "row_count": len(df),
        }

        # 检查 id 列（如果存在）
        if "id" in df.columns:
            info["has_id_column"] = True
            info["id_is_sorted"] = df["id"].is_monotonic_increasing
            info["id_range"] = f"{df['id'].min()} - {df['id'].max()}"
        else:
            info["has_id_column"] = False

        return info

    except Exception as e:
        return {"exists": True, "error": str(e)}


def test_single_trades_file(month: str, symbol: str):
    """测试单个 trades 文件的修复"""
    logger.info(f"\n{'='*80}")
    logger.info(f"测试 TRADES 文件: {symbol} {month}")
    logger.info(f"{'='*80}")

    file_path = os.path.join(
        config.datadir,
        config.market,
        config.market_type,
        "trades",
        "origin",
        month,
        f"{symbol}.parquet",
    )

    # 检查修复前的状态
    logger.info("\n修复前状态:")
    before_info = inspect_parquet_file(file_path)
    if not before_info.get("exists"):
        logger.error(f"文件不存在: {file_path}")
        return

    for key, value in before_info.items():
        logger.info(f"  {key}: {value}")

    # 执行修复
    logger.info("\n执行修复...")
    result = fix_trades_file(month, symbol)
    logger.info(f"  状态: {result['status']}")
    logger.info(f"  消息: {result['message']}")

    # 检查修复后的状态
    logger.info("\n修复后状态:")
    after_info = inspect_parquet_file(file_path)
    for key, value in after_info.items():
        logger.info(f"  {key}: {value}")

    # 对比变化
    logger.info("\n变化对比:")
    if before_info.get("timestamp_in_columns") != after_info.get(
        "timestamp_in_columns"
    ):
        logger.info(
            f"  ✓ timestamp_in_columns: {before_info.get('timestamp_in_columns')} -> {after_info.get('timestamp_in_columns')}"
        )
    if before_info.get("id_is_sorted") != after_info.get("id_is_sorted"):
        logger.info(
            f"  ✓ id_is_sorted: {before_info.get('id_is_sorted')} -> {after_info.get('id_is_sorted')}"
        )
    if before_info.get("index_name") != after_info.get("index_name"):
        logger.info(
            f"  ✓ index_name: {before_info.get('index_name')} -> {after_info.get('index_name')}"
        )


def test_single_field_file(month: str, symbol: str, frequency: str):
    """测试单个 field 文件的修复"""
    logger.info(f"\n{'='*80}")
    logger.info(f"测试 FIELD 文件: {symbol} {month} {frequency}")
    logger.info(f"{'='*80}")

    file_path = os.path.join(
        config.datadir,
        config.market,
        config.market_type,
        "trades",
        "field",
        frequency,
        month,
        f"{symbol}.parquet",
    )

    # 检查修复前的状态
    logger.info("\n修复前状态:")
    before_info = inspect_parquet_file(file_path)
    if not before_info.get("exists"):
        logger.error(f"文件不存在: {file_path}")
        return

    for key, value in before_info.items():
        logger.info(f"  {key}: {value}")

    # 执行修复
    logger.info("\n执行修复...")
    result = fix_field_file(month, symbol, frequency)
    logger.info(f"  状态: {result['status']}")
    logger.info(f"  消息: {result['message']}")

    # 检查修复后的状态
    logger.info("\n修复后状态:")
    after_info = inspect_parquet_file(file_path)
    for key, value in after_info.items():
        logger.info(f"  {key}: {value}")

    # 对比变化
    logger.info("\n变化对比:")
    if before_info.get("timestamp_in_columns") != after_info.get(
        "timestamp_in_columns"
    ):
        logger.info(
            f"  ✓ timestamp_in_columns: {before_info.get('timestamp_in_columns')} -> {after_info.get('timestamp_in_columns')}"
        )
    if before_info.get("index_name") != after_info.get("index_name"):
        logger.info(
            f"  ✓ index_name: {before_info.get('index_name')} -> {after_info.get('index_name')}"
        )


def test_single_factor_file(month: str, symbol: str, factor_idx: int, frequency: str):
    """测试单个 factor 文件的修复"""
    logger.info(f"\n{'='*80}")
    logger.info(f"测试 FACTOR 文件: {symbol} {month} factor_{factor_idx} {frequency}")
    logger.info(f"{'='*80}")

    file_path = os.path.join(
        config.datadir,
        config.market,
        config.market_type,
        "factors",
        frequency,
        month,
        symbol,
        f"factor_{factor_idx}.parquet",
    )

    # 检查修复前的状态
    logger.info("\n修复前状态:")
    before_info = inspect_parquet_file(file_path)
    if not before_info.get("exists"):
        logger.error(f"文件不存在: {file_path}")
        return

    for key, value in before_info.items():
        logger.info(f"  {key}: {value}")

    # 执行修复
    logger.info("\n执行修复...")
    result = fix_factor_file(month, symbol, factor_idx, frequency)
    logger.info(f"  状态: {result['status']}")
    logger.info(f"  消息: {result['message']}")

    # 检查修复后的状态
    logger.info("\n修复后状态:")
    after_info = inspect_parquet_file(file_path)
    for key, value in after_info.items():
        logger.info(f"  {key}: {value}")

    # 对比变化
    logger.info("\n变化对比:")
    if before_info.get("timestamp_in_columns") != after_info.get(
        "timestamp_in_columns"
    ):
        logger.info(
            f"  ✓ timestamp_in_columns: {before_info.get('timestamp_in_columns')} -> {after_info.get('timestamp_in_columns')}"
        )
    if before_info.get("index_name") != after_info.get("index_name"):
        logger.info(
            f"  ✓ index_name: {before_info.get('index_name')} -> {after_info.get('index_name')}"
        )


def main():
    """运行小范围测试"""
    # 测试参数
    test_month = "202401"  # 测试月份
    test_symbol = "AVAXUSDT"  # 测试标的
    test_frequency = "30m"  # 测试频率

    logger.info(f"\n{'#'*80}")
    logger.info(f"# 开始小范围测试")
    logger.info(f"# 测试月份: {test_month}")
    logger.info(f"# 测试标的: {test_symbol}")
    logger.info(f"# 测试频率: {test_frequency}")
    logger.info(f"{'#'*80}\n")

    # 1. 测试 trades 文件
    try:
        test_single_trades_file(test_month, test_symbol)
    except Exception as e:
        logger.error(f"trades 测试失败: {e}", exc_info=True)

    # 2. 测试 field 文件
    try:
        test_single_field_file(test_month, test_symbol, test_frequency)
    except Exception as e:
        logger.error(f"field 测试失败: {e}", exc_info=True)

    # 3. 测试 factor 文件
    try:
        # 获取第一个因子的 idx
        expression_mapping = load_factor_mapping()
        if expression_mapping:
            first_factor_idx = list(expression_mapping.values())[600]
            test_single_factor_file(
                test_month, test_symbol, first_factor_idx, test_frequency
            )
        else:
            logger.warning("未找到因子映射，跳过 factor 测试")
    except Exception as e:
        logger.error(f"factor 测试失败: {e}", exc_info=True)

    logger.info(f"\n{'#'*80}")
    logger.info(f"# 测试完成")
    logger.info(f"{'#'*80}\n")

    logger.info("\n如果测试结果符合预期，可以运行以下命令进行批量修复:")
    logger.info(
        f"python fix_all.py --start_month {test_month} --end_month {test_month}"
    )
    logger.info(f"\n或者修复整个时间范围:")
    logger.info(
        f"python fix_all.py --start_month 202201 --end_month 202412 --max_workers 8"
    )


if __name__ == "__main__":
    main()
