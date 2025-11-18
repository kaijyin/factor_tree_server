#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
修复已有数据文件：将 timestamp 索引转换为普通列
处理 trades、field、factors 等所有数据文件
"""

import os
import sys
import json
import logging
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import (
    get_month_range,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)
from load_data.factor_loader import load_factor_mapping

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def check_and_fix_parquet_file(
    file_path: str, file_type: str = "data", check_id_sort: bool = False
) -> dict:
    """
    检查并修复单个 parquet 文件的 timestamp 格式

    Args:
        file_path: parquet 文件路径
        file_type: 文件类型，用于日志 ("trades", "field", "factor")
        check_id_sort: 是否检查并修复 id 排序（仅对 trades 文件有效）

    Returns:
        dict: {"status": "fixed"|"skipped"|"not_found"|"error", "message": str}
    """
    if not os.path.exists(file_path):
        return {"status": "not_found", "message": f"文件不存在: {file_path}"}

    try:
        # 先读取 schema 和 metadata，判断是否需要读取整个文件
        parquet_file = pq.ParquetFile(file_path)
        schema_columns = set(parquet_file.schema.names)

        # 检查 metadata 中的索引信息
        metadata = parquet_file.metadata.metadata
        index_columns = []
        if metadata and b"pandas" in metadata:
            pandas_meta = json.loads(metadata[b"pandas"])
            index_columns = pandas_meta.get("index_columns", [])
            # index_columns 可能是字符串列表或字典列表
            if index_columns and isinstance(index_columns[0], dict):
                index_columns = [idx.get("name", "") for idx in index_columns]

        # 快速检查：如果满足以下条件，可以跳过读取整个文件
        timestamp_in_schema = "timestamp" in schema_columns
        timestamp_is_index = "timestamp" in index_columns
        has_index_level_0 = "__index_level_0__" in schema_columns

        # 如果 timestamp 在 schema 中，且不是索引，且不需要检查 id 排序，且没有 __index_level_0__
        # 则可以快速跳过（但仍需要验证索引不是时间戳类型）
        can_skip_read = (
            timestamp_in_schema
            and not timestamp_is_index
            and not has_index_level_0
            and not check_id_sort  # 如果不需要检查 id 排序，可以跳过
        )

        # 如果可能可以跳过，先读取少量数据验证索引类型
        if can_skip_read:
            # 使用 PyArrow 读取第一个 row group 来检查索引类型
            try:
                # 读取第一个 row group（如果存在）
                if parquet_file.num_row_groups > 0:
                    table = parquet_file.read_row_group(0)
                    df_sample = table.to_pandas()
                else:
                    # 如果没有 row groups，读取整个文件（这种情况很少）
                    df_sample = pd.read_parquet(file_path)

                index_is_datetime = pd.api.types.is_datetime64_any_dtype(
                    df_sample.index
                )

                # 如果索引不是时间戳类型，且 timestamp 在列中，则可以完全跳过
                if not index_is_datetime and "timestamp" in df_sample.columns:
                    return {
                        "status": "skipped",
                        "message": "timestamp 已经是普通列且格式正确",
                    }
            except Exception as e:
                # 如果读取 row group 失败，继续读取整个文件
                logger.debug(f"读取 row group 失败，将读取整个文件: {e}")

        # 需要读取整个文件进行详细检查
        df = pd.read_parquet(file_path)

        needs_fix = False
        fix_messages = []

        # 检查 timestamp 的实际状态（读取后的 DataFrame）
        timestamp_in_columns = "timestamp" in df.columns

        # 检查索引是否是时间戳类型
        index_is_datetime = pd.api.types.is_datetime64_any_dtype(df.index)

        # 情况1: timestamp 已经在列中且不是索引
        if timestamp_in_columns and not index_is_datetime:
            # 已经是正确格式，但可能需要检查 id 排序
            pass

        # 情况2: 索引是时间戳类型（不管名称是什么）
        elif index_is_datetime:
            # 将索引重命名为 timestamp 并转换为普通列
            df.index.name = "timestamp"
            df = df.reset_index()
            needs_fix = True
            fix_messages.append("timestamp 索引转换为普通列")

        # 情况3: 有 __index_level_0__ 等列，可能是之前保存时的索引列
        elif "__index_level_0__" in df.columns:
            # 检查这一列是否是时间戳类型
            if pd.api.types.is_datetime64_any_dtype(df["__index_level_0__"]):
                # 重命名为 timestamp
                df = df.rename(columns={"__index_level_0__": "timestamp"})
                needs_fix = True
                fix_messages.append("__index_level_0__ 列重命名为 timestamp")
            else:
                return {
                    "status": "error",
                    "message": f"存在 __index_level_0__ 列但不是时间戳类型",
                }

        # 情况4: timestamp 不在列中，索引也不是时间戳类型
        elif not timestamp_in_columns:
            return {
                "status": "error",
                "message": f"缺少 timestamp 列或时间戳索引（索引名: {df.index.name}, 索引类型: {df.index.dtype}）",
            }

        # 检查 id 排序（仅对 trades 文件，使用 polars 处理）
        if check_id_sort and "id" in df.columns:
            if not df["id"].is_monotonic_increasing:
                logger.info(f"检测到 id 未排序，使用 polars 排序: {file_path}")
                # 使用 polars 排序 id，然后转回 pandas
                df_pl = pl.from_pandas(df)
                df_pl = df_pl.sort("id")
                df = df_pl.to_pandas()
                needs_fix = True
                fix_messages.append("id 列已排序")

        # 如果需要修复，保存文件
        if needs_fix:
            df.to_parquet(file_path, compression="zstd", index=False)
            message = ", ".join(fix_messages)
            return {"status": "fixed", "message": message}
        else:
            return {"status": "skipped", "message": "timestamp 已经是普通列且格式正确"}

    except Exception as e:
        return {"status": "error", "message": f"处理失败: {str(e)}"}


def fix_trades_file(month: str, symbol: str) -> dict:
    """修复单个 trades 原始文件（包括 timestamp 格式和 id 排序）"""
    file_path = os.path.join(
        config.datadir,
        config.market,
        config.market_type,
        "trades",
        "origin",
        month,
        f"{symbol}.parquet",
    )

    # trades 文件需要检查 id 排序
    result = check_and_fix_parquet_file(file_path, "trades", check_id_sort=True)
    result["file"] = file_path
    result["type"] = "trades"
    result["month"] = month
    result["symbol"] = symbol
    return result


def fix_field_file(month: str, symbol: str, frequency: str) -> dict:
    """修复单个 field 聚合文件"""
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

    result = check_and_fix_parquet_file(file_path, "field")
    result["file"] = file_path
    result["type"] = "field"
    result["month"] = month
    result["symbol"] = symbol
    result["frequency"] = frequency
    return result


def fix_factor_file(month: str, symbol: str, factor_idx: int, frequency: str) -> dict:
    """修复单个 factor 文件"""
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

    result = check_and_fix_parquet_file(file_path, "factor")
    result["file"] = file_path
    result["type"] = "factor"
    result["month"] = month
    result["symbol"] = symbol
    result["factor_idx"] = factor_idx
    result["frequency"] = frequency
    return result


def fix_all_trades(
    start_month: str,
    end_month: str,
    symbols: list[str],
    max_workers: int = 4,
) -> dict:
    """批量修复 trades 原始文件"""
    logger.info(f"开始修复 trades 文件: {start_month} - {end_month}")

    months = get_month_range(start_month, end_month)
    tasks = [(month, symbol) for month in months for symbol in symbols]

    results = {"fixed": 0, "skipped": 0, "not_found": 0, "error": 0, "details": []}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(fix_trades_file, month, symbol) for month, symbol in tasks
        ]

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="修复 trades"
        ):
            result = future.result()
            results[result["status"]] += 1
            if result["status"] in ["fixed", "not_found", "error"]:
                results["details"].append(result)

    logger.info(
        f"trades 修复完成: 修复 {results['fixed']} 个, "
        f"跳过 {results['skipped']} 个, 未找到 {results['not_found']} 个, 错误 {results['error']} 个"
    )
    return results


def fix_all_fields(
    start_month: str,
    end_month: str,
    symbols: list[str],
    frequencies: list[str],
    max_workers: int = 4,
) -> dict:
    """批量修复 field 聚合文件"""
    logger.info(
        f"开始修复 field 文件: {start_month} - {end_month}, 频率: {frequencies}"
    )

    months = get_month_range(start_month, end_month)
    tasks = [
        (month, symbol, freq)
        for month in months
        for symbol in symbols
        for freq in frequencies
    ]

    results = {"fixed": 0, "skipped": 0, "not_found": 0, "error": 0, "details": []}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(fix_field_file, month, symbol, freq)
            for month, symbol, freq in tasks
        ]

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="修复 field"
        ):
            result = future.result()
            results[result["status"]] += 1
            if result["status"] in ["fixed", "not_found", "error"]:
                results["details"].append(result)

    logger.info(
        f"field 修复完成: 修复 {results['fixed']} 个, "
        f"跳过 {results['skipped']} 个, 未找到 {results['not_found']} 个, 错误 {results['error']} 个"
    )
    return results


def fix_all_factors(
    start_month: str,
    end_month: str,
    symbols: list[str],
    factor_indices: list[int],
    frequencies: list[str],
    max_workers: int = 4,
) -> dict:
    """批量修复 factor 文件"""
    logger.info(
        f"开始修复 factor 文件: {start_month} - {end_month}, "
        f"频率: {frequencies}, 因子数: {len(factor_indices)}"
    )

    months = get_month_range(start_month, end_month)
    tasks = [
        (month, symbol, factor_idx, freq)
        for month in months
        for symbol in symbols
        for factor_idx in factor_indices
        for freq in frequencies
    ]

    results = {"fixed": 0, "skipped": 0, "not_found": 0, "error": 0, "details": []}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(fix_factor_file, month, symbol, factor_idx, freq)
            for month, symbol, factor_idx, freq in tasks
        ]

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="修复 factors"
        ):
            result = future.result()
            results[result["status"]] += 1
            if result["status"] in ["fixed", "not_found", "error"]:
                results["details"].append(result)

    logger.info(
        f"factors 修复完成: 修复 {results['fixed']} 个, "
        f"跳过 {results['skipped']} 个, 未找到 {results['not_found']} 个, 错误 {results['error']} 个"
    )
    return results


def main():
    # ===== 配置参数 =====
    start_month = "202401"
    end_month = "202510"
    symbol_file = config.binance_symbols_file_path  # 默认使用 config 中的路径
    fix_trades = True  # 修复 trades 原始文件
    fix_fields = False  # 修复 field 聚合文件
    fix_factors = False  # 修复 factor 文件
    field_frequencies = ["30m"]  # field 频率列表
    factor_frequencies = ["30m"]  # factor 频率列表
    max_workers = 1  # 最大并行工作数
    delay_month = 0  # 上市延迟月数（只处理上市超过该月数的 symbol）

    # 加载 symbols
    logger.info(f"从 {symbol_file} 加载 symbols...")
    symbols_df = load_symbols_with_listing_date(symbol_file)

    # 获取符合条件的 symbols（基于起始月份和延迟月数）
    symbols = get_symbols_listed_before_month(symbols_df, end_month, delay_month)
    logger.info(f"共 {len(symbols)} 个 symbols 需要处理")
    # symbols = config.symbols

    # 修复 trades
    if fix_trades:
        logger.info("\n" + "=" * 80)
        logger.info("开始修复 TRADES 文件")
        logger.info("=" * 80)
        trades_results = fix_all_trades(
            start_month,
            end_month,
            symbols,
            max_workers,
        )

        # 打印错误详情
        if trades_results["error"] > 0:
            logger.warning(f"\ntrades 错误详情:")
            for detail in trades_results["details"]:
                if detail["status"] == "error":
                    logger.warning(f"  {detail['file']}: {detail['message']}")

    # 修复 fields
    if fix_fields:
        logger.info("\n" + "=" * 80)
        logger.info("开始修复 FIELD 文件")
        logger.info("=" * 80)
        fields_results = fix_all_fields(
            start_month,
            end_month,
            symbols,
            field_frequencies,
            max_workers,
        )

        # 打印错误详情
        if fields_results["error"] > 0:
            logger.warning(f"\nfield 错误详情:")
            for detail in fields_results["details"]:
                if detail["status"] == "error":
                    logger.warning(f"  {detail['file']}: {detail['message']}")

    # 修复 factors
    if fix_factors:
        logger.info("\n" + "=" * 80)
        logger.info("开始修复 FACTOR 文件")
        logger.info("=" * 80)

        # 加载因子映射
        expression_mapping = load_factor_mapping()
        if not expression_mapping:
            logger.warning("未找到因子映射文件，跳过 factor 修复")
        else:
            factor_indices = list(expression_mapping.values())
            logger.info(f"共 {len(factor_indices)} 个因子需要处理")

            factors_results = fix_all_factors(
                start_month,
                end_month,
                symbols,
                factor_indices,
                factor_frequencies,
                max_workers,
            )

            # 打印错误详情
            if factors_results["error"] > 0:
                logger.warning(f"\nfactor 错误详情:")
                for detail in factors_results["details"]:
                    if detail["status"] == "error":
                        logger.warning(f"  {detail['file']}: {detail['message']}")

    logger.info("\n" + "=" * 80)
    logger.info("所有修复任务完成！")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
