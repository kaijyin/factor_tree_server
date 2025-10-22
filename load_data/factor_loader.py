#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
因子数据加载工具
提供加载和处理因子数据的功能
"""

import os
import sys
import pandas as pd
import json
import logging
import time
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

logger = logging.getLogger(__name__)
# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, get_previous_month


def load_factor_mapping(factor_type: str = "cs"):
    """加载因子表达式与ID的映射关系"""
    if factor_type == "cs":
        base_dir = os.path.join(config.datadir, config.market_type, "factors_cs")
    else:
        base_dir = os.path.join(config.datadir, config.market_type, "factors")
    mapping_file = os.path.join(base_dir, "expression_mapping.json")

    if not os.path.exists(mapping_file):
        return {}

    with open(mapping_file, "r", encoding="utf-8") as f:
        expression_mapping = json.load(f)

    return expression_mapping


# 定义加载单个因子数据的函数
def load_factor_data(
    base_dir: str,
    frequency: str,
    symbols: list[str],
    month: str,
    idx: int,
    data_format: str = "parquet",
):
    """加载单个因子数据
    Args:
        base_dir: 因子数据的基础目录
        frequency: 数据频率 (如 "1m")
        symbols: 交易标的列表
        month: 月份 (格式: YYYYMM)
        idx: 因子索引
    Returns:
        包含指定月份和因子索引的因子数据的 Pandas DataFrame
    """
    month_symbols_factors = []
    for symbol in symbols:
        # 构建因子文件路径
        factor_path = os.path.join(
            base_dir,
            frequency,
            month,
            symbol,
            f"factor_{idx}.{data_format}",
        )
        if not os.path.exists(factor_path):
            raise FileNotFoundError(
                f"文件不存在: {factor_path}. 请检查数据是否已下载。"
            )
        # 读取数据
        if data_format == "parquet":
            df = pd.read_parquet(factor_path)
            if df.index.name != "timestamp" and "timestamp" in df.columns:
                df.set_index("timestamp", inplace=True)
        else:
            df = pd.read_csv(
                factor_path,
                index_col="timestamp",
            )
        df.index = pd.to_datetime(df.index, unit="ms")
        # 重命名列，使其包含因子信息
        for col in df.columns:
            df = df.rename(columns={col: f"{idx}_{col}"})
        month_symbols_factors.append(df)
    df = pd.concat(month_symbols_factors, axis=1, join="outer")
    logger.info(f"因子{idx} 加载月份 {month} 的因子数据成功")
    return df


def get_factor_data_by_month(
    factors_to_use: list[str],
    symbols: list[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
) -> pd.DataFrame:
    """
    按月加载指定因子的所有数据，把因子数据按照timestamp为索引合并成一个数据框

    Args:
        factors_to_use: 要加载的因子表达式列表
        symbols: 交易标的列表
        start_month: 开始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        frequency: 数据频率 (如 "1m")
        data_format: 数据格式 ("parquet" 或 "csv")

    Returns:
        合并后的因子数据框
    """
    start_ts = time.perf_counter()
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    expression_mapping = load_factor_mapping()

    # 获取因子索引
    factor_indices = {
        expr: idx for expr, idx in expression_mapping.items() if expr in factors_to_use
    }

    if not factor_indices:
        raise ValueError("没有有效的因子可加载")

    months = get_month_range(start_month, end_month)

    # 并行加载所有月份的数据
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有任务但保存映射关系
        futures_dict = {}
        for month in months:
            for expr, idx in factor_indices.items():
                # 使用表达式作为键，避免重复提交
                if month not in futures_dict:
                    futures_dict[month] = {}
                futures_dict[month][expr] = executor.submit(
                    load_factor_data,
                    base_dir=base_dir,
                    frequency=frequency,
                    symbols=symbols,
                    month=month,
                    idx=idx,
                    data_format=data_format,
                )

        # 按照原始月份顺序获取结果
        all_factor_dfs = []
        for month in tqdm(months, desc="按月份顺序加载因子数据"):
            month_futures = futures_dict.get(month, {})
            month_dfs = []
            for expr, future in month_futures.items():
                try:
                    df = future.result()
                    month_dfs.append(df)
                except Exception as e:
                    logger.error(f"处理月份 {month} 的因子 {expr} 时出错: {e}")

            if month_dfs:
                all_factor_dfs.append(pd.concat(month_dfs, axis=1, join="outer"))

    # 合并所有月份的数据
    if not all_factor_dfs:
        raise ValueError("没有加载到任何因子数据")

    combined_df = pd.concat(all_factor_dfs, axis=0)

    if not combined_df.index.is_monotonic_increasing:
        logger.error("合并后的数据时间戳不是单调递增的，可能存在问题")

    # 获取成功加载的因子列表
    loaded_factors = set()
    for col in combined_df.columns:
        col_idx = col.split("_")[0]
        loaded_factors.add(col_idx)

    elapse = time.perf_counter() - start_ts
    logger.info(
        f"成功加载 {len(factors_to_use)}个表达式，共 {len(loaded_factors)}/{len(factors_to_use)} 个因子, {len(combined_df)} 行数据,耗时{elapse:.2f}秒"
    )
    # 如果表达式个数和因子个数不一致，日志记录哪个因子没有加载成功
    if len(loaded_factors) < len(factors_to_use):
        for expr in factors_to_use:
            idx = expression_mapping.get(expr, None)
            if str(idx) not in loaded_factors:
                logger.warning(f"表达式 {expr} 没有加载成功")

    return combined_df


if __name__ == "__main__":
    # 示例调用
    factors = ["ts_zscore(ts_rsi(@close,14),10000)"]
    symbols = ["BTCUSDT", "ETHUSDT", "DOGEUSDT", "BNBUSDT"]
    start_month = "202201"
    end_month = "202506"
    frequency = "1m"
    data_format = "parquet"

    df = get_factor_data_by_month(
        factors_to_use=factors,
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        data_format=data_format,
    )
    print(df.head())
