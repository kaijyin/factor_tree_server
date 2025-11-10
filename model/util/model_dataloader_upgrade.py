"""
截面深度学习预测的数据加载器

用于加载所有 symbols 的因子数据和收益率数据，返回对齐的截面数据
数据形状：(T, N, F)，其中 T=时间点数，N=symbol数，F=因子数
"""

import os
import sys
import logging
import json
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm

# 将上层目录添加到模块搜索路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
import config

from util.helper import get_month_range
from load_data.factor_loader import (
    load_factor_mapping,
    get_cs_factor_data_by_month,
    get_ts_factor_data_by_month,
)
from load_data.trades_field_loader import get_trade_field_by_month

logger = logging.getLogger(__name__)


def prepare_cs_model_data(
    symbols: List[str],
    factors: List[str],
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    force_recache: bool = False,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict:
    """
    准备截面深度学习模型数据

    参数:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份，例如 "202401"
        end_month: 结束月份，例如 "202412"
        frequency: 数据频率，例如 "30m"
        force_recache: 是否强制重新加载（忽略缓存）
        parallel: 是否使用并行处理加载数据
        max_workers: 最大工作进程数，None表示使用CPU核心数

    返回:
        dict: 包含 factor_data(T,F,N), close_df(T,N), timestamps(T)
    """
    logger.info(f"{'='*80}")
    logger.info(f"开始加载截面模型数据")
    logger.info(f"标的数量: {len(symbols)} 因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} 到 {end_month}")
    logger.info(f"频率: {frequency}")
    logger.info(f"并行加载: {parallel}")
    logger.info(f"{'='*80}")

    # 2. 使用 get_cs_factor_data_by_month 加载因子数据（支持并行和缓存）
    logger.info("加载因子数据...")
    factor_result = get_cs_factor_data_by_month(
        factors=factors,
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        data_format="parquet",
        force_recache=force_recache,
        parallel=parallel,
        max_workers=max_workers,
    )

    # 提取数据
    factor_data = factor_result["factor_data"]  # (T, F, N)
    timestamps = factor_result["timestamps"]

    logger.info(f"因子数据加载完成: shape {factor_data.shape} (时间点, 因子数, 标的数)")

    # 3. 逐月加载收盘价数据
    months = get_month_range(start_month, end_month)
    logger.info(f"开始加载收盘价数据，共 {len(months)} 个月")

    all_close_list = []

    for month in tqdm(months, desc="加载收盘价数据"):
        month_close_list = []
        for symbol in symbols:
            price_data = get_trade_field_by_month(
                symbol=symbol,
                start_month=month,
                end_month=month,
                frequency=frequency,
                columns=["close"],
                print_info=False,
            )
            month_close_list.append(price_data["close"].values)

        # 转换为 numpy 数组 (T, N)
        month_close = np.stack(month_close_list, axis=1)
        all_close_list.append(month_close)

    # 4. 合并收盘价数据
    close_array = np.concatenate(all_close_list, axis=0)  # (T_total, N)
    close_df = pd.DataFrame(close_array, index=timestamps, columns=symbols)

    # 4. 输出数据统计信息
    logger.info(f"\n{'='*80}")
    logger.info(f"数据加载完成!")
    logger.info(f"因子数据 shape: {factor_data.shape} (T, F, N)")
    logger.info(f"收盘价数据 shape: {close_df.shape} (T, N)")
    logger.info(f"时间范围: {timestamps[0]} 到 {timestamps[-1]}")
    logger.info(f"{'='*80}\n")

    return {
        "factor_data": factor_data,  # (T, F, N)
        "close_df": close_df,  # DataFrame (T, N)
        "timestamps": timestamps,
    }


def prepare_ts_model_data(
    symbol: str,
    factors: List[str],
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    force_recache: bool = False,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict:
    """
    准备单标的模型数据

    参数:
        symbol: 标的符号，例如 "BTCUSDT"
        factors: 因子表达式列表
        start_month: 开始月份，例如 "202401"
        end_month: 结束月份，例如 "202412"
        frequency: 数据频率，例如 "30m"
        force_recache: 是否强制重新加载（忽略缓存）
        parallel: 是否使用并行处理加载数据
        max_workers: 最大工作进程数，None表示使用CPU核心数

    返回:
        dict: 包含 factor_data(T,F), close_df(T), timestamps(T)
    """
    logger.info(f"{'='*80}")
    logger.info(f"开始加载单标的模型数据")
    logger.info(f"标的: {symbol}, 因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} 到 {end_month}")
    logger.info(f"频率: {frequency}")
    logger.info(f"并行加载: {parallel}")
    logger.info(f"{'='*80}")

    # 1. 加载因子数据
    logger.info("加载因子数据...")
    factor_result = get_ts_factor_data_by_month(
        factors=factors,
        symbol=symbol,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        data_format="parquet",
        force_recache=force_recache,
        parallel=parallel,
        max_workers=max_workers,
    )

    factor_data = factor_result["factor_data"]  # (T, F)
    timestamps = factor_result["timestamps"]

    logger.info(f"因子数据加载完成: shape {factor_data.shape} (时间点, 因子数)")

    # 2. 加载收盘价数据
    logger.info(f"加载收盘价数据...")
    price_data = get_trade_field_by_month(
        symbol=symbol,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        columns=["close"],
        print_info=False,
    )

    close_df = price_data["close"]  # Series (T,)

    # 3. 验证索引一致性
    if not timestamps.equals(close_df.index):
        logger.warning("因子数据和收盘价数据的时间索引不一致，进行对齐...")
        close_df = close_df.reindex(timestamps)

    # 4. 输出数据统计信息
    logger.info(f"\n{'='*80}")
    logger.info(f"数据加载完成!")
    logger.info(f"因子数据 shape: {factor_data.shape} (T, F)")
    logger.info(f"收盘价数据 shape: {close_df.shape} (T,)")
    logger.info(f"时间范围: {timestamps[0]} 到 {timestamps[-1]}")
    logger.info(f"{'='*80}\n")

    return {
        "factor_data": factor_data,  # (T, F)
        "close_df": close_df,  # Series (T,)
        "timestamps": timestamps,
    }


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试单标的数据加载
    print("\n" + "=" * 80)
    print("测试单标的数据加载 (prepare_model_data)")
    print("=" * 80)

    result = prepare_ts_model_data(
        symbol="BTCUSDT",
        factors=[
            "ts_mean(@close,30)",
            "ts_std(@close,30)",
            "ts_mean(@volume,30)",
        ],
        start_month="202401",
        end_month="202402",
        frequency="30m",
        force_recache=False,
        parallel=True,
    )

    print(f"\n返回结果:")
    print(f"  factor_data shape: {result['factor_data'].shape}")
    print(f"  close_df shape: {result['close_df'].shape}")
    print(f"  timestamps length: {len(result['timestamps'])}")
    print(f"  时间范围: {result['timestamps'][0]} 到 {result['timestamps'][-1]}")
    print(f"\n因子数据前5行:")
    print(result["factor_data"][:5])
    print(f"\n收盘价前5行:")
    print(result["close_df"].head())
