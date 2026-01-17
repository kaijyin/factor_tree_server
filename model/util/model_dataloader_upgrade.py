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
    load_amount: bool = False,
    close_df_frequency: str = None,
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
        load_amount: 是否加载成交额数据（用于流动性约束）
        close_df_frequency: 收盘价数据的频率，默认None表示与frequency一致
            用于场景：因子用30m频率，但收益率计算需要更细粒度（如1m）的close数据

    返回:
        dict: 包含 factor_data(T,F,N), close_df(T,N), timestamps(T), 以及可选的 amount_df(T,N)
    """
    # 如果未指定close_df_frequency，则使用与因子相同的频率
    if close_df_frequency is None:
        close_df_frequency = frequency
    logger.info(f"{'='*80}")
    logger.info(f"开始加载截面模型数据")
    logger.info(f"标的数量: {len(symbols)} 因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} 到 {end_month}")
    logger.info(f"因子频率: {frequency}")
    logger.info(f"收盘价频率: {close_df_frequency}")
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

    # 3. 逐月加载收盘价数据（和可选的成交额数据）
    months = get_month_range(start_month, end_month)
    logger.info(
        f"开始加载收盘价数据，共 {len(months)} 个月，频率: {close_df_frequency}"
    )
    if load_amount:
        logger.info("同时加载成交额数据用于流动性约束")

    all_close_list = []
    all_amount_list = [] if load_amount else None
    all_timestamps_list = []  # 用于存储close_df的时间戳（可能与因子不同）

    columns_to_load = ["close", "amount"] if load_amount else ["close"]

    for month in tqdm(months, desc="加载价格数据"):
        month_close_list = []
        month_amount_list = [] if load_amount else None
        month_timestamps = None
        for symbol in symbols:
            price_data = get_trade_field_by_month(
                symbol=symbol,
                start_month=month,
                end_month=month,
                frequency=close_df_frequency,
                columns=columns_to_load,
                print_info=False,
            )
            month_close_list.append(price_data["close"].values)
            if load_amount:
                month_amount_list.append(price_data["amount"].values)
            if month_timestamps is None:
                month_timestamps = price_data.index

        # 转换为 numpy 数组 (T, N)
        month_close = np.stack(month_close_list, axis=1)
        all_close_list.append(month_close)
        all_timestamps_list.append(month_timestamps)
        if load_amount:
            month_amount = np.stack(month_amount_list, axis=1)
            all_amount_list.append(month_amount)

    # 4. 合并收盘价数据
    close_array = np.concatenate(all_close_list, axis=0)  # (T_total, N)
    close_timestamps = pd.DatetimeIndex(np.concatenate(all_timestamps_list))
    close_df = pd.DataFrame(close_array, index=close_timestamps, columns=symbols)

    # 合并成交额数据（如果有）
    amount_df = None
    if load_amount:
        amount_array = np.concatenate(all_amount_list, axis=0)  # (T_total, N)
        amount_df = pd.DataFrame(amount_array, index=close_timestamps, columns=symbols)

    # 4. 输出数据统计信息
    logger.info(f"\n{'='*80}")
    logger.info(f"数据加载完成!")
    logger.info(f"因子数据 shape: {factor_data.shape} (T, F, N), 频率: {frequency}")
    logger.info(
        f"收盘价数据 shape: {close_df.shape} (T, N), 频率: {close_df_frequency}"
    )
    if load_amount and amount_df is not None:
        logger.info(f"成交额数据 shape: {amount_df.shape} (T, N)")
    logger.info(f"因子时间范围: {timestamps[0]} 到 {timestamps[-1]}")
    logger.info(f"收盘价时间范围: {close_timestamps[0]} 到 {close_timestamps[-1]}")
    logger.info(f"{'='*80}\n")

    result = {
        "factor_data": factor_data,  # (T, F, N)
        "close_df": close_df,  # DataFrame (T, N)
        "timestamps": timestamps,
    }
    if load_amount and amount_df is not None:
        result["amount_df"] = amount_df  # DataFrame (T, N)

    return result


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


def prepare_cs_model_data_dynamic(
    factors: List[str],
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    symbols_file_path: str = None,
    delay_month: int = 0,
    top_symbols_by_amount: int = None,
    fixed_symbols: List[str] = None,
    force_recache: bool = False,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict:
    """
    准备动态截面深度学习模型数据（支持每月不同的标的数量）

    与 prepare_cs_model_data 的区别：
    - 使用symbols_file_path而不是固定的symbols列表
    - 每个月根据上市时间和成交额动态选择标的
    - 返回按月分组的数据，每个月的标的数量可能不同
    - 保证每个symbol在所有月份中的索引位置固定

    参数:
        factors: 因子表达式列表
        start_month: 开始月份，例如 "202401"
        end_month: 结束月份，例如 "202412"
        frequency: 数据频率，例如 "30m"
        symbols_file_path: symbols文件路径（包含symbol和listing_date），如果fixed_symbols不为None则可忽略
        delay_month: 上市延迟月数
        top_symbols_by_amount: 每月按成交额筛选的标的数量上限（None表示不限制）
        fixed_symbols: 固定的标的列表（如果不为None，则每月都使用相同的标的列表）
        force_recache: 是否强制重新加载（忽略缓存）
        parallel: 是否使用并行处理加载数据
        max_workers: 最大工作进程数，None表示使用CPU核心数

    返回:
        dict: 包含以下键的字典
            - "factor_data_by_month": list of numpy数组，每个shape (T_month, F, N_month)
            - "close_data_by_month": list of numpy数组，每个shape (T_month, N_month)
            - "timestamps_by_month": list of DatetimeIndex
            - "symbols_by_month": dict，每个月实际使用的symbol列表（按顺序对应数组的第三维）
    """
    from load_data.factor_loader import get_cs_factor_data_by_month_dynamic

    logger.info(f"{'='*80}")
    logger.info(f"开始加载动态截面模型数据")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} 到 {end_month}")
    logger.info(f"频率: {frequency}")
    if fixed_symbols is not None:
        logger.info(f"使用固定标的: {len(fixed_symbols)} 个")
    else:
        logger.info(f"上市延迟: {delay_month} 个月")
        logger.info(
            f"成交额筛选: {top_symbols_by_amount if top_symbols_by_amount else '不限制'}"
        )
    logger.info(f"并行加载: {parallel}")
    logger.info(f"{'='*80}")

    # 使用新的动态加载函数
    result = get_cs_factor_data_by_month_dynamic(
        factors=factors,
        symbols_file_path=symbols_file_path,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        data_format="parquet",
        delay_month=delay_month,
        top_symbols_by_amount=top_symbols_by_amount,
        fixed_symbols=fixed_symbols,
        force_recache=force_recache,
        parallel=parallel,
        max_workers=max_workers,
    )

    factor_data_by_month = result["factor_data_by_month"]
    close_data_by_month = result["close_data_by_month"]
    timestamps_by_month = result["timestamps_by_month"]
    symbols_by_month = result["symbols_by_month"]

    # 输出统计信息
    logger.info(f"\n{'='*80}")
    logger.info(f"动态数据加载完成!")
    logger.info(f"月份数: {len(factor_data_by_month)}")
    logger.info(
        f"因子数: {factor_data_by_month[0].shape[1] if factor_data_by_month else 0}"
    )

    # 统计每个月的标的数
    months = sorted(symbols_by_month.keys())
    logger.info(f"每月标的数: {[len(symbols_by_month[m]) for m in months]}")
    for month in months:
        symbols = symbols_by_month[month]
        logger.info(f"  {month}: {len(symbols)} 个标的")

    logger.info(f"{'='*80}\n")

    return {
        "factor_data_by_month": factor_data_by_month,
        "close_data_by_month": close_data_by_month,
        "timestamps_by_month": timestamps_by_month,
        "symbols_by_month": symbols_by_month,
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
