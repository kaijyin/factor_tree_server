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


def split_cs_data_by_time(
    data: Dict,
    train_ratio: float = 0.8,
) -> Tuple[Dict, Dict]:
    """
    按时间顺序拆分截面数据为训练集和测试集

    参数:
        data: prepare_cs_model_data 返回的数据字典
        train_ratio: 训练集占比

    返回:
        (train_data, test_data): 两个数据字典
    """
    T = data["factor_data"].shape[0]
    split_idx = int(T * train_ratio)

    train_data = {
        "factor_data": data["factor_data"][:split_idx],
        "close_df": data["close_df"].iloc[:split_idx],
        "timestamps": data["timestamps"][:split_idx],
    }

    test_data = {
        "factor_data": data["factor_data"][split_idx:],
        "close_df": data["close_df"].iloc[split_idx:],
        "timestamps": data["timestamps"][split_idx:],
    }

    logger.info(f"数据拆分完成:")
    logger.info(
        f"训练集: {train_data['factor_data'].shape[0]} 个时间点，{train_data['factor_data'].shape[1]} 个因子，{train_data['factor_data'].shape[2]} 个标的"
    )
    logger.info(
        f"测试集: {test_data['factor_data'].shape[0]} 个时间点，{test_data['factor_data'].shape[1]} 个因子，{test_data['factor_data'].shape[2]} 个标的"
    )

    return train_data, test_data


def normalize_cs_factors(
    train_factor_data: np.ndarray,
    test_factor_data: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    对截面因子进行标准化（在最后一个维度 N 上做 zscore）

    参数:
        train_factor_data: 训练集因子，shape (T, F, N)
        test_factor_data: 测试集因子，shape (T, F, N)，可选

    返回:
        (normalized_train, normalized_test)

    注意:
        截面标准化在每个时间点独立进行，即对每个 (t, f) 的所有 n 做标准化
    """
    # 对训练集做截面标准化
    # 对 axis=2（最后一个维度 N）计算均值和标准差
    train_mean = np.nanmean(train_factor_data, axis=2, keepdims=True)  # (T, F, 1)
    train_std = np.nanstd(train_factor_data, axis=2, keepdims=True)  # (T, F, 1)
    train_std = np.where(train_std < 1e-8, 1.0, train_std)  # 避免除以0

    # 标准化
    train_normalized = (train_factor_data - train_mean) / train_std

    # 对测试集做截面标准化（独立计算，不使用训练集的统计量）
    if test_factor_data is not None:
        test_mean = np.nanmean(test_factor_data, axis=2, keepdims=True)
        test_std = np.nanstd(test_factor_data, axis=2, keepdims=True)
        test_std = np.where(test_std < 1e-8, 1.0, test_std)
        test_normalized = (test_factor_data - test_mean) / test_std
    else:
        test_normalized = None

    logger.info(f"截面标准化完成，在维度 N（标的数）上进行 zscore")

    return train_normalized, test_normalized
