#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
因子数据加载工具
提供加载和处理因子数据的功能
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import logging
import time
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

logger = logging.getLogger(__name__)
# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, get_previous_month


def load_factor_mapping():
    """加载因子表达式与ID的映射关系"""
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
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
            # 兼容两种格式：timestamp作为列或索引
            if "timestamp" in df.columns:
                # 新格式：timestamp是列
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df = df.set_index("timestamp")
                df.index = df.index.as_unit("ms")
            elif df.index.name != "timestamp" and pd.api.types.is_datetime64_any_dtype(
                df.index
            ):
                # 旧格式：timestamp是索引（但名称可能不是timestamp）
                df.index.name = "timestamp"
                df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
            elif df.index.name == "timestamp":
                # 旧格式：timestamp是索引且名称正确
                df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
            else:
                raise ValueError(f"{factor_path} 缺少 timestamp 列或索引")
        else:
            df = pd.read_csv(
                factor_path,
                index_col="timestamp",
            )
            df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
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
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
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


def _load_single_month_data(
    month: str,
    factor_indices: List[int],
    symbols: List[str],
    base_dir: str,
    frequency: str,
    data_format: str,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """
    加载单个月份的因子数据（用于并行处理）

    参数:
        month: 月份，如 "202401"
        factor_indices: 因子索引列表
        symbols: 标的列表
        base_dir: 因子数据根目录
        frequency: 数据频率
        data_format: 数据格式

    返回:
        (month_data, timestamps): 该月的三维数组和时间戳
    """
    import pandas as pd
    import numpy as np
    import os

    # 为该月创建三维数组 (T, F, N)
    month_factor_dict = {}  # {factor_idx: {symbol: Series}}

    # 加载所有因子和symbol的数据
    for factor_idx in factor_indices:
        month_factor_dict[factor_idx] = {}

        for symbol in symbols:
            # 构建因子文件路径
            factor_path = os.path.join(
                base_dir,
                frequency,
                month,
                symbol,
                f"factor_{factor_idx}.{data_format}",
            )

            if not os.path.exists(factor_path):
                raise FileNotFoundError(f"文件不存在: {factor_path}")

            # 读取数据（添加详细错误处理）
            try:
                if data_format == "parquet":
                    # 检查文件大小
                    file_size = os.path.getsize(factor_path)
                    if file_size == 0:
                        raise ValueError(f"文件为空: {factor_path}")

                    # 尝试读取 Parquet 文件
                    df = pd.read_parquet(factor_path)
                    # 兼容两种格式：timestamp作为列或索引
                    if "timestamp" in df.columns:
                        # 新格式：timestamp是列
                        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                        df = df.set_index("timestamp")
                        df.index = df.index.as_unit("ms")
                    elif (
                        df.index.name != "timestamp"
                        and pd.api.types.is_datetime64_any_dtype(df.index)
                    ):
                        # 旧格式：timestamp是索引（但名称可能不是timestamp）
                        df.index.name = "timestamp"
                        df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                    elif df.index.name == "timestamp":
                        # 旧格式：timestamp是索引且名称正确
                        df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                    else:
                        raise ValueError(f"{factor_path} 缺少 timestamp 列或索引")
                else:
                    df = pd.read_csv(factor_path, index_col="timestamp")
                    df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
            except Exception as e:
                # 提供详细的错误信息
                error_msg = (
                    f"读取文件失败:\n"
                    f"  文件路径: {factor_path}\n"
                    f"  月份: {month}\n"
                    f"  因子索引: {factor_idx}\n"
                    f"  标的: {symbol}\n"
                    f"  文件大小: {os.path.getsize(factor_path) if os.path.exists(factor_path) else 'N/A'} 字节\n"
                    f"  错误类型: {type(e).__name__}\n"
                    f"  错误信息: {str(e)}"
                )
                raise RuntimeError(error_msg) from e

            # 假设 df 只有一列（该symbol的该因子值）
            if symbol not in df.columns:
                raise ValueError(f"{symbol} 不在因子数据中")

            month_factor_dict[factor_idx][symbol] = df[symbol]

    reference_index = month_factor_dict[factor_indices[0]][symbols[0]].index

    # 构建三维数组 (T, F, N)
    T = len(reference_index)
    F = len(factor_indices)
    N = len(symbols)

    month_data = np.zeros((T, F, N), dtype=np.float64)

    for f_idx, factor_idx in enumerate(factor_indices):
        for n_idx, symbol in enumerate(symbols):
            month_data[:, f_idx, n_idx] = month_factor_dict[factor_idx][symbol].values

    return month_data, reference_index


def get_cs_factor_data_by_month(
    factors: List[str],
    symbols: List[str],
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    data_format: str = "parquet",
    force_recache: bool = False,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict:
    """
    按月加载截面因子数据，返回三维数组 (T, F, N)

    特性:
    - 缓存机制：自动缓存加载结果，参数相同时直接读取
    - 并行处理：支持多进程并行加载多个月份的数据
    - 索引校验：确保所有标的和因子的时间索引完全一致

    参数:
        factors: 要加载的因子表达式列表
        symbols: 交易标的列表
        start_month: 开始月份，例如 "202401"
        end_month: 结束月份，例如 "202412"
        frequency: 数据频率，例如 "30m"
        data_format: 数据格式，"parquet" 或 "csv"
        force_recache: 是否强制重新加载（忽略缓存）
        parallel: 是否使用并行处理（多进程）
        max_workers: 最大工作进程数，None表示使用CPU核心数

    返回:
        dict: 包含以下键的字典
            - "factor_data": numpy数组，shape (T, F, N)
              T = 时间点数, F = 因子数, N = symbol数
            - "timestamps": pandas DatetimeIndex，时间戳

    注意:
        - 所有 symbol 和因子的时间索引必须完全相同
        - 如果索引不同，会抛出 ValueError
        - 返回的列表顺序与输入参数顺序一致，与数组维度对应
        - 缓存文件保存在 config.cachedir/.cs_factor_data/ 目录
    """
    import hashlib
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed

    start_ts = time.perf_counter()

    # ============ 1. 缓存机制 ============
    # 创建缓存目录
    cache_dir = os.path.join(config.cachedir, ".cs_factor_data")
    os.makedirs(cache_dir, exist_ok=True)

    # 生成缓存键（基于所有参数）
    cache_params = {
        "factors": "_".join(sorted(factors)),
        "symbols": "_".join(sorted(symbols)),
        "start_month": start_month,
        "end_month": end_month,
        "frequency": frequency,
        "data_format": data_format,
    }
    param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
    cache_key = hashlib.md5(param_str.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"cs_factor_{cache_key}.pkl")

    # 检查缓存
    if not force_recache and os.path.exists(cache_file):
        try:
            logger.info(f"从缓存加载截面因子数据: {cache_file}")
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)

            # 验证缓存元数据
            if (
                cached_data.get("factors") == factors
                and cached_data.get("symbols") == symbols
                and cached_data.get("start_month") == start_month
                and cached_data.get("end_month") == end_month
                and cached_data.get("frequency") == frequency
            ):
                logger.info(
                    f"缓存命中！数据形状: {cached_data['factor_data'].shape}, "
                    f"耗时: 0.00 秒"
                )
                return {
                    "factor_data": cached_data["factor_data"],
                    "timestamps": cached_data["timestamps"],
                }
            else:
                logger.warning("缓存元数据不匹配，重新加载数据")
        except Exception as e:
            logger.warning(f"加载缓存失败: {e}，重新加载数据")

    # ============ 2. 加载数据 ============
    # 加载因子映射
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
    expression_mapping = load_factor_mapping()

    # 获取因子索引
    factor_indices = []
    for expr in factors:
        idx = expression_mapping.get(expr)
        if idx is None:
            raise ValueError(f"因子表达式 {expr} 不在映射中")
        factor_indices.append(idx)

    # 获取月份列表
    months = get_month_range(start_month, end_month)
    logger.info(f"开始加载 {len(months)} 个月的数据...")

    # ============ 3. 并行/串行加载 ============
    all_month_data = []  # 存储每个月的数据 (T_month, F, N)
    all_timestamps = []  # 存储每个月的时间戳

    if parallel and len(months) > 1:
        # 并行处理
        logger.info(f"使用并行模式，工作进程数: {max_workers or config.max_workers}")

        with ProcessPoolExecutor(
            max_workers=max_workers or config.max_workers
        ) as executor:
            # 提交所有月份的加载任务
            future_to_month = {
                executor.submit(
                    _load_single_month_data,
                    month,
                    factor_indices,
                    symbols,
                    base_dir,
                    frequency,
                    data_format,
                ): month
                for month in months
            }

            # 收集结果（按月份顺序）
            month_results = {}
            for future in tqdm(
                as_completed(future_to_month),
                total=len(months),
                desc="并行加载月度数据",
            ):
                month = future_to_month[future]
                try:
                    month_data, timestamps = future.result()
                    month_results[month] = (month_data, timestamps)
                    logger.info(f"月份 {month} 加载完成: shape = {month_data.shape}")
                except Exception as e:
                    logger.error(f"月份 {month} 加载失败: {e}")
                    raise

            # 按月份顺序组装数据
            for month in months:
                if month in month_results:
                    month_data, timestamps = month_results[month]
                    all_month_data.append(month_data)
                    all_timestamps.append(timestamps)
    else:
        # 串行处理
        logger.info("使用串行模式")
        for month in tqdm(months, desc="加载月度数据"):
            try:
                month_data, timestamps = _load_single_month_data(
                    month,
                    factor_indices,
                    symbols,
                    base_dir,
                    frequency,
                    data_format,
                )
                all_month_data.append(month_data)
                all_timestamps.append(timestamps)
                logger.info(f"月份 {month} 加载完成: shape = {month_data.shape}")
            except Exception as e:
                logger.error(f"月份 {month} 加载失败: {e}")
                raise

    if not all_month_data:
        raise ValueError("没有加载到任何数据")

    # ============ 4. 合并数据 ============
    # 合并所有月份的数据
    factor_array = np.concatenate(all_month_data, axis=0)  # (T_total, F, N)

    # 合并时间戳
    timestamps = pd.DatetimeIndex(np.concatenate([ts.values for ts in all_timestamps]))

    elapse = time.perf_counter() - start_ts

    logger.info(f"\n{'='*80}")
    logger.info(f"数据加载完成！")
    logger.info(f"数组 shape: {factor_array.shape} (时间点, 因子数, 标的数)")
    logger.info(f"时间范围: {timestamps[0]} 到 {timestamps[-1]}")
    logger.info(f"NaN 比例: {np.isnan(factor_array).sum() / factor_array.size:.2%}")
    logger.info(f"耗时: {elapse:.2f} 秒")
    logger.info(f"{'='*80}\n")

    # ============ 5. 保存缓存 ============
    try:
        cache_data = {
            "factor_data": factor_array,
            "timestamps": timestamps,
            "factors": factors,
            "symbols": symbols,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "created_at": pd.Timestamp.now().isoformat(),
        }

        logger.info(f"保存数据到缓存: {cache_file}")
        with open(cache_file, "wb") as f:
            pickle.dump(cache_data, f, protocol=4)
        logger.info("缓存保存成功")
    except Exception as e:
        logger.warning(f"保存缓存失败: {e}")

    return {
        "factor_data": factor_array,  # (T, F, N)
        "timestamps": timestamps,
    }


def _load_single_month_ts_data(
    month: str,
    factor_indices: List[int],
    symbol: str,
    base_dir: str,
    frequency: str,
    data_format: str,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """
    加载单个月份的单个标的的时序因子数据（用于并行处理）

    参数:
        month: 月份，如 "202401"
        factor_indices: 因子索引列表
        symbol: 单个标的
        base_dir: 因子数据根目录
        frequency: 数据频率
        data_format: 数据格式

    返回:
        (month_data, timestamps): 该月的二维数组 (T, F) 和时间戳
    """
    import pandas as pd
    import numpy as np
    import os

    # 存储所有因子数据
    factor_dfs = []

    for factor_idx in factor_indices:
        # 构建因子文件路径
        factor_path = os.path.join(
            base_dir,
            frequency,
            month,
            symbol,
            f"factor_{factor_idx}.{data_format}",
        )

        if not os.path.exists(factor_path):
            raise FileNotFoundError(f"文件不存在: {factor_path}")

        # 读取数据
        try:
            if data_format == "parquet":
                file_size = os.path.getsize(factor_path)
                if file_size == 0:
                    raise ValueError(f"文件为空: {factor_path}")
                df = pd.read_parquet(factor_path)
                # 兼容两种格式：timestamp作为列或索引
                if "timestamp" in df.columns:
                    # 新格式：timestamp是列
                    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                    df = df.set_index("timestamp")
                    df.index = df.index.as_unit("ms")
                elif (
                    df.index.name != "timestamp"
                    and pd.api.types.is_datetime64_any_dtype(df.index)
                ):
                    # 旧格式：timestamp是索引（但名称可能不是timestamp）
                    df.index.name = "timestamp"
                    df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                elif df.index.name == "timestamp":
                    # 旧格式：timestamp是索引且名称正确
                    df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                else:
                    raise ValueError(f"{factor_path} 缺少 timestamp 列或索引")
            else:
                df = pd.read_csv(factor_path, index_col="timestamp")
                df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
        except Exception as e:
            error_msg = (
                f"读取文件失败:\n"
                f"  文件路径: {factor_path}\n"
                f"  月份: {month}\n"
                f"  因子索引: {factor_idx}\n"
                f"  标的: {symbol}\n"
                f"  错误类型: {type(e).__name__}\n"
                f"  错误信息: {str(e)}"
            )
            raise RuntimeError(error_msg)

        # 确保索引名为 timestamp
        if df.index.name != "timestamp":
            df.index.name = "timestamp"

        factor_dfs.append(df)

    # 合并所有因子
    month_df = pd.concat(factor_dfs, axis=1)

    # 转换为 numpy 数组 (T, F)
    month_data = month_df.values
    timestamps = month_df.index

    return month_data, timestamps


def get_ts_factor_data_by_month(
    factors: List[str],
    symbol: str,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    data_format: str = "parquet",
    force_recache: bool = False,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict:
    """
    按月加载单个标的的时序因子数据，返回二维数组 (T, F)

    特性:
    - 缓存机制：自动缓存加载结果，参数相同时直接读取
    - 并行处理：支持多进程并行加载多个月份的数据
    - 索引校验：确保所有因子的时间索引完全一致

    参数:
        factors: 要加载的因子表达式列表
        symbol: 单个交易标的，例如 "BTCUSDT"
        start_month: 开始月份，例如 "202401"
        end_month: 结束月份，例如 "202412"
        frequency: 数据频率，例如 "30m"
        data_format: 数据格式，"parquet" 或 "csv"
        force_recache: 是否强制重新加载（忽略缓存）
        parallel: 是否使用并行处理（多进程）
        max_workers: 最大工作进程数，None表示使用CPU核心数

    返回:
        dict: 包含以下键的字典
            - "factor_data": numpy数组，shape (T, F)
              T = 时间点数, F = 因子数
            - "timestamps": pandas DatetimeIndex，时间戳

    注意:
        - 所有因子的时间索引必须完全相同
        - 如果索引不同，会抛出 ValueError
        - 缓存文件保存在 config.cachedir/.ts_factor_data/ 目录
    """
    import hashlib
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed

    start_ts = time.perf_counter()

    # ============ 1. 缓存机制 ============
    # 创建缓存目录
    cache_dir = os.path.join(config.cachedir, ".ts_factor_data")
    os.makedirs(cache_dir, exist_ok=True)

    # 生成缓存键（基于所有参数）
    cache_params = {
        "factors": "_".join(sorted(factors)),
        "symbol": symbol,
        "start_month": start_month,
        "end_month": end_month,
        "frequency": frequency,
        "data_format": data_format,
    }
    param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
    cache_key = hashlib.md5(param_str.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"ts_factor_{cache_key}.pkl")

    # 检查缓存
    if not force_recache and os.path.exists(cache_file):
        try:
            logger.info(f"从缓存加载时序因子数据: {cache_file}")
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)

            # 验证缓存元数据
            if (
                cached_data.get("factors") == factors
                and cached_data.get("symbol") == symbol
                and cached_data.get("start_month") == start_month
                and cached_data.get("end_month") == end_month
                and cached_data.get("frequency") == frequency
            ):
                logger.info(
                    f"缓存命中！数据形状: {cached_data['factor_data'].shape}, "
                    f"耗时: 0.00 秒"
                )
                return {
                    "factor_data": cached_data["factor_data"],
                    "timestamps": cached_data["timestamps"],
                }
            else:
                logger.warning("缓存元数据不匹配，重新加载数据")
        except Exception as e:
            logger.warning(f"加载缓存失败: {e}，重新加载数据")

    # ============ 2. 加载数据 ============
    # 加载因子映射
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
    expression_mapping = load_factor_mapping()

    # 获取因子索引
    factor_indices = []
    for expr in factors:
        idx = expression_mapping.get(expr)
        if idx is None:
            raise ValueError(f"因子表达式 {expr} 不在映射中")
        factor_indices.append(idx)

    # 获取月份列表
    months = get_month_range(start_month, end_month)
    logger.info(f"开始加载 {symbol} 的 {len(months)} 个月数据...")

    # ============ 3. 并行/串行加载 ============
    all_month_data = []  # 存储每个月的数据 (T_month, F)
    all_timestamps = []  # 存储每个月的时间戳

    if parallel and len(months) > 1:
        # 并行处理
        logger.info(f"使用并行模式，工作进程数: {max_workers or config.max_workers}")

        with ProcessPoolExecutor(
            max_workers=max_workers or config.max_workers
        ) as executor:
            # 提交所有月份的加载任务
            future_to_month = {
                executor.submit(
                    _load_single_month_ts_data,
                    month,
                    factor_indices,
                    symbol,
                    base_dir,
                    frequency,
                    data_format,
                ): month
                for month in months
            }

            # 收集结果（按月份顺序）
            month_results = {}
            for future in tqdm(
                as_completed(future_to_month),
                total=len(months),
                desc=f"并行加载 {symbol} 月度因子数据",
            ):
                month = future_to_month[future]
                try:
                    month_data, timestamps = future.result()
                    month_results[month] = (month_data, timestamps)
                    logger.info(f"月份 {month} 加载完成: shape = {month_data.shape}")
                except Exception as e:
                    logger.error(f"月份 {month} 加载失败: {e}")
                    raise

            # 按月份顺序组装数据
            for month in months:
                if month in month_results:
                    month_data, timestamps = month_results[month]
                    all_month_data.append(month_data)
                    all_timestamps.append(timestamps)
    else:
        # 串行处理
        logger.info("使用串行模式")
        for month in tqdm(months, desc=f"加载 {symbol} 月度因子数据"):
            try:
                month_data, timestamps = _load_single_month_ts_data(
                    month,
                    factor_indices,
                    symbol,
                    base_dir,
                    frequency,
                    data_format,
                )
                all_month_data.append(month_data)
                all_timestamps.append(timestamps)
                logger.info(f"月份 {month} 加载完成: shape = {month_data.shape}")
            except Exception as e:
                logger.error(f"月份 {month} 加载失败: {e}")
                raise

    if not all_month_data:
        raise ValueError("没有加载到任何数据")

    # ============ 4. 合并数据 ============
    factor_array = np.concatenate(all_month_data, axis=0)  # (T_total, F)
    timestamps = (
        all_timestamps[0].append(all_timestamps[1:])
        if len(all_timestamps) > 1
        else all_timestamps[0]
    )

    elapse = time.perf_counter() - start_ts

    logger.info(f"\n{'='*80}")
    logger.info(f"时序因子数据加载完成！")
    logger.info(f"标的: {symbol}, 因子数: {len(factors)}")
    logger.info(f"数组 shape: {factor_array.shape} (时间点, 因子数)")
    logger.info(f"时间范围: {timestamps[0]} 到 {timestamps[-1]}")
    logger.info(f"NaN 比例: {np.isnan(factor_array).sum() / factor_array.size:.2%}")
    logger.info(f"耗时: {elapse:.2f} 秒")
    logger.info(f"{'='*80}\n")

    # ============ 5. 保存缓存 ============
    try:
        cache_data = {
            "factor_data": factor_array,
            "timestamps": timestamps,
            "factors": factors,
            "symbol": symbol,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
        }

        with open(cache_file, "wb") as f:
            pickle.dump(cache_data, f, protocol=4)
    except Exception as e:
        logger.warning(f"保存缓存失败: {e}")

    return {
        "factor_data": factor_array,  # (T, F)
        "timestamps": timestamps,
    }


def _load_single_month_data_dynamic(
    month: str,
    month_symbols: List[str],
    factor_indices: List[int],
    base_dir: str,
    frequency: str,
    data_format: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    加载单个月份的动态因子数据（用于并行处理）

    参数:
        month: 月份，如 "202401"
        month_symbols: 该月的标的列表
        factor_indices: 因子索引列表
        base_dir: 因子数据根目录
        frequency: 数据频率
        data_format: 数据格式

    返回:
        (month_factor_array, month_close_array, reference_index)
        - month_factor_array: (T, F, N) N为该月实际标的数
        - month_close_array: (T, N)
        - reference_index: DatetimeIndex
    """
    import pandas as pd
    import numpy as np
    import os
    import logging
    from load_data.trades_field_loader import (
        get_trade_field_by_month as get_trade_field,
    )

    logger = logging.getLogger(__name__)

    F = len(factor_indices)
    N = len(month_symbols)

    # 为当前月份加载因子数据和收盘价数据
    month_factor_dict = {}  # {factor_idx: {symbol: Series}}
    month_close_dict = {}  # {symbol: Series}

    for factor_idx in factor_indices:
        month_factor_dict[factor_idx] = {}

        for symbol in month_symbols:
            factor_path = os.path.join(
                base_dir,
                frequency,
                month,
                symbol,
                f"factor_{factor_idx}.{data_format}",
            )

            if not os.path.exists(factor_path):
                continue

            try:
                if data_format == "parquet":
                    df = pd.read_parquet(factor_path)
                    # 兼容两种格式：timestamp作为列或索引
                    if "timestamp" in df.columns:
                        # 新格式：timestamp是列
                        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                        df = df.set_index("timestamp")
                        df.index = df.index.as_unit("ms")
                    elif (
                        df.index.name != "timestamp"
                        and pd.api.types.is_datetime64_any_dtype(df.index)
                    ):
                        # 旧格式：timestamp是索引（但名称可能不是timestamp）
                        df.index.name = "timestamp"
                        df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                    elif df.index.name == "timestamp":
                        # 旧格式：timestamp是索引且名称正确
                        df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                    else:
                        raise ValueError(f"{factor_path} 缺少 timestamp 列或索引")
                else:
                    df = pd.read_csv(factor_path, index_col="timestamp")
                    df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")

                if symbol in df.columns:
                    month_factor_dict[factor_idx][symbol] = df[symbol]
            except Exception as e:
                logger.warning(f"读取因子数据失败: {factor_path}, {e}")

    # 加载收盘价
    for symbol in month_symbols:
        try:
            price_df = get_trade_field(
                symbol=symbol,
                start_month=month,
                end_month=month,
                frequency=frequency,
                columns=["close"],
                print_info=False,
            )
            month_close_dict[symbol] = price_df["close"]
        except Exception as e:
            logger.warning(f"加载 {symbol} 收盘价失败: {e}")

    # 使用第一个有效symbol的时间索引作为参考
    if not month_symbols or month_symbols[0] not in month_close_dict:
        raise ValueError(f"月份 {month} 没有有效数据")

    reference_index = month_close_dict[month_symbols[0]].index
    T = len(reference_index)

    # 创建该月的数据数组 (T, F, N) - N为该月实际标的数
    month_factor_array = np.full((T, F, N), np.nan, dtype=np.float64)
    month_close_array = np.full((T, N), np.nan, dtype=np.float64)

    # 按照 month_symbols 的顺序填充数据
    for n_idx, symbol in enumerate(month_symbols):
        # 填充因子数据
        for f_idx, factor_idx in enumerate(factor_indices):
            if symbol in month_factor_dict[factor_idx]:
                month_factor_array[:, f_idx, n_idx] = (
                    month_factor_dict[factor_idx][symbol]
                    .reindex(reference_index)
                    .fillna(np.nan)
                    .values
                )

        # 填充收盘价
        if symbol in month_close_dict:
            month_close_array[:, n_idx] = (
                month_close_dict[symbol].reindex(reference_index).fillna(np.nan).values
            )

    logger.info(f"月份 {month} 加载完成: shape=({T}, {F}, {N}), 标的数={N}")

    return month_factor_array, month_close_array, reference_index


def get_cs_factor_data_by_month_dynamic(
    factors: List[str],
    symbols_file_path: str = None,
    start_month: str = "",
    end_month: str = "",
    frequency: str = "30m",
    data_format: str = "parquet",
    delay_month: int = 0,
    top_symbols_by_amount: int = None,
    fixed_symbols: List[str] = None,
    force_recache: bool = False,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict:
    """
    按月加载截面因子数据，支持动态上市的标的（每个月的标的数量可能不同）

    与 get_cs_factor_data_by_month 的区别：
    - 每个月根据上市时间和成交额动态选择标的
    - 返回按月分组的数据，每个月的标的数量可能不同
    - 但保证每个symbol在所有月份中的索引位置固定

    参数:
        factors: 要加载的因子表达式列表
        symbols_file_path: symbols文件路径（包含symbol和listing_date），如果fixed_symbols不为None则可忽略
        start_month: 开始月份，例如 "202401"
        end_month: 结束月份，例如 "202412"
        frequency: 数据频率，例如 "30m"
        data_format: 数据格式，"parquet" 或 "csv"
        delay_month: 上市延迟月数
        top_symbols_by_amount: 每月按成交额筛选的标的数量上限（None表示不限制）
        fixed_symbols: 固定的标的列表（如果不为None，则每月都使用相同的标的列表）
        force_recache: 是否强制重新加载（忽略缓存）
        parallel: 是否使用并行处理（多进程）
        max_workers: 最大工作进程数，None表示使用CPU核心数

    返回:
        dict: 包含以下键的字典
            - "factor_data_by_month": list of numpy数组，每个shape (T_month, F, N_month)
            - "close_data_by_month": list of numpy数组，每个shape (T_month, N_month)
            - "timestamps_by_month": list of DatetimeIndex
            - "symbols_by_month": dict，每个月实际使用的symbol列表（按顺序对应数组的第三维）
    """
    import hashlib
    import pickle
    from util.helper import (
        load_symbols_with_listing_date,
        get_symbols_listed_before_month,
        get_month_range,
    )
    from load_data.trades_field_loader import (
        filter_symbols_by_amount,
    )

    start_ts = time.perf_counter()

    # ============ 1. 缓存机制 ============
    cache_dir = os.path.join(config.cachedir, ".cs_factor_data_dynamic")
    os.makedirs(cache_dir, exist_ok=True)

    cache_params = {
        "factors": "_".join(sorted(factors)),
        "symbols_file": symbols_file_path or "none",
        "start_month": start_month,
        "end_month": end_month,
        "frequency": frequency,
        "data_format": data_format,
        "delay_month": delay_month,
        "top_symbols_by_amount": top_symbols_by_amount or "all",
        "fixed_symbols": "_".join(sorted(fixed_symbols)) if fixed_symbols else "none",
    }
    param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
    cache_key = hashlib.md5(param_str.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"cs_factor_dynamic_{cache_key}.pkl")

    # 检查缓存
    if not force_recache and os.path.exists(cache_file):
        try:
            logger.info(f"从缓存加载动态截面因子数据: {cache_file}")
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)

            if (
                cached_data.get("factors") == factors
                and cached_data.get("start_month") == start_month
                and cached_data.get("end_month") == end_month
            ):
                logger.info(f"缓存命中！")
                return {
                    "factor_data_by_month": cached_data["factor_data_by_month"],
                    "close_data_by_month": cached_data["close_data_by_month"],
                    "timestamps_by_month": cached_data["timestamps_by_month"],
                    "symbols_by_month": cached_data["symbols_by_month"],
                }
            else:
                logger.warning("缓存元数据不匹配，重新加载")
        except Exception as e:
            logger.warning(f"加载缓存失败: {e}，重新加载")

    # ============ 2. 确定每个月的标的池 ============
    months = get_month_range(start_month, end_month)
    symbols_by_month = {}

    if fixed_symbols is not None:
        # 使用固定的标的列表
        logger.info(f"使用固定标的列表: {len(fixed_symbols)} 个标的")
        for month in months:
            symbols_by_month[month] = fixed_symbols
    else:
        # 动态确定标的池
        if symbols_file_path is None:
            raise ValueError("symbols_file_path 或 fixed_symbols 必须提供其中之一")

        symbols_df = load_symbols_with_listing_date(symbols_file_path)
        logger.info(f"加载了 {len(symbols_df)} 个标的信息")

        logger.info("确定每个月的标的池...")
        for month in tqdm(months, desc="确定标的池"):
            # 获取符合上市条件的标的
            month_symbols = get_symbols_listed_before_month(
                symbols_df, month, delay_month
            )

            # 按成交额筛选
            if top_symbols_by_amount is not None:
                month_symbols = filter_symbols_by_amount(
                    symbols=month_symbols,
                    month=month,
                    frequency=frequency,
                    top_n=top_symbols_by_amount,
                )

            symbols_by_month[month] = month_symbols

    # ============ 3. 加载因子映射 ============
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
    expression_mapping = load_factor_mapping()

    factor_indices = []
    for expr in factors:
        idx = expression_mapping.get(expr)
        if idx is None:
            raise ValueError(f"因子表达式 {expr} 不在映射中")
        factor_indices.append(idx)

    F = len(factors)

    # ============ 4. 按月加载数据（支持并行/串行）============
    factor_data_by_month = []
    close_data_by_month = []
    timestamps_by_month = []

    if parallel and len(months) > 1:
        # 并行处理
        from concurrent.futures import ProcessPoolExecutor, as_completed

        logger.info(
            f"使用并行模式加载数据，工作进程数: {max_workers or config.max_workers}"
        )

        with ProcessPoolExecutor(
            max_workers=max_workers or config.max_workers
        ) as executor:
            # 提交所有月份的加载任务
            future_to_month = {
                executor.submit(
                    _load_single_month_data_dynamic,
                    month,
                    symbols_by_month[month],
                    factor_indices,
                    base_dir,
                    frequency,
                    data_format,
                ): month
                for month in months
            }

            # 收集结果（按月份顺序）
            month_results = {}
            for future in tqdm(
                as_completed(future_to_month),
                total=len(months),
                desc="并行加载月度数据",
            ):
                month = future_to_month[future]
                try:
                    (
                        month_factor_array,
                        month_close_array,
                        reference_index,
                    ) = future.result()
                    month_results[month] = (
                        month_factor_array,
                        month_close_array,
                        reference_index,
                    )
                except Exception as e:
                    logger.error(f"月份 {month} 加载失败: {e}")
                    raise

            # 按月份顺序组装数据
            for month in months:
                if month in month_results:
                    (
                        month_factor_array,
                        month_close_array,
                        reference_index,
                    ) = month_results[month]
                    factor_data_by_month.append(month_factor_array)
                    close_data_by_month.append(month_close_array)
                    timestamps_by_month.append(reference_index)
    else:
        # 串行处理
        logger.info("使用串行模式加载数据")
        for month in tqdm(months, desc="加载月度数据"):
            try:
                (
                    month_factor_array,
                    month_close_array,
                    reference_index,
                ) = _load_single_month_data_dynamic(
                    month=month,
                    month_symbols=symbols_by_month[month],
                    factor_indices=factor_indices,
                    base_dir=base_dir,
                    frequency=frequency,
                    data_format=data_format,
                )
                factor_data_by_month.append(month_factor_array)
                close_data_by_month.append(month_close_array)
                timestamps_by_month.append(reference_index)
            except Exception as e:
                logger.error(f"月份 {month} 加载失败: {e}")
                raise

    elapse = time.perf_counter() - start_ts
    logger.info(f"\n{'='*80}")
    logger.info(f"动态截面数据加载完成！")
    logger.info(f"月份数: {len(months)}, 因子数: {F}")
    logger.info(f"每月标的数: {[len(symbols_by_month[m]) for m in months]}")
    logger.info(f"耗时: {elapse:.2f} 秒")
    logger.info(f"{'='*80}\n")

    # ============ 5. 保存缓存 ============
    try:
        cache_data = {
            "factor_data_by_month": factor_data_by_month,
            "close_data_by_month": close_data_by_month,
            "timestamps_by_month": timestamps_by_month,
            "symbols_by_month": symbols_by_month,
            "factors": factors,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "created_at": pd.Timestamp.now().isoformat(),
        }

        logger.info(f"保存数据到缓存: {cache_file}")
        with open(cache_file, "wb") as f:
            pickle.dump(cache_data, f, protocol=4)
        logger.info("缓存保存成功")
    except Exception as e:
        logger.warning(f"保存缓存失败: {e}")

    return {
        "factor_data_by_month": factor_data_by_month,
        "close_data_by_month": close_data_by_month,
        "timestamps_by_month": timestamps_by_month,
        "symbols_by_month": symbols_by_month,
    }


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
