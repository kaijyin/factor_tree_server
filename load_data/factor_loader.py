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
from typing import List, Dict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)
# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_factor_mapping():
    """加载因子表达式与ID的映射关系"""
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    mapping_file = os.path.join(base_dir, "expression_mapping.json")

    if not os.path.exists(mapping_file):
        return {}

    with open(mapping_file, "r", encoding="utf-8") as f:
        expression_mapping = json.load(f)

    return expression_mapping


def get_factor_data_by_day(
    factors_to_use: List[str],
    symbols: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    data_format: str,
) -> pd.DataFrame:
    """
    加载指定因子的所有数据,把因子数据按照timestamp为索引合并成一个数据框

    Args:
        factors_to_use: 要加载的因子表达式列表
        symbols: 交易标的列表
        start_date: 开始日期 (格式: YYYYMMDD)
        end_date: 结束日期 (格式: YYYYMMDD)
        frequency: 数据频率 (如 "1m")
        data_format: 数据格式 ("parquet" 或 "csv")

    Returns:
        合并后的因子数据框
    """
    base_dir = os.path.join(config.datadir, config.market_type, "factors")

    expression_mapping = load_factor_mapping()

    # 获取因子索引
    factor_indices = {
        expr: idx for expr, idx in expression_mapping.items() if expr in factors_to_use
    }

    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    if not factor_indices:
        raise ValueError("没有有效的因子可加载")

    # 准备符号列名
    symbol_cols = [symbol.lower().replace("/", "_") for symbol in symbols]

    # 定义加载单个因子数据的函数
    def load_factor_data(day, expr, idx):
        try:
            # 构建因子文件路径
            factor_path = os.path.join(
                base_dir,
                day,
                frequency,
                f"factor_{idx}.{data_format}",
            )

            # 检查文件是否存在
            if not os.path.exists(factor_path):
                logger.warning(f"因子文件不存在: {factor_path}")
                return None

            # 读取数据
            if data_format == "parquet":
                df = pd.read_parquet(factor_path, columns=["timestamp"] + symbol_cols)
            else:
                df = pd.read_csv(factor_path, usecols=["timestamp"] + symbol_cols)

            # 重置索引，确保时间戳是列
            if df.index.name == "timestamp":
                df = df.reset_index()

            # 重命名列，使其包含因子信息
            for col in df.columns:
                if col != "timestamp":
                    df = df.rename(columns={col: f"{idx}_{col}"})

            # 确保时间戳是datetime类型
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                return df

            return None
        except Exception as e:
            logger.error(f"读取因子文件失败: {factor_path}, 错误: {e}")
            return None

    # 定义加载单个日期所有因子的函数
    def load_day_factors(day):
        with ThreadPoolExecutor(
            max_workers=min(len(factor_indices), config.max_workers)
        ) as executor:
            factor_futures = {
                executor.submit(load_factor_data, day, expr, idx): (expr, idx)
                for expr, idx in factor_indices.items()
            }

            day_dfs = []
            for future in as_completed(factor_futures):
                df = future.result()
                if df is not None:
                    day_dfs.append(df)

        if not day_dfs:
            return None

        # 合并当天的所有因子数据
        day_df = day_dfs[0]
        for i in range(1, len(day_dfs)):
            day_df = pd.merge(day_df, day_dfs[i], on=["timestamp"], how="outer")

        return day_df

    # 并行加载所有日期的数据
    with ThreadPoolExecutor(
        max_workers=min(len(date_range), config.max_workers)
    ) as executor:
        # 提交所有任务但保存映射关系
        futures_dict = {
            day: executor.submit(load_day_factors, day) for day in date_range
        }

        # 按照原始日期顺序获取结果
        all_factor_dfs = []
        for day in tqdm(date_range, desc="按日期顺序加载因子数据"):
            future = futures_dict[day]
            try:
                day_df = future.result()
                if day_df is not None:
                    all_factor_dfs.append(day_df)
            except Exception as e:
                logger.error(f"处理日期 {day} 时出错: {e}")

    # 合并所有日期的数据
    if not all_factor_dfs:
        raise ValueError("没有加载到任何因子数据")

    # 由于按日期顺序添加，合并后不需要排序
    combined_df = pd.concat(all_factor_dfs, ignore_index=True)

    # 获取成功加载的因子列表
    loaded_factors = set()
    for col in combined_df.columns:
        if col != "timestamp" and col != "index":
            col_idx = col.split("_")[0]
            loaded_factors.add(col_idx)

    logger.info(
        f"成功加载 {len(factors_to_use)}个表达式，共 {len(loaded_factors)}/{len(factors_to_use)} 个因子, {len(combined_df)} 行数据"
    )

    return combined_df


def get_factor_data_by_month(
    factors_to_use: List[str],
    symbols: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str,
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
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    expression_mapping = load_factor_mapping()

    # 获取因子索引
    factor_indices = {
        expr: idx for expr, idx in expression_mapping.items() if expr in factors_to_use
    }

    if not factor_indices:
        raise ValueError("没有有效的因子可加载")

    # 准备符号列名
    symbol_cols = [symbol.lower().replace("/", "_") for symbol in symbols]

    # 生成月份范围
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:6])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:6])

    months = []
    current_year = start_year
    current_month = start_month_num

    while current_year < end_year or (
        current_year == end_year and current_month <= end_month_num
    ):
        months.append(f"{current_year}{current_month:02d}")

        # 更新到下一个月
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    # 定义加载单个因子数据的函数
    def load_factor_data(month, expr, idx):
        try:
            # 构建因子文件路径
            factor_path = os.path.join(
                base_dir,
                month,
                frequency,
                f"factor_{idx}.{data_format}",
            )

            # 检查文件是否存在
            if not os.path.exists(factor_path):
                logger.warning(f"因子文件不存在: {factor_path}")
                return None

            # 读取数据
            if data_format == "parquet":
                df = pd.read_parquet(factor_path, columns=symbol_cols)
            else:
                df = pd.read_csv(
                    factor_path,
                    index_col="timestamp",
                    usecols=["timestamp"] + symbol_cols,
                )

            # 重置索引，确保时间戳是列
            if df.index.name == "timestamp":
                df = df.reset_index()

            # 重命名列，使其包含因子信息
            for col in df.columns:
                if col != "timestamp":
                    df = df.rename(columns={col: f"{idx}_{col}"})

            # 确保时间戳是datetime类型
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])

            logger.info(f"因子{idx} 加载月份 {month} 的因子数据成功")
            return df

        except Exception as e:
            logger.error(f"读取因子文件失败: {factor_path}, 错误: {e}")
            return None

    # 定义加载单个月所有因子的函数
    def load_month_factors(month):
        with ThreadPoolExecutor(
            max_workers=min(len(factor_indices), config.max_workers)
        ) as executor:
            factor_futures = {
                executor.submit(load_factor_data, month, expr, idx): (expr, idx)
                for expr, idx in factor_indices.items()
            }

            month_dfs = []
            for future in as_completed(factor_futures):
                df = future.result()
                if df is not None:
                    month_dfs.append(df)

        if not month_dfs:
            return None

        # 合并当月的所有因子数据
        month_df = month_dfs[0]
        for i in range(1, len(month_dfs)):
            month_df = pd.merge(month_df, month_dfs[i], on="timestamp", how="inner")
        logger.info(f"加载月份 {month} 的因子数据成功")
        return month_df

    # 并行加载所有月份的数据
    with ThreadPoolExecutor(
        max_workers=min(len(months), config.max_workers)
    ) as executor:
        # 提交所有任务但保存映射关系
        futures_dict = {
            month: executor.submit(load_month_factors, month) for month in months
        }

        # 按照原始月份顺序获取结果
        all_factor_dfs = []
        for month in tqdm(months, desc="按月份顺序加载因子数据"):
            future = futures_dict[month]
            try:
                month_df = future.result()
                if month_df is not None:
                    all_factor_dfs.append(month_df)
            except Exception as e:
                logger.error(f"处理月份 {month} 时出错: {e}")

    # 合并所有月份的数据
    if not all_factor_dfs:
        raise ValueError("没有加载到任何因子数据")

    combined_df = pd.concat(all_factor_dfs, ignore_index=True)

    if not combined_df["timestamp"].is_monotonic_increasing:
        logger.error("合并后的数据时间戳不是单调递增的，可能存在问题")

    # 获取成功加载的因子列表
    loaded_factors = set()
    for col in combined_df.columns:
        if col != "timestamp" and col != "index":
            col_idx = col.split("_")[0]
            loaded_factors.add(col_idx)

    logger.info(
        f"成功加载 {len(factors_to_use)}个表达式，共 {len(loaded_factors)}/{len(factors_to_use)} 个因子, {len(combined_df)} 行数据"
    )
    # 如果表达式个数和因子个数不一致，日志记录哪个因子没有加载成功
    if len(loaded_factors) < len(factors_to_use):
        for expr in factors_to_use:
            idx = expression_mapping.get(expr, None)
            if str(idx) not in loaded_factors:
                logger.warning(f"表达式 {expr} 没有加载成功")

    return combined_df
