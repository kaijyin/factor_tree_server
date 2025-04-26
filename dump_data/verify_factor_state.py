#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
状态文件一致性测试脚本 - 使用factor_tree_py正确的API
比较使用状态文件和不使用状态文件计算的因子结果是否一致
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import List, Dict
import factor_tree_py as ft
from tqdm import tqdm

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 导入K线加载函数
from load_data.kline_loader import get_kline

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_factor_state_consistency(
    expression: str,
    symbols: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
):
    """
    测试因子状态文件的一致性

    参数:
        expression: 因子表达式
        symbols: 交易品种列表
        start_date: 开始日期 (YYYYMMDD)
        end_date: 结束日期 (YYYYMMDD)
        frequency: 频率，如 "1m"
    """
    mapping_file = os.path.join(
        config.datadir, "future/kline", "expression_mapping.json"
    )
    if os.path.exists(mapping_file):
        with open(mapping_file, "r", encoding="utf-8") as f:
            expression_mapping = json.load(f)
    else:
        expression_mapping = {}
    if expression not in expression_mapping:
        logger.error(f"表达式 {expression} 不在映射文件中")
        return
    factor_idx = expression_mapping[expression]

    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    logger.info(f"测试因子 {factor_idx}: {expression}")
    logger.info(f"日期范围: {start_date} 至 {end_date}, 共 {len(date_range)} 天")

    # 创建结果存储结构
    results_with_state = {}  # 使用状态文件的结果
    results_continuous = {}  # 不使用状态文件的结果

    # 加载所有日期的K线数据
    all_klines = {}
    for day in tqdm(date_range, desc="加载K线数据"):
        day_klines = {}
        for symbol in symbols:
            df = get_kline(symbol, day, day, frequency)
            if not df.empty:
                df = df.reset_index()
                # 给每个symbol的数据添加标识
                df["symbol"] = symbol
                if symbol not in day_klines:
                    day_klines[symbol] = []
                day_klines[symbol].append(df)

        # 合并每个symbol的日K线数据
        for symbol, dfs in day_klines.items():
            if dfs:
                combined = pd.concat(dfs).sort_values("timestamp")
                if day not in all_klines:
                    all_klines[day] = {}
                all_klines[day][symbol] = combined

    # 方法1: 使用状态文件，按日期顺序处理
    logger.info("开始使用状态文件的计算过程...")

    stock_count = len(symbols)

    base_dir = os.path.join(config.datadir, "future/kline")

    for day_idx, day in enumerate(tqdm(date_range, desc="按日期计算(使用状态)")):
        # 加载前一天的状态
        prev_date = (datetime.strptime(day, "%Y%m%d") - timedelta(days=1)).strftime(
            "%Y%m%d"
        )
        state_file = os.path.join(
            base_dir, prev_date, frequency, f"factor_{factor_idx}.state"
        )

        factor_tree_state = ft.FactorTree(ft.InitArgs(stock_count))
        factor_tree_state.create_tree(expression)

        if os.path.exists(state_file):
            logger.info(f"加载状态文件: {state_file}")
            factor_tree_state.load_checkpoint(state_file)

        # 处理当天数据
        if day in all_klines:
            # 获取所有时间点
            all_timestamps = set()
            for symbol in symbols:
                if symbol in all_klines[day]:
                    all_timestamps.update(all_klines[day][symbol]["timestamp"].values)

            # 按时间点处理
            for timestamp in sorted(all_timestamps):
                # 准备该时间点所有symbol的数据
                batch_data = {
                    "open": np.zeros(stock_count),
                    "high": np.zeros(stock_count),
                    "low": np.zeros(stock_count),
                    "close": np.zeros(stock_count),
                    "volume": np.zeros(stock_count),
                }

                for i, symbol in enumerate(symbols):
                    if symbol in all_klines[day]:
                        df = all_klines[day][symbol]
                        row = df[df["timestamp"] == timestamp]
                        if not row.empty:
                            batch_data["open"][i] = row["open"].values[0]
                            batch_data["high"][i] = row["high"].values[0]
                            batch_data["low"][i] = row["low"].values[0]
                            batch_data["close"][i] = row["close"].values[0]
                            batch_data["volume"][i] = row["volume"].values[0]

                # 计算因子值
                factor_values = factor_tree_state.update(batch_data)

                # 保存结果
                if timestamp not in results_with_state:
                    results_with_state[timestamp] = {}
                for i, symbol in enumerate(symbols):
                    results_with_state[timestamp][symbol] = factor_values[i]

    # 方法2: 不使用状态文件，连续处理所有数据
    logger.info("开始不使用状态文件的连续计算过程...")

    factor_tree_continuous = ft.FactorTree(ft.InitArgs(stock_count))
    factor_tree_continuous.create_tree(expression)

    prev_date = (datetime.strptime(start_date, "%Y%m%d") - timedelta(days=1)).strftime(
        "%Y%m%d"
    )
    state_file = os.path.join(
        base_dir, prev_date, frequency, f"factor_{factor_idx}.state"
    )

    if os.path.exists(state_file):
        logger.info(f"加载状态文件: {state_file}")
        factor_tree_state.load_checkpoint(state_file)

    # 按日期顺序处理所有数据
    for day in tqdm(date_range, desc="按日期处理(连续计算)"):
        if day in all_klines:
            # 获取所有时间点
            all_timestamps = set()
            for symbol in symbols:
                if symbol in all_klines[day]:
                    all_timestamps.update(all_klines[day][symbol]["timestamp"].values)

            # 按时间点处理
            for timestamp in sorted(all_timestamps):
                # 准备该时间点所有symbol的数据
                batch_data = {
                    "open": np.zeros(stock_count),
                    "high": np.zeros(stock_count),
                    "low": np.zeros(stock_count),
                    "close": np.zeros(stock_count),
                    "volume": np.zeros(stock_count),
                }

                # 计算因子值
                factor_values = factor_tree_continuous.update(batch_data)

                # 保存结果
                if timestamp not in results_continuous:
                    results_continuous[timestamp] = {}
                for i, symbol in enumerate(symbols):
                    results_continuous[timestamp][symbol] = factor_values[i]

    # 比较两种方法的计算结果
    logger.info("比较两种计算方法的结果...")

    # 获取两种方法共有的时间戳
    common_timestamps = set(results_with_state.keys()) & set(results_continuous.keys())

    for ts in common_timestamps:
        for symbol in symbols:
            if symbol in results_with_state[ts] and symbol in results_continuous[ts]:
                val1 = results_with_state[ts][symbol]
                val2 = results_continuous[ts][symbol]

                # 检查是否为数值
                if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                    if np.isnan(val1) and np.isnan(val2):
                        continue

                    # 计算相对差异
                    if abs(val1) > 1e-10 or abs(val2) > 1e-10:
                        rel_diff = abs(val1 - val2) / max(abs(val1), abs(val2))
                    else:
                        rel_diff = abs(val1 - val2)

                    # 记录显著差异
                    if rel_diff > 1e-10:
                        raise ValueError(
                            f"显著差异: 时间戳 {ts}, 品种 {symbol}, 使用状态 {val1}, 连续计算 {val2}"
                        )

    logger.info("所有测试通过！")


if __name__ == "__main__":

    # 运行测试
    test_factor_state_consistency(
        expression=config.expression,
        symbols=config.symbols,
        start_date=config.factor_start_date,
        end_date=config.factor_end_date,
        frequency=config.frequency,
    )
