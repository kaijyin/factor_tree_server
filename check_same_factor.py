#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
check_factor_same.py - 检查两个因子表达式的计算结果是否一致
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import logging
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from load_data.factor_loader import load_factor_mapping, get_factor_data_by_month

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/check_factor_same.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def check_factors_same(
    expr1: str,
    expr2: str,
    symbols: list,
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
    tolerance: float = 1e-10,
    max_diff_to_show: int = 20,
    output_dir: str = None,
):
    """
    检查两个因子表达式的计算结果是否一致

    Args:
        expr1: 第一个因子表达式
        expr2: 第二个因子表达式
        symbols: 交易品种列表
        start_month: 开始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        frequency: 数据频率 (如 "1m")
        data_format: 数据格式 ("parquet" 或 "csv")
        tolerance: 判断两个数值相等的容差
        max_diff_to_show: 最多显示的不一致数据点数量
        output_dir: 输出目录，用于保存分析结果和图表

    Returns:
        dict: 包含比较结果的字典
    """
    logger.info(f"开始比较因子表达式:")
    logger.info(f"表达式1: {expr1}")
    logger.info(f"表达式2: {expr2}")

    # 加载表达式映射
    expression_mapping = load_factor_mapping()
    if not expression_mapping:
        logger.error(f"加载表达式映射失败")
        return None

    # 检查表达式是否存在
    if expr1 not in expression_mapping:
        logger.error(f"表达式1 '{expr1}' 不在映射文件中")
        return None
    if expr2 not in expression_mapping:
        logger.error(f"表达式2 '{expr2}' 不在映射文件中")
        return None

    factor_id1 = expression_mapping[expr1]
    factor_id2 = expression_mapping[expr2]
    logger.info(f"表达式1对应的因子ID: {factor_id1}")
    logger.info(f"表达式2对应的因子ID: {factor_id2}")

    # 加载因子数据
    try:
        logger.info("正在加载因子1数据...")
        df1 = get_factor_data_by_month(
            [expr1], symbols, start_month, end_month, frequency, data_format
        )

        logger.info("正在加载因子2数据...")
        df2 = get_factor_data_by_month(
            [expr2], symbols, start_month, end_month, frequency, data_format
        )
    except Exception as e:
        logger.error(f"加载因子数据失败: {e}")
        return None

    # 确保两个DataFrame有相同的索引
    common_index = df1.index.intersection(df2.index)
    if len(common_index) < len(df1) or len(common_index) < len(df2):
        logger.warning(
            f"两个因子的时间戳不完全匹配，只比较共同的 {len(common_index)} 个时间点"
        )

    df1 = df1.loc[common_index]
    df2 = df2.loc[common_index]

    # 获取因子列名前缀
    prefix1 = str(factor_id1) + "_"
    prefix2 = str(factor_id2) + "_"

    # 结果统计
    results = {
        "total_points": 0,
        "different_points": 0,
        "max_diff": 0.0,
        "avg_diff": 0.0,
        "differences": [],
        "same_ratio": 0.0,
    }

    total_diff = 0.0
    total_points = 0
    different_points = 0

    # 对每个交易品种进行比较
    for symbol in symbols:
        symbol_col = symbol.lower().replace("/", "_")
        col1 = f"{prefix1}{symbol_col}"
        col2 = f"{prefix2}{symbol_col}"

        if col1 not in df1.columns or col2 not in df2.columns:
            logger.warning(f"跳过品种 {symbol}，因为列 {col1} 或 {col2} 不存在")
            continue

        # 计算差异
        diff = np.abs(df1[col1].values - df2[col2].values)
        total_diff += np.sum(diff)

        # 找出不相等的点
        mask = diff > tolerance
        symbol_different_points = np.sum(mask)
        different_points += symbol_different_points
        total_points += len(diff)

        if symbol_different_points > 0:
            diff_timestamps = df1.index[mask].tolist()
            diff_values1 = df1.loc[mask, col1].tolist()
            diff_values2 = df2.loc[mask, col2].tolist()
            diff_amounts = diff[mask].tolist()

            # 记录不一致的点（按差异大小降序）
            sorted_indices = np.argsort(diff_amounts)[::-1]
            for i in sorted_indices[:max_diff_to_show]:
                results["differences"].append(
                    {
                        "symbol": symbol,
                        "timestamp": diff_timestamps[i],
                        "value1": diff_values1[i],
                        "value2": diff_values2[i],
                        "abs_diff": diff_amounts[i],
                        "rel_diff": diff_amounts[i] / (abs(diff_values1[i]) + 1e-10),
                    }
                )

    # 计算统计结果
    results["total_points"] = total_points
    results["different_points"] = different_points
    results["same_ratio"] = (
        1 - different_points / total_points if total_points > 0 else 1.0
    )
    results["max_diff"] = (
        max([item["abs_diff"] for item in results["differences"]])
        if results["differences"]
        else 0
    )
    results["avg_diff"] = total_diff / total_points if total_points > 0 else 0

    # 按差异大小排序
    results["differences"].sort(key=lambda x: x["abs_diff"], reverse=True)

    # 生成报告
    logger.info(f"比较完成!")
    logger.info(f"总数据点数: {results['total_points']}")
    logger.info(
        f"不一致的数据点数: {results['different_points']} ({(1-results['same_ratio'])*100:.6f}%)"
    )
    logger.info(f"最大绝对差异: {results['max_diff']}")
    logger.info(f"平均绝对差异: {results['avg_diff']}")

    if results["different_points"] > 0:
        logger.info("最大差异的数据点样例:")
        for i, diff in enumerate(
            results["differences"][: min(5, len(results["differences"]))]
        ):
            logger.info(
                f"  {i+1}. 品种: {diff['symbol']}, 时间: {diff['timestamp']}, "
                f"值1: {diff['value1']}, 值2: {diff['value2']}, "
                f"绝对差异: {diff['abs_diff']}, 相对差异: {diff['rel_diff']:.6f}"
            )
    else:
        logger.info("所有数据点都一致!")

    # 如果指定了输出目录，保存分析结果
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 绘制差异分布图
        if results["differences"]:
            plt.figure(figsize=(12, 8))

            # 绝对差异直方图
            plt.subplot(211)
            abs_diffs = [diff["abs_diff"] for diff in results["differences"]]
            plt.hist(abs_diffs, bins=50, alpha=0.7)
            plt.title(
                f"绝对差异分布 (最大: {results['max_diff']:.6e}, 平均: {results['avg_diff']:.6e})"
            )
            plt.xlabel("绝对差异")
            plt.ylabel("频率")
            plt.grid(True, alpha=0.3)

            # 相对差异直方图
            plt.subplot(212)
            rel_diffs = [diff["rel_diff"] for diff in results["differences"]]
            plt.hist(rel_diffs, bins=50, alpha=0.7)
            plt.title(f"相对差异分布 (最大: {max(rel_diffs):.6f})")
            plt.xlabel("相对差异")
            plt.ylabel("频率")
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(
                os.path.join(output_dir, f"factor_comparison_hist_{timestamp}.png"),
                dpi=300,
            )

            # 绘制时间序列差异图 (选择差异最大的品种)
            if len(results["differences"]) > 0:
                most_diff_symbol = max(
                    set(item["symbol"] for item in results["differences"]),
                    key=lambda s: sum(
                        item["abs_diff"]
                        for item in results["differences"]
                        if item["symbol"] == s
                    ),
                )

                symbol_col = most_diff_symbol.lower().replace("/", "_")
                col1 = f"{prefix1}{symbol_col}"
                col2 = f"{prefix2}{symbol_col}"

                plt.figure(figsize=(14, 10))

                # 因子值时间序列
                plt.subplot(211)
                plt.plot(df1.index, df1[col1], "b-", alpha=0.7, label=f"因子1")
                plt.plot(df2.index, df2[col2], "r--", alpha=0.7, label=f"因子2")
                plt.title(f"因子值对比 - {most_diff_symbol}")
                plt.xlabel("时间")
                plt.ylabel("因子值")
                plt.legend()
                plt.grid(True, alpha=0.3)

                # 差异时间序列
                plt.subplot(212)
                diff = np.abs(df1[col1] - df2[col2])
                plt.plot(df1.index, diff, "g-")
                plt.title(f"绝对差异 - {most_diff_symbol}")
                plt.xlabel("时间")
                plt.ylabel("绝对差异")
                plt.yscale("log")  # 使用对数尺度更好地显示差异
                plt.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(
                    os.path.join(output_dir, f"factor_comparison_ts_{timestamp}.png"),
                    dpi=300,
                )

        logger.info(f"分析结果已保存到目录: {output_dir}")

    return results


def main():
    """主函数"""
    exp1 = "ts_zscore(divide(ts_rs(ts_ret(@close,30),89),add(ts_wave(@close,89),0.001)),10000)"
    exp2 = "ts_zscore(divide(ts_rs(ts_ret(@close,30),89),add(ts_wave(@close,89),#0.001)),10000)"
    # 运行比较
    results = check_factors_same(
        expr1=exp1,
        expr2=exp2,
        symbols=config.symbols,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency=config.frequency,
        data_format=config.data_format,
        tolerance=1e-10,
        output_dir=config.logdir,
    )

    if results is None:
        logger.error("因子比较失败")
        sys.exit(1)

    # 返回一致性程度
    if results["same_ratio"] == 1.0:
        logger.info("两个因子表达式的计算结果完全一致")
        sys.exit(0)
    else:
        logger.info(
            f"两个因子表达式的计算结果不完全一致，一致率: {results['same_ratio']*100:.6f}%"
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
