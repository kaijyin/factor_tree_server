"""
测试 feature_bt_cs.py 中两种因子计算方式的一致性

对比：
1. evaluate_cs_factor_for_interval: 逐个symbol计算（时序方式）
2. evaluate_cs_factor_for_interval_upgrade: 截面计算（所有symbol一起）
"""

import os
import sys
import logging
import numpy as np
import pandas as pd

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from feature_bt_cs import (
    evaluate_cs_factor_for_interval,
    evaluate_cs_factor_for_interval_upgrade,
)
from util.factor_helper import parse_expression
from util.helper import load_symbols_with_listing_date

logger = logging.getLogger(__name__)


def compare_results(
    result_ts: dict,
    result_cs: dict,
    tolerance: float = 1e-6,
) -> dict:
    """
    比较两种计算方式的结果

    参数:
        result_ts: 时序方式的结果
        result_cs: 截面方式的结果
        tolerance: 允许的误差范围

    返回:
        dict: 比较结果
    """
    comparison = {}

    metrics = [
        "ic_values",
        "rankic_values",
        "long_short_returns",
        "long_top_returns",
        "short_bottom_returns",
    ]

    for metric in metrics:
        ts_values = result_ts[metric].values
        cs_values = result_cs[metric].values

        # 确保长度一致
        if len(ts_values) != len(cs_values):
            logger.error(
                f"{metric}: 长度不一致 - "
                f"时序方式长度={len(ts_values)}, "
                f"截面方式长度={len(cs_values)}"
            )
            comparison[metric] = {
                "match": False,
                "reason": "长度不一致",
            }
            continue

        # 计算差异（考虑 NaN）
        diff = np.abs(ts_values - cs_values)
        valid_mask = ~(np.isnan(ts_values) | np.isnan(cs_values))

        if valid_mask.sum() == 0:
            logger.warning(f"{metric}: 所有值都是 NaN")
            comparison[metric] = {
                "match": True,
                "reason": "所有值都是 NaN",
                "max_diff": 0.0,
                "mean_diff": 0.0,
                "valid_count": 0,
            }
            continue

        max_diff = np.max(diff[valid_mask])
        mean_diff = np.mean(diff[valid_mask])

        match = max_diff < tolerance

        comparison[metric] = {
            "match": match,
            "max_diff": max_diff,
            "mean_diff": mean_diff,
            "valid_count": valid_mask.sum(),
        }

        if not match:
            logger.error(
                f"{metric}: 数值不匹配 - "
                f"最大差异={max_diff:.10f}, "
                f"平均差异={mean_diff:.10f}"
            )
        else:
            logger.info(
                f"{metric}: 数值匹配 ✓ - "
                f"最大差异={max_diff:.10f}, "
                f"平均差异={mean_diff:.10f}"
            )

    # 检查是否所有指标都匹配
    all_match = all(comp["match"] for comp in comparison.values())

    return {
        "all_match": all_match,
        "comparison": comparison,
    }


def test_evaluate_cs_factor(
    expression: str,
    month: str,
    frequency: str,
    ret_frequency: str,
    symbols_file_path: str,
    delay_month: int = 0,
    tolerance: float = 1e-6,
) -> dict:
    """
    测试两种计算方式的结果是否一致

    参数:
        expression: 因子表达式
        month: 月份
        frequency: 时间频率
        ret_frequency: 收益频率
        symbols_file_path: symbols.csv 文件路径
        delay_month: 上市延迟月数
        tolerance: 允许的误差范围

    返回:
        dict: 测试结果
    """
    logger.info(f"{'='*80}")
    logger.info(f"开始测试因子计算一致性")
    logger.info(f"表达式: {expression}")
    logger.info(f"月份: {month}")
    logger.info(f"频率: {frequency}")
    logger.info(f"收益频率: {ret_frequency}")
    logger.info(f"{'='*80}")

    # 解析表达式
    parse_result = parse_expression(expression)
    if parse_result["parse_expression"] == "":
        raise ValueError(f"表达式解析失败: {parse_result['error']}")

    parsed_expression = parse_result["parse_expression"]
    input_columns = parse_result["input_columns"]

    logger.info(f"解析后的表达式: {parsed_expression}")
    logger.info(f"需要的输入列: {input_columns}")

    # 加载symbols
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

    # 1. 使用时序方式计算
    logger.info("\n" + "=" * 80)
    logger.info("方式1: 时序方式（逐个symbol计算）")
    logger.info("=" * 80)

    result_ts = evaluate_cs_factor_for_interval(
        symbols_df=symbols_df,
        expression=parsed_expression,
        input_columns=input_columns,
        month=month,
        ret_frequency=ret_frequency,
        frequency=frequency,
        delay_month=delay_month,
    )

    logger.info(f"时序方式计算完成")
    logger.info(f"IC 均值: {np.nanmean(result_ts['ic_values']):.6f}")
    logger.info(f"RankIC 均值: {np.nanmean(result_ts['rankic_values']):.6f}")
    logger.info(f"多空收益均值: {np.nanmean(result_ts['long_short_returns']):.6f}")

    # 2. 使用截面方式计算
    logger.info("\n" + "=" * 80)
    logger.info("方式2: 截面方式（所有symbol一起计算）")
    logger.info("=" * 80)

    result_cs = evaluate_cs_factor_for_interval_upgrade(
        symbols_df=symbols_df,
        expression=parsed_expression,
        input_columns=input_columns,
        month=month,
        ret_frequency=ret_frequency,
        frequency=frequency,
        delay_month=delay_month,
    )

    logger.info(f"截面方式计算完成")
    logger.info(f"IC 均值: {np.nanmean(result_cs['ic_values']):.6f}")
    logger.info(f"RankIC 均值: {np.nanmean(result_cs['rankic_values']):.6f}")
    logger.info(f"多空收益均值: {np.nanmean(result_cs['long_short_returns']):.6f}")

    # 3. 比较结果
    logger.info("\n" + "=" * 80)
    logger.info("比较两种方式的结果")
    logger.info("=" * 80)

    comparison_result = compare_results(result_ts, result_cs, tolerance)

    # 输出测试结果
    logger.info(f"\n{'='*80}")
    if comparison_result["all_match"]:
        logger.info("✓ 所有指标的计算结果一致！")
    else:
        logger.error("✗ 部分指标的计算结果不一致！")
    logger.info(f"{'='*80}")

    return {
        "success": comparison_result["all_match"],
        "message": (
            "计算结果一致" if comparison_result["all_match"] else "计算结果存在差异"
        ),
        "result_ts": result_ts,
        "result_cs": result_cs,
        "comparison": comparison_result["comparison"],
    }


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试参数
    test_expression = config.expression
    test_month = config.end_month
    test_frequency = config.frequency
    test_ret_frequency = config.ret_frequency
    test_symbols_file = config.symbols_file_path

    logger.info("\n" + "=" * 80)
    logger.info("测试 feature_bt_cs 中两种计算方式的一致性")
    logger.info("=" * 80 + "\n")

    result = test_evaluate_cs_factor(
        expression=test_expression,
        month=test_month,
        frequency=test_frequency,
        ret_frequency=test_ret_frequency,
        symbols_file_path=test_symbols_file,
        delay_month=3,  # 使用默认的上市延迟月数
        tolerance=1e-6,  # 允许的误差范围
    )

    if result["success"]:
        logger.info(f"\n✓ {result['message']}")
    else:
        logger.error(f"\n✗ {result['message']}")

        # 显示详细的不匹配信息
        logger.error("\n详细差异:")
        for metric, comp in result["comparison"].items():
            if not comp["match"]:
                logger.error(
                    f"  {metric}: "
                    f"max_diff={comp.get('max_diff', 'N/A'):.10f}, "
                    f"mean_diff={comp.get('mean_diff', 'N/A'):.10f}"
                )
