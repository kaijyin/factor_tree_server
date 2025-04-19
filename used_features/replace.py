#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
处理特征表达式脚本
1. 读取CSV文件，使用factor_tree_py.FactorTree.parse_expression解析每个表达式
2. 用解析后的标准化表达式替换原expression列的内容
3. 删除parsed_expression列
4. 按expression列去重
5. 添加timestamp列，初始值为当前时间戳
"""

import os
import argparse
import pandas as pd
import logging
import factor_tree_py as ft
import time
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def standardize_expressions(input_csv, output_csv=None, backup=True):
    """
    读取CSV文件，用解析后的标准化表达式替换原表达式，删除parsed_expression列，
    并按expression列去重，添加timestamp列

    Args:
        input_csv: 输入CSV文件路径
        output_csv: 输出CSV文件路径，如果为None则覆盖输入文件
        backup: 是否创建备份文件

    Returns:
        处理后的DataFrame
    """
    if not os.path.exists(input_csv):
        logger.error(f"输入文件不存在: {input_csv}")
        return None

    logger.info(f"读取CSV文件: {input_csv}")
    df = pd.read_csv(input_csv)

    if "expression" not in df.columns:
        logger.error("CSV文件中缺少'expression'列")
        return None

    # 创建备份
    if backup:
        backup_file = f"{input_csv}.bak"
        try:
            df.to_csv(backup_file, index=False)
            logger.info(f"已创建原文件备份: {backup_file}")
        except Exception as e:
            logger.error(f"创建备份失败: {e}")
            return None

    # 记录原始表达式和解析表达式的区别
    changes = []

    # 遍历并解析所有表达式
    parse_errors = 0
    logger.info("开始处理表达式...")

    for idx, row in df.iterrows():
        if pd.isna(row["expression"]):
            continue

        try:
            # 获取原始表达式
            original_expr = row["expression"]

            # 如果已有parsed_expression列并且有值，使用它
            if "parsed_expression" in df.columns and pd.notna(row["parsed_expression"]):
                parsed = row["parsed_expression"]
            else:
                # 否则调用解析方法
                parsed = ft.FactorTree.parse_expression(original_expr)

            # 记录变化
            if parsed != original_expr:
                changes.append((original_expr, parsed))

            # 替换原始表达式
            df.at[idx, "expression"] = parsed

        except Exception as e:
            parse_errors += 1
            logger.warning(f"解析表达式失败: '{row['expression']}', 错误: {e}")

    # 删除parsed_expression列（如果存在）
    if "parsed_expression" in df.columns:
        df = df.drop(columns=["parsed_expression"])
        logger.info("已删除parsed_expression列")

    # 统计结果
    logger.info(f"处理完成: 共 {len(df)} 个表达式, {parse_errors} 个解析失败")
    logger.info(f"有 {len(changes)} 个表达式被标准化")

    # 显示变化详情（最多显示10个）
    for i, (orig, parsed) in enumerate(changes[:10]):
        logger.info(f"表达式 {i+1}: '{orig}' -> '{parsed}'")

    if len(changes) > 10:
        logger.info(f"... 以及另外 {len(changes) - 10} 个表达式被修改")

    # 按expression列去重，保留第一次出现的记录
    orig_count = len(df)
    df = df.drop_duplicates(subset=["expression"], keep="first")
    dup_count = orig_count - len(df)
    logger.info(f"去重后移除了 {dup_count} 个重复表达式，剩余 {len(df)} 条记录")

    # 添加时间戳列
    current_timestamp = int(time.time())
    formatted_time = datetime.fromtimestamp(current_timestamp).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    df["timestamp"] = formatted_time
    logger.info(f"添加了timestamp列，初始值为: {current_timestamp} ({formatted_time})")

    # 保存结果
    if output_csv is None:
        output_csv = input_csv

    df.to_csv(output_csv, index=False)
    logger.info(f"标准化结果已保存至: {output_csv}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="标准化CSV文件中的因子表达式，删除parsed_expression列，去重并添加时间戳"
    )
    parser.add_argument("input", help="输入CSV文件路径")
    parser.add_argument("-o", "--output", help="输出CSV文件路径，默认覆盖输入文件")
    parser.add_argument("--no-backup", action="store_true", help="不创建备份文件")

    args = parser.parse_args()

    standardize_expressions(args.input, args.output, not args.no_backup)


if __name__ == "__main__":
    main()
