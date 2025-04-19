#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
转换特征表达式脚本
读取CSV文件，通过factor_tree_py.FactorTree.parse_expression方法解析表达式
将解析结果添加到新列parsed_expression中
"""

import os
import argparse
import pandas as pd
import logging
import sys  # 用于简单进度显示
import factor_tree_py as ft

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def parse_expressions(input_csv, output_csv=None, overwrite=False):
    """
    解析CSV文件中的因子表达式

    Args:
        input_csv: 输入CSV文件路径
        output_csv: 输出CSV文件路径，如果为None则覆盖输入文件
        overwrite: 是否覆盖已存在的parsed_expression列

    Returns:
        解析后的DataFrame
    """
    if not os.path.exists(input_csv):
        logger.error(f"输入文件不存在: {input_csv}")
        return None

    logger.info(f"读取CSV文件: {input_csv}")
    df = pd.read_csv(input_csv)

    if "expression" not in df.columns:
        logger.error("CSV文件中缺少'expression'列")
        return None

    # 如果已经存在parsed_expression列且不覆盖
    if "parsed_expression" in df.columns and not overwrite:
        logger.info("CSV文件中已存在'parsed_expression'列，使用--overwrite参数覆盖")
        return df

    # 初始化parsed_expression列为None
    df["parsed_expression"] = None

    # 遍历并解析所有表达式
    parse_errors = 0
    logger.info("开始解析表达式...")

    total = len(df)
    for idx, row in df.iterrows():
        # 简单进度显示
        if idx % 10 == 0 or idx == total - 1:
            sys.stdout.write(f"\r处理中: {idx+1}/{total} ({(idx+1)/total*100:.1f}%)")
            sys.stdout.flush()

        if pd.isna(row["expression"]):
            continue

        try:
            # 调用factor_tree_py的parse_expression方法解析表达式
            parsed = ft.FactorTree.parse_expression(row["expression"])
            df.at[idx, "parsed_expression"] = parsed

            # 检查解析前后是否一致
            if parsed != row["expression"]:
                logger.debug(f"表达式解析变更: '{row['expression']}' -> '{parsed}'")
        except Exception as e:
            parse_errors += 1
            logger.warning(f"解析表达式失败: '{row['expression']}', 错误: {e}")

    sys.stdout.write("\n")  # 完成后换行

    # 统计结果
    parsed_count = df["parsed_expression"].notna().sum()
    logger.info(
        f"解析完成: 共 {len(df)} 个表达式, {parsed_count} 个成功, {parse_errors} 个失败"
    )

    # 保存结果
    if output_csv is None:
        output_csv = input_csv

    df.to_csv(output_csv, index=False)
    logger.info(f"解析结果已保存至: {output_csv}")

    return df


def main():
    parser = argparse.ArgumentParser(description="解析CSV文件中的因子表达式")
    parser.add_argument("input", help="输入CSV文件路径")
    parser.add_argument("-o", "--output", help="输出CSV文件路径，默认覆盖输入文件")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="覆盖已存在的parsed_expression列",
    )

    args = parser.parse_args()

    parse_expressions(args.input, args.output, args.overwrite)


if __name__ == "__main__":
    main()
