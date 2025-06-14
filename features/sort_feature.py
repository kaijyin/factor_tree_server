#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
重排CSV文件列顺序
将features.csv和filtered_features.csv的列重排为指定顺序
"""

import pandas as pd
import numpy as np
import os
import argparse
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def reorder_csv_columns(file_path, backup=False):
    """
    重新排序CSV文件的列

    Args:
        file_path: CSV文件路径
        backup: 是否创建备份

    Returns:
        bool: 操作是否成功
    """
    try:
        # 读取CSV文件
        logger.info(f"读取CSV文件: {file_path}")
        df = pd.read_csv(file_path)

        # 检查所有需要的列是否存在
        required_columns = [
            "expression",
            "ic",
            "ir",
            "bot_sharpe",
            "top_sharpe",
            "reason",
            "start_date",
            "end_date",
            "frequency",
            "ret_frequency",
            "interval_days",
            "timestamp",
            "delete",
        ]

        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logger.error(f"文件缺少以下列: {', '.join(missing_columns)}")
            return False

        # 重新排序列
        new_column_order = [
            "ic",
            "ir",
            "bot_sharpe",
            "top_sharpe",
            "nan_ratio",
            "delete",
            "expression",
            "reason",
            "start_date",
            "end_date",
            "frequency",
            "ret_frequency",
            "interval_days",
            "timestamp",
        ]

        # 重新排序
        df = df[new_column_order]

        # 确保ic列是数值类型
        df["ic"] = pd.to_numeric(df["ic"], errors="coerce")

        # # 按ic绝对值排序（降序）
        # df = df.sort_values(by="ic", key=lambda x: x.abs(), ascending=False)
        # logger.info(f"已按ic绝对值降序排序数据")

        # 按bot_sharpe或top_sharpe绝对值的最大值降序排序
        # 先计算每行的最大绝对值
        # df["max_abs_sharpe"] = df[["bot_sharpe", "top_sharpe"]].abs().max(axis=1)
        # # 按最大绝对值排序
        # df = df.sort_values(by="max_abs_sharpe", ascending=False)

        # # 删除临时列
        # df = df.drop(columns=["max_abs_sharpe"])
        # logger.info(f"已按bot_sharpe或top_sharpe绝对值的最大值降序排序数据")
        float_cols = ["ic", "ir", "bot_sharpe", "top_sharpe", "nan_ratio"]

        df["abs_ic"] = df["ic"].abs()
        # 按ic绝对值排序
        df = df.sort_values(by="abs_ic", ascending=False)
        # 删除临时列
        df = df.drop(columns=["abs_ic"])
        logger.info(f"已按ic绝对值降序排序数据")

        df["delete"] = False
        # 把sharpe小于0.5的行的delete列置为True
        df.loc[
            (df["bot_sharpe"].abs() < 0.70) & (df["top_sharpe"].abs() < 0.70),
            "delete",
        ] = True

        df.loc[
            (df["ic"].abs() < 0.01) | (df["ir"].abs() < 1.0) | (df["nan_ratio"] > 0.5),
            "delete",
        ] = True

        # 格式化浮点数列
        # for col in float_cols:
        #     if col in df.columns:
        #         # 先保证是数值类型
        #         df[col] = pd.to_numeric(df[col], errors="coerce")
        #         # 格式化为字符串，保留4位小数，不足补0
        #         df[col] = df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else x)

        logger.info(f"所有浮点数已格式化为四位小数")

        # 保存文件
        df.to_csv(file_path, index=False)
        logger.info(f"已重新排序并保存文件: {file_path}")

        return True

    except Exception as e:
        logger.error(f"处理文件 {file_path} 时出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="重排CSV文件列顺序")
    parser.add_argument("files", nargs="+", help="要处理的CSV文件路径")

    args = parser.parse_args()

    success_count = 0

    for file_path in args.files:
        if reorder_csv_columns(file_path):
            success_count += 1

    logger.info(f"处理完成: {success_count}/{len(args.files)} 个文件成功")


if __name__ == "__main__":
    main()
