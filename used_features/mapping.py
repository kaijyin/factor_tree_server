#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
更新因子表达式映射脚本
读取features.csv中的expression和parsed_expression对应关系
将mapping.json文件中的key由原始expression替换为parsed_expression
"""

import os
import json
import pandas as pd
import logging
import argparse
import sys

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{config.logdir}/update_mapping.log"),
    ],
)
logger = logging.getLogger(__name__)


def update_mapping(csv_file, mapping_file, output_file=None, backup=True):
    """
    将mapping.json文件中的key由原始expression替换为parsed_expression

    Args:
        csv_file: 包含expression和parsed_expression的CSV文件
        mapping_file: 原始表达式映射JSON文件
        output_file: 输出文件路径，默认覆盖原文件
        backup: 是否备份原文件

    Returns:
        bool: 操作是否成功
    """
    # 检查输入文件是否存在
    if not os.path.exists(csv_file):
        logger.error(f"CSV文件不存在: {csv_file}")
        return False

    if not os.path.exists(mapping_file):
        logger.error(f"映射文件不存在: {mapping_file}")
        return False

    # 设置输出文件
    if output_file is None:
        output_file = mapping_file

    # 备份原文件
    if backup and output_file == mapping_file:
        backup_file = f"{mapping_file}.bak"
        try:
            with open(mapping_file, "r", encoding="utf-8") as src:
                with open(backup_file, "w", encoding="utf-8") as dst:
                    dst.write(src.read())
            logger.info(f"原映射文件已备份到: {backup_file}")
        except Exception as e:
            logger.error(f"备份文件失败: {e}")
            return False

    try:
        # 读取CSV文件获取表达式映射关系
        logger.info(f"读取CSV文件: {csv_file}")
        df = pd.read_csv(csv_file)

        if "expression" not in df.columns or "parsed_expression" not in df.columns:
            logger.error("CSV文件缺少必要的'expression'或'parsed_expression'列")
            return False

        # 创建表达式到解析表达式的映射字典
        expr_to_parsed = {}
        for _, row in df.iterrows():
            if pd.notna(row["expression"]) and pd.notna(row["parsed_expression"]):
                expr_to_parsed[row["expression"]] = row["parsed_expression"]

        logger.info(f"从CSV文件中获取了 {len(expr_to_parsed)} 个表达式映射")

        # 读取原始表达式映射
        logger.info(f"读取原始映射文件: {mapping_file}")
        with open(mapping_file, "r", encoding="utf-8") as f:
            expression_mapping = json.load(f)

        # 创建新的映射
        new_mapping = {}
        unchanged = 0
        changed = 0
        missing = 0

        for expr, idx in expression_mapping.items():
            if expr in expr_to_parsed:
                parsed_expr = expr_to_parsed[expr]
                if expr != parsed_expr:
                    logger.debug(f"表达式替换: '{expr}' -> '{parsed_expr}'")
                    new_mapping[parsed_expr] = idx
                    changed += 1
                else:
                    new_mapping[expr] = idx
                    unchanged += 1
            else:
                logger.warning(f"在CSV中找不到表达式的解析版本: {expr}")
                # 保留原始表达式
                new_mapping[expr] = idx
                missing += 1

        # 保存新的映射
        logger.info(f"写入新映射文件: {output_file}")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(new_mapping, f, ensure_ascii=False, indent=4)

        logger.info(f"映射文件更新完成:")
        logger.info(f"  - 替换表达式: {changed} 个")
        logger.info(f"  - 保持不变: {unchanged} 个")
        logger.info(f"  - 在CSV中未找到对应: {missing} 个")

        return True

    except Exception as e:
        logger.error(f"更新映射文件时发生错误: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="更新表达式映射文件中的key")
    parser.add_argument(
        "--csv",
        default=f"{config.repositorydir}/features/filtered_features.csv",
        help="包含expression和parsed_expression的CSV文件",
    )
    parser.add_argument(
        "--mapping",
        default=os.path.join(config.datadir, "future/kline", "expression_mapping.json"),
        help="原始表达式映射JSON文件",
    )
    parser.add_argument("--output", help="输出文件路径，默认覆盖原文件")
    parser.add_argument("--no-backup", default=False, help="不创建原文件备份")

    args = parser.parse_args()

    update_mapping(
        csv_file=args.csv,
        mapping_file=args.mapping,
        output_file=args.output,
        backup=not args.no_backup,
    )


if __name__ == "__main__":
    main()
