#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
删除因子表达式中的 # 字符
"""

import pandas as pd
import re
import os
import sys

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def remove_hash_from_expressions(input_file, output_file=None):
    """
    删除因子表达式中的 # 字符

    Args:
        input_file: 输入CSV文件路径
        output_file: 输出CSV文件路径，如果为None则覆盖原文件
    """
    # 设置默认输出文件
    if output_file is None:
        base_name, ext = os.path.splitext(input_file)
        output_file = f"{base_name}_processed{ext}"

    # 读取CSV文件
    print(f"正在读取文件: {input_file}")
    df = pd.read_csv(input_file)

    if "expression" not in df.columns:
        print("错误: 未找到'expression'列")
        return

    # 原始表达式数量
    original_count = len(df["expression"])
    print(f"共有 {original_count} 个因子表达式")

    # 应用替换
    df["expression"] = df["expression"].replace("#", "", regex=True)

    # 保存处理后的结果
    print(f"正在保存处理后的文件: {output_file}")
    df.to_csv(output_file, index=False)

    print(f"处理完成! 结果已保存到: {output_file}")
    return df


if __name__ == "__main__":

    remove_hash_from_expressions(
        config.normalized_features_file_path, config.normalized_features_file_path
    )
