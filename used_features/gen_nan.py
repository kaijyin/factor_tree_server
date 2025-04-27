#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
为CSV文件添加nan_ratio列，放在top_sharpe后面
"""

import pandas as pd
import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def add_nan_ratio_column(input_file, output_file=None, default_value=0.0):
    """
    为CSV文件添加nan_ratio列，并放在top_sharpe后面

    参数:
        input_file: 输入CSV文件路径
        output_file: 输出CSV文件路径，如果为None，则覆盖输入文件
        default_value: nan_ratio列的默认值
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(input_file)

        # 找到top_sharpe列的索引
        columns = list(df.columns)
        if "top_sharpe" in columns:
            top_sharpe_idx = columns.index("top_sharpe")
        else:
            # 如果找不到top_sharpe列，假设它是第4列
            top_sharpe_idx = 3
            print(f"警告: 未找到'top_sharpe'列，假设它是第{top_sharpe_idx+1}列")

        # 在top_sharpe后面插入nan_ratio列
        columns.insert(top_sharpe_idx + 1, "nan_ratio")

        # 创建新的DataFrame
        new_df = pd.DataFrame(columns=columns)

        # 复制原始数据
        for col in df.columns:
            new_df[col] = df[col]

        # 添加nan_ratio列，默认值为default_value
        new_df["nan_ratio"] = default_value

        # 保存结果
        out_file = output_file if output_file else input_file
        new_df.to_csv(out_file, index=False)

        print(f"成功添加'nan_ratio'列并保存到 {out_file}")
        return True

    except Exception as e:
        print(f"处理文件时出错: {e}")
        return False


if __name__ == "__main__":

    success = add_nan_ratio_column(config.filtered_features_file_path)
