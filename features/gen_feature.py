import pandas as pd
import numpy as np
import re
from tqdm import tqdm
import os
import sys

# 将上层目录添加到模块搜索路径
sys.path.append("/home/yin/code/agent/factor_tree_server")
import config


def extract_inner_expression(expr):
    """提取表达式中的内部表达式"""
    # 检查表达式是否以 ts_zscore(..., 10000) 格式开头
    match = re.match(r"^ts_zscore\((.*),\s*10000\)$", expr)
    if match:
        return match.group(1)
    return expr


def generate_new_expressions(inner_expr, window):
    normalize_window = config.normalize_window
    """基于内部表达式和窗口生成5种新的表达式"""
    # 移动平均 (MA)
    ma_expr = f"ts_zscore(ts_mean({inner_expr}, {window}), {normalize_window})"
    # 标准差 (STD)
    std_expr = f"ts_zscore(ts_std({inner_expr}, {window}), {normalize_window})"
    # Z-Score
    zscore_expr = f"ts_zscore(ts_zscore({inner_expr}, {window}), {normalize_window})"
    # 动量/变化率 (MOM)
    mom_expr = f"ts_zscore(subtract(divide({inner_expr}, ts_delay({inner_expr}, {window})), #1), {normalize_window})"
    # 相对强度 (RS)
    rs_expr = f"ts_zscore(divide({inner_expr}, ts_mean({inner_expr}, {window})), {normalize_window})"

    return [ma_expr, std_expr, zscore_expr, mom_expr, rs_expr]


def main():
    # 读取原始因子数据
    file_path = "features/normalized_filtered_features.csv"
    output_path = "features/gen_normalized_features.csv"

    print(f"读取文件: {file_path}")
    factors_df = pd.read_csv(file_path)

    # 筛选出 delete 字段为 False 的因子
    filtered_factors = factors_df[factors_df["delete"] == False]
    print(f"找到 {len(filtered_factors)} 个有效因子")

    # 创建用于保存结果的列表
    gen_factors = []

    # 窗口参数
    windows = config.generate_feature_windows  # 默认窗口大小

    # 为每个因子生成新的表达式
    for _, factor in tqdm(
        filtered_factors.iterrows(), total=len(filtered_factors), desc="生成特征"
    ):
        # 添加原始因子
        # gen_factors.append(factor.to_dict())

        original_expr = factor["expression"]
        original_reason = (
            factor["reason"] if not pd.isna(factor["reason"]) else "无描述"
        )

        # 为每个窗口生成新表达式
        for window in windows:
            try:
                # 提取内部表达式
                inner_expr = extract_inner_expression(original_expr)

                # 生成新表达式
                new_expressions = generate_new_expressions(inner_expr, window)
                reasons = [
                    f"移动平均 (MA {window}) 基于 {original_reason}",
                    f"标准差 (STD {window}) 基于 {original_reason}",
                    f"Z-Score (ZSCORE {window}) 基于 {original_reason}",
                    f"动量变化率 (MOM {window}) 基于 {original_reason}",
                    f"相对强度 (RS {window}) 基于 {original_reason}",
                ]
                types = ["ma", "std", "zscore", "mom", "rs"]

                # 添加生成的新因子
                for i, new_expr in enumerate(new_expressions):
                    new_factor = factor.copy()
                    new_factor["expression"] = new_expr
                    new_factor["reason"] = reasons[i]
                    new_factor["type"] = types[i]  # 添加类型字段方便区分
                    gen_factors.append(new_factor)
            except Exception as e:
                print(f"处理因子时出错: {original_expr}, 错误: {e}")

    # 创建DataFrame并保存
    gen_factors_df = pd.DataFrame(gen_factors)

    # 保存生成的因子
    gen_factors_df.to_csv(output_path, index=False)

    print(f"生成的特征已保存到 {output_path}")
    print(f"原始因子数量: {len(filtered_factors)}")
    print(f"生成的总因子数量: {len(gen_factors)}")
    print(f"新增因子数量: {len(gen_factors) - len(filtered_factors)}")


if __name__ == "__main__":
    main()
