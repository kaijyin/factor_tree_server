import pandas as pd
import numpy as np


def calculate_factor_correlation(
    input_csv_path: str,
    factor_values_path: str,
    correlation_csv_path: str,
    correlation_threshold: float = 0.9,
):
    """
    计算每个因子表达式的因子值之间的相关性，并保存相关性矩阵。

    参数:
        input_csv_path: 输入的 CSV 文件路径，包含因子表达式。
        factor_values_path: 因子值矩阵的文件路径，形状为 [因子数, 时间序列长度]。
        correlation_csv_path: 输出的相关性矩阵 CSV 文件路径。
        correlation_threshold: 相关性阈值，超过该值的因子视为相关性强。

    返回:
        to_remove: 需要剔除的因子列表。
    """
    # 读取因子表达式数据
    df = pd.read_csv(input_csv_path)
    expressions = df["expression"]

    # 读取因子值矩阵
    factor_values = pd.read_csv(
        factor_values_path, index_col=0
    ).values  # 假设行为因子，列为时间序列

    # 检查因子值矩阵的形状是否与表达式数量一致
    if factor_values.shape[0] != len(expressions):
        raise ValueError("因子值矩阵的行数与表达式数量不一致！")

    # 计算因子之间的相关性矩阵
    correlation_matrix = np.corrcoef(factor_values)

    # 保存相关性矩阵到 CSV 文件
    correlation_df = pd.DataFrame(
        correlation_matrix, index=expressions, columns=expressions
    )
    correlation_df.to_csv(correlation_csv_path, encoding="utf-8")
    print(f"相关性矩阵已保存到: {correlation_csv_path}")

    # 找出相关性强的因子对
    to_remove = set()
    for i in range(len(expressions)):
        for j in range(i + 1, len(expressions)):
            if abs(correlation_matrix[i, j]) > correlation_threshold:
                # 如果两个因子相关性强，剔除 IC 值较低的因子
                ic_i = df.loc[i, "ic"]
                ic_j = df.loc[j, "ic"]
                if ic_i < ic_j:
                    to_remove.add(expressions[i])
                else:
                    to_remove.add(expressions[j])

    # 打印需要剔除的因子
    print("需要剔除的因子:")
    for factor in to_remove:
        print(factor)

    return to_remove


# 示例调用
input_csv_path = "filtered_features.csv"  # 包含因子表达式的 CSV 文件
factor_values_path = "factor_values.csv"  # 因子值矩阵文件
correlation_csv_path = "factor_correlation_matrix.csv"  # 输出相关性矩阵文件
to_remove = calculate_factor_correlation(
    input_csv_path, factor_values_path, correlation_csv_path
)
