import pandas as pd
from factor_helper import calculate_factors_corr
import config


def filter_corr_features(input_csv_path: str, correlation_threshold: float = 0.9):
    """
    读取因子表达式文件，调用 factor_helper.py 的接口计算因子相关性，并筛选出相关性强的因子。

    参数:
        input_csv_path: 输入的 CSV 文件路径，包含因子表达式。
        correlation_threshold: 相关性阈值，超过该值的因子视为相关性强。

    返回:
        to_remove: 需要剔除的因子列表。
    """
    # 读取 CSV 文件
    df = pd.read_csv(input_csv_path)
    expressions = df["expression"].tolist()
    symbols = config.symbols
    start_date = config.start_date
    end_date = config.end_date
    frequency = config.frequency

    # 调用 calculate_factors_corr 接口计算相关性
    correlation_results = calculate_factors_corr(
        symbols, expressions, start_date, end_date, frequency
    )

    if not correlation_results:
        print("未能计算出相关性矩阵，可能是数据不足。")
        return []

    # 提取相关性矩阵
    correlation_matrix = pd.DataFrame(
        {result["expression"]: result["correlation"] for result in correlation_results}
    )
    correlation_matrix = correlation_matrix.T  # 转置矩阵以对齐行列

    # 保存相关性矩阵到 CSV 文件
    correlation_matrix.to_csv("factor_correlation_matrix.csv", encoding="utf-8")
    print("相关性矩阵已保存到: factor_correlation_matrix.csv")

    # 找出相关性强的因子对
    to_remove = set()
    for i, expr_i in enumerate(expressions):
        for j, expr_j in enumerate(expressions):
            if i >= j:
                continue  # 只检查上三角矩阵
            if abs(correlation_matrix.loc[expr_i, expr_j]) > correlation_threshold:
                # 如果两个因子相关性强，剔除 IC 值较低的因子
                ic_i = df.loc[df["expression"] == expr_i, "ic"].values[0]
                ic_j = df.loc[df["expression"] == expr_j, "ic"].values[0]
                if ic_i < ic_j:
                    to_remove.add(expr_i)
                else:
                    to_remove.add(expr_j)

    # 打印需要剔除的因子
    print("需要剔除的因子:")
    for factor in to_remove:
        print(factor)

    return list(to_remove)


# 示例调用
if __name__ == "__main__":
    input_csv_path = "logs/filtered_features.csv"  # 包含因子表达式的 CSV 文件
    correlation_threshold = 0.9  # 相关性阈值

    to_remove = filter_corr_features(input_csv_path, correlation_threshold)
    print("最终需要剔除的因子:", to_remove)
