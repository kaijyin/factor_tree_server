import pandas as pd
import os
from factor_helper import calculate_factors_corr
import config


def filter_corr_features(input_csv_path: str, correlation_threshold: float = 0.9):
    """
    读取因子表达式文件，调用 factor_helper.py 的接口计算因子相关性，
    如果相关性矩阵文件已存在，则直接读取矩阵并输出，否则重新计算。

    参数:
        input_csv_path: 输入的 CSV 文件路径，包含因子表达式。
        correlation_threshold: 相关性阈值，超过该值的因子视为相关性强。

    返回:
        to_remove: 需要剔除的因子列表。
    """
    # 相关性矩阵文件路径
    corr_matrix_path = "final_factor_correlation_matrix.csv"

    # 如果相关性矩阵文件已存在，直接读取
    if os.path.exists(corr_matrix_path):
        print(f"相关性矩阵文件已存在，直接读取: {corr_matrix_path}")
        final_corr_matrix = pd.read_csv(corr_matrix_path, index_col=0)
    else:
        # 读取 CSV 文件
        df = pd.read_csv(input_csv_path)
        expressions = df["expression"].tolist()
        symbols = config.symbols
        start_date = config.start_date
        end_date = config.end_date
        frequency = config.frequency
        base_path = os.path.join(config.datadir, "future/kline")  # 保存路径

        # 调用 calculate_factors_corr 接口计算相关性
        symbol_corr_matrices = calculate_factors_corr(
            symbols, expressions, start_date, end_date, frequency, base_path
        )

        if not symbol_corr_matrices:
            print("未能计算出相关性矩阵，可能是数据不足。")
            return []

        # 初始化最终相关性矩阵
        final_corr_matrix = pd.DataFrame(0, index=expressions, columns=expressions)

        # 遍历每个 symbol 的相关性矩阵，累加到最终矩阵
        valid_symbols = 0
        for symbol, corr_matrix in symbol_corr_matrices.items():
            if not corr_matrix.empty:
                final_corr_matrix += corr_matrix
                valid_symbols += 1
            else:
                print(f"Symbol {symbol} 的相关性矩阵为空，跳过。")

        # 取平均值
        if valid_symbols > 0:
            final_corr_matrix /= valid_symbols
        else:
            print("没有有效的相关性矩阵，无法计算最终结果。")
            return []

        # 保存最终相关性矩阵到 CSV 文件
        final_corr_matrix.to_csv(corr_matrix_path, encoding="utf-8")
        print(f"最终相关性矩阵已保存到: {corr_matrix_path}")

    # 找出相关性强的因子对
    to_remove = set()
    df = pd.read_csv(input_csv_path)  # 重新读取因子表达式文件
    expressions = df["expression"].tolist()
    for i, expr_i in enumerate(expressions):
        for j, expr_j in enumerate(expressions):
            if i >= j:
                continue  # 只检查上三角矩阵
            if abs(final_corr_matrix.loc[expr_i, expr_j]) > correlation_threshold:
                # 如果两个因子相关性强，剔除 IC 值较低的因子
                ic_i = df.loc[df["expression"] == expr_i, "ic"].values[0]
                ic_j = df.loc[df["expression"] == expr_j, "ic"].values[0]
                ir_i = df.loc[df["expression"] == expr_i, "ir"].values[0]
                ir_j = df.loc[df["expression"] == expr_j, "ir"].values[0]
                if ic_i * ir_i < ic_j * ir_i:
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
    correlation_threshold = 0.8  # 相关性阈值

    to_remove = filter_corr_features(input_csv_path, correlation_threshold)
    print("需要剔除因子个数:", len(to_remove))
    print("最终需要剔除的因子:", to_remove)
