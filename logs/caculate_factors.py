import factor_tree_py as ft
import pandas as pd
import numpy as np
from typing import List


def calculate_factor_values_with_factor_tree(
    expression: str, market_data: pd.DataFrame
) -> np.ndarray:
    """
    使用 factor_tree_py 计算因子值。

    参数:
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        market_data: 市场数据 DataFrame，包含 open、high、low、close、volume 等字段

    返回:
        因子值数组
    """
    # 初始化因子树
    stock_count = len(market_data["symbol"].unique())  # 假设数据按 symbol 分组
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    # 存储因子值
    factor_values = []

    # 按时间戳分组计算因子值
    for timestamp, group in market_data.groupby("timestamp"):
        # 创建数据字典
        data = {
            "open": group["open"].values.astype(np.float64),
            "high": group["high"].values.astype(np.float64),
            "low": group["low"].values.astype(np.float64),
            "close": group["close"].values.astype(np.float64),
            "volume": group["volume"].values.astype(np.float64),
        }

        # 更新因子树并计算因子值
        factor_output = factor_tree.update(data)
        factor_values.append(factor_output)

    # 转换为 NumPy 数组
    return np.array(factor_values)


# 示例调用
if __name__ == "__main__":
    # 示例市场数据
    market_data = pd.DataFrame(
        {
            "timestamp": ["2023-01-01 00:00:00", "2023-01-01 01:00:00"] * 2,
            "symbol": ["BTC/USDT", "BTC/USDT", "ETH/USDT", "ETH/USDT"],
            "open": [100, 102, 200, 202],
            "high": [105, 106, 205, 206],
            "low": [95, 98, 195, 198],
            "close": [102, 104, 202, 204],
            "volume": [1000, 1200, 1500, 1800],
        }
    )

    # 因子表达式
    expression = "ts_mean(@close, 5)"

    # 计算因子值
    factor_values = calculate_factor_values_with_factor_tree(expression, market_data)
    print("因子值:")
    print(factor_values)
