import numpy as np
import factor_tree_py as ft
from data import get_btc_data
from caculate import calculate_ic, calculate_ir, calculate_sharpe
from typing import Tuple, List, Dict


def caculate_ic_ir_sharpe(expression: str) -> Tuple[float, float, float]:
    """
    计算给定因子表达式的IC、IR和Sharpe值

    参数:
        expression: 因子表达式，例如 "ts_mean(@close, 5)"

    返回:
        包含IC、IR、Sharpe三个值的元组
    """
    # 获取BTC历史数据
    df = get_btc_data(days=365)  # 获取一年的数据

    if df.empty:
        print("无法获取BTC数据，返回默认值")
        return 0.0, 0.0, 0.0

    # 设置参数和初始化因子树
    stock_count = 1  # 只有BTC一个"股票"

    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    # 存储每日因子值和收益率
    daily_factors = []
    daily_returns = []

    # 计算第二天收益率
    df["next_return"] = df["close"].pct_change(1).shift(-1)

    # 从数据中计算因子值
    for i in range(len(df) - 1):  # 最后一天没有next_return，所以减1
        # 提取当天的OHLCV数据
        row = df.iloc[i]

        # 创建数据字典，键名与表达式中的变量匹配
        data = {
            "open": np.array([row["open"]], dtype=np.float32),
            "high": np.array([row["high"]], dtype=np.float32),
            "low": np.array([row["low"]], dtype=np.float32),
            "close": np.array([row["close"]], dtype=np.float32),
            "volume": np.array([row["volume"]], dtype=np.float32),
        }
        factor_tree.on_day_begin()

        # 计算因子值
        factor_values = factor_tree.update(data)

        # 通知因子树日结束（处理时间序列因子的必要步骤）
        factor_tree.on_day_end()

        # 存储因子值
        daily_factors.append(factor_values)

        # 存储下一天的收益率
        next_return = np.array([row["next_return"]], dtype=np.float32)
        daily_returns.append(next_return)

    # 将列表转换为numpy数组，便于计算
    factors = np.array(daily_factors)
    returns = np.array(daily_returns)

    print("shape:", factors.shape, returns.shape)
    # 计算IC、IR和Sharpe
    ic_mean, ic_std = calculate_ic(factors, returns)
    ir = calculate_ir(ic_mean, ic_std)
    sharpe = calculate_sharpe(factors, returns)

    return ic_mean, ir, sharpe


# 示例使用
if __name__ == "__main__":
    expression = "ts_mean(@close, 5)"  # 示例因子：5日均线
    ic, ir, sharpe = caculate_ic_ir_sharpe(expression)
    print(f"因子表达式: {expression}")
    print(f"IC: {ic:.4f}, IR: {ir:.4f}, Sharpe: {sharpe:.4f}")
