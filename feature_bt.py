from data import get_kline
from caculate import calculate_ic, calculate_ir, calculate_sharpe
from typing import Tuple, List, Dict
import factor_tree_py as ft
import numpy as np
import pandas as pd


def caculate_ic_ir_sharpe(
    symbols: List[str], expression: str, start_date: str, end_date: str, frequency: str
) -> Tuple[float, float, float]:
    """
    对多个品种计算给定因子表达式的IC、IR和Sharpe值

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"

    返回:
        (IC, IR, Sharpe): 所有品种的综合IC、IR和Sharpe值
    """
    print(f"正在回测品种: {symbols}")

    # 获取所有品种的历史数据
    data_frames = []
    for symbol in symbols:
        df = get_kline(symbol, start_date, end_date, frequency)
        if df.empty:
            print(f"无法获取 {symbol} 数据，跳过")
            continue
        df["symbol"] = symbol  # 添加品种标识
        data_frames.append(df)

    if not data_frames:
        print("未获取到任何品种的数据，返回默认值")
        return 0.0, 0.0, 0.0

    # 合并所有品种的数据
    combined_df = (
        pd.concat(data_frames).sort_values(by=["timestamp", "symbol"]).reset_index()
    )

    # 提取品种列表和时间戳
    unique_symbols = combined_df["symbol"].unique()
    timestamps = combined_df["timestamp"].unique()

    # 设置参数和初始化因子树
    stock_count = len(unique_symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    daily_factors = []
    daily_returns = []

    # 计算下一时间步的收益率
    combined_df["next_return"] = (
        combined_df.groupby("symbol")["close"].pct_change(1).shift(-1)
    )

    # 从数据中计算因子值
    for timestamp in timestamps:
        # 提取当前时间点的所有品种数据
        current_data = combined_df[combined_df["timestamp"] == timestamp]

        # 创建数据字典，键名与表达式中的变量匹配
        data = {
            "open": current_data["open"].values.astype(np.float64),
            "high": current_data["high"].values.astype(np.float64),
            "low": current_data["low"].values.astype(np.float64),
            "close": current_data["close"].values.astype(np.float64),
            "volume": current_data["volume"].values.astype(np.float64),
        }

        # factor_tree.on_day_begin()

        # 计算因子值
        factor_values = factor_tree.update(data)

        # factor_tree.on_day_end()

        # 存储因子值
        daily_factors.append(factor_values)

        # 存储下一时间步的收益率
        next_returns = current_data["next_return"].values.astype(np.float64)
        daily_returns.append(next_returns)

    # 将因子值和收益率转换为 numpy 数组
    factors = np.array(daily_factors)
    returns = np.array(daily_returns)

    # 计算 IC、IR 和 Sharpe
    ic_mean, ic_std = calculate_ic(factors, returns)
    ir = calculate_ir(ic_mean, ic_std)
    sharpe = calculate_sharpe(factors, returns)

    return ic_mean, ir, sharpe


# 示例使用
if __name__ == "__main__":
    symbols = ["BTC/USDT", "ETH/USDT", "DOGE/USDT"]  # 回测的品种列表
    expression = "subtract(@close, ts_ema(@close, 20))"  # 示例因子表达式
    start_date = "20230101"  # 起始日期
    end_date = "20250407"  # 截止日期
    frequency = "5m"  # 时间频率

    ic, ir, sharpe = caculate_ic_ir_sharpe(
        symbols, expression, start_date, end_date, frequency
    )

    print(f"综合 IC: {ic:.4f}, IR: {ir:.4f}, Sharpe: {sharpe:.4f}")
