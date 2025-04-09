from data import get_kline
from caculate import calculate_ic, calculate_ir, calculate_sharpe
from typing import Tuple, List, Dict
import factor_tree_py as ft
import numpy as np


def caculate_ic_ir_sharpe(
    symbols: List[str], expression: str, start_date: str, end_date: str, frequency: str
) -> Dict[str, Tuple[float, float, float]]:
    """
    对多个品种计算给定因子表达式的IC、IR和Sharpe值

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"

    返回:
        包含每个品种的IC、IR、Sharpe值的字典
    """
    results = {}

    for symbol in symbols:
        print(f"正在回测品种: {symbol}")

        # 获取历史数据
        df = get_kline(symbol, start_date, end_date, frequency)

        if df.empty:
            print(f"无法获取 {symbol} 数据，返回默认值")
            results[symbol] = (0.0, 0.0, 0.0)
            continue

        # 设置参数和初始化因子树
        stock_count = 1

        init_args = ft.InitArgs(stock_count)
        factor_tree = ft.FactorTree(init_args)
        factor_tree.create_tree(expression)

        daily_factors = []
        daily_returns = []

        # 计算下一天的收益率
        df["next_return"] = df["close"].pct_change(1).shift(-1)

        # 从数据中计算因子值
        for i in range(len(df) - 1):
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

        # 将因子值和收益率转换为 numpy 数组
        factors = np.array(daily_factors)
        returns = np.array(daily_returns)

        # 计算 IC、IR 和 Sharpe
        ic_mean, ic_std = calculate_ic(factors, returns)
        ir = calculate_ir(ic_mean, ic_std)
        sharpe = calculate_sharpe(factors, returns)

        # 保存结果
        results[symbol] = (ic_mean, ir, sharpe)

    return results


# 示例使用
if __name__ == "__main__":
    symbols = ["BTC/USDT", "ETH/USDT","DOGE/USDT"]  # 回测的品种列表
    # 均线背离
    # expression = "divide((subtract(@close ,ts_mean(@close, 20)) , ts_std(@close, 20))"  # 示例因子：5日均线
    # 均线交叉
    # expression = "subtract(ts_ema(@close, 6), ts_ema(@close, 20))"  # 示例因子：5日均线
    # 20 ema均线
    expression = "subtract(@close, ts_ema(@close, 20))"
    start_date = "20230101"  # 起始日期
    end_date = "20250408"  # 截止日期
    frequency = "5m"  # 时间频率

    results = caculate_ic_ir_sharpe(
        symbols, expression, start_date, end_date, frequency
    )

    for symbol, (ic, ir, sharpe) in results.items():
        print(f"品种: {symbol}")
        print(f"IC: {ic:.4f}, IR: {ir:.4f}, Sharpe: {sharpe:.4f}")
