from data_loader import get_kline
from caculate import calculate_ic, calculate_ir, calculate_sharpe
from typing import Tuple, List
import factor_tree_py as ft
import numpy as np
import pandas as pd
import config
import logging

from concurrent.futures import ThreadPoolExecutor, as_completed

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("feature_bt.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def calculate_ic_for_interval(df: pd.DataFrame, expression: str) -> float:
    """
    计算单个时间区间的 IC 值。

    参数:
        df: 包含时间区间数据的 DataFrame
        expression: 因子表达式

    返回:
        IC 值
    """
    # 初始化因子树
    stock_count = len(df["symbol"].unique())
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    factors = []
    returns = []

    for timestamp, group in df.groupby("timestamp"):
        # 创建数据字典
        data = {
            "open": group["open"].values.astype(np.float64),
            "high": group["high"].values.astype(np.float64),
            "low": group["low"].values.astype(np.float64),
            "close": group["close"].values.astype(np.float64),
            "volume": group["volume"].values.astype(np.float64),
        }

        # 更新因子树
        factor_values = factor_tree.update(data)
        factors.append(factor_values)
        next_returns = group["next_return"].values.astype(np.float64)
        returns.append(next_returns)

    # 转换为 numpy 数组
    factors = np.array(factors)
    returns = np.array(returns)

    # 计算 IC
    ic_mean, _ = calculate_ic(factors, returns)
    return ic_mean


def caculate_ic_ir_parallel(
    symbols: List[str], expression: str, start_date: str, end_date: str, frequency: str
) -> Tuple[float, float]:
    """
    按照 interval_days 分段回测，计算 IC 和 IR。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"

    返回:
        (IC 平均值, IR): 所有区间的 IC 平均值和 IR
    """
    logger.info(f"Testing performance of expression: {expression}")
    logger.info(
        f"Start date: {config.start_date}, End date: {config.end_date}, frequency: {config.frequency}"
    )
    logger.info(f"Backtesting symbols: {symbols}")

    interval_days = config.bt_interval_days
    all_ic_values = []

    # 按 interval_days 分段
    start_time = pd.to_datetime(start_date, format="%Y%m%d")
    end_time = pd.to_datetime(end_date, format="%Y%m%d")

    with ThreadPoolExecutor() as executor:
        futures = []
        while start_time + pd.Timedelta(days=interval_days) <= end_time:
            interval_start = start_time
            interval_end = start_time + pd.Timedelta(days=interval_days)

            # 单独读取每个 interval 的数据
            data_frames = []
            for symbol in symbols:
                df = get_kline(
                    symbol,
                    interval_start.strftime("%Y%m%d"),
                    interval_end.strftime("%Y%m%d"),
                    frequency,
                )
                if df.empty:
                    logger.warning(
                        f"Failed to fetch data for {symbol} in interval {interval_start} to {interval_end}, skipping."
                    )
                    continue
                df["symbol"] = symbol  # 添加品种标识
                df["next_return"] = (
                    df["close"].pct_change(1).shift(-1)
                )  # 计算下一步收益率
                data_frames.append(df)

            if not data_frames:
                logger.warning(
                    f"No data available for interval {interval_start} to {interval_end}."
                )
                start_time += pd.Timedelta(days=interval_days)
                continue

            # 合并所有 symbols 的数据
            interval_df = (
                pd.concat(data_frames)
                .sort_values(by=["timestamp", "symbol"])
                .reset_index()
            )

            # 提交任务到线程池
            futures.append(
                executor.submit(calculate_ic_for_interval, interval_df, expression)
            )

            # 将 interval 的起止时间与 future 绑定
            futures[-1].interval_start = interval_start
            futures[-1].interval_end = interval_end

            start_time += pd.Timedelta(days=interval_days)

        # 收集结果
        for future in as_completed(futures):
            try:
                ic_value = future.result()
                interval_start = future.interval_start
                interval_end = future.interval_end
                logger.info(
                    f"IC value for interval {interval_start} to {interval_end}: {ic_value}"
                )
                all_ic_values.append(ic_value)
            except Exception as e:
                logger.error(f"Error in calculating IC: {e}")
    # 计算 IC 平均值和 IR
    if all_ic_values:
        ic_mean = np.mean(all_ic_values)
        ic_ir = calculate_ir(ic_mean, np.std(all_ic_values))
        logger.info(f"Combined IC: {ic_mean:.4f}, IR: {ic_ir:.4f}")
        return ic_mean, ic_ir
    else:
        logger.warning("No valid IC values calculated.")
        return 0.0, 0.0


# faster than parallel if symbols count is small
def caculate_ic_ir(
    symbols: List[str], expression: str, start_date: str, end_date: str, frequency: str
) -> Tuple[float, float]:
    """
    Calculate IC, IR values for multiple symbols.

    Parameters:
        symbols: List of symbols, e.g., ["BTC/USDT", "ETH/USDT"]
        expression: Factor expression, e.g., "ts_mean(@close, 5)"
        start_date: Start date (format: YYYYMMDD)
        end_date: End date (format: YYYYMMDD)
        frequency: Time frequency, e.g., "5m"

    Returns:
        (IC, IR): Combined IC, IR values for all symbols.
    """
    print(f"Backtesting symbols: {symbols}")

    # Fetch historical data for all symbols
    data_frames = []
    for symbol in symbols:
        df = get_kline(symbol, start_date, end_date, frequency)
        if df.empty:
            print(f"Failed to fetch data for {symbol}, skipping.")
            continue
        # Add symbol identifier
        df["symbol"] = symbol
        # Calculate next-step return
        df["next_return"] = df["close"].pct_change(1).shift(-1)
        data_frames.append(df)

    if not data_frames:
        print("No data fetched for any symbol, returning default values.")
        return 0.0, 0.0, 0.0

    # Merge data for all symbols
    combined_df = (
        pd.concat(data_frames).sort_values(by=["timestamp", "symbol"]).reset_index()
    )

    # Extract unique symbols and timestamps
    unique_symbols = combined_df["symbol"].unique()
    timestamps = combined_df["timestamp"].unique()

    # Initialize factor tree
    stock_count = len(unique_symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    daily_factors = []
    daily_returns = []

    # Calculate factor values from data
    print(f"Calculating factors for {len(timestamps)} timestamps...")
    for timestamp in timestamps:
        # Extract data for all symbols at the current timestamp
        current_data = combined_df[combined_df["timestamp"] == timestamp]

        # Create data dictionary, matching variable names in the expression
        data = {
            "open": current_data["open"].values.astype(np.float64),
            "high": current_data["high"].values.astype(np.float64),
            "low": current_data["low"].values.astype(np.float64),
            "close": current_data["close"].values.astype(np.float64),
            "volume": current_data["volume"].values.astype(np.float64),
        }

        # Calculate factor values
        factor_values = factor_tree.update(data)

        # Store factor values
        daily_factors.append(factor_values)

        # Store next-step returns (already calculated in data_frames)
        next_returns = current_data["next_return"].values.astype(np.float64)
        daily_returns.append(next_returns)

    # Convert factor values and returns to numpy arrays
    factors = np.array(daily_factors)
    returns = np.array(daily_returns)
    # Calculate IC, IR, and Sharpe
    print("Calculating IC, IR ...")
    ic_mean, ic_std = calculate_ic(factors, returns)
    ir_value = calculate_ir(ic_mean, ic_std)
    # sharpe_value = calculate_sharpe(factors, returns)

    return (ic_mean, ir_value)


# Example usage
if __name__ == "__main__":
    if config.enable_parallel_bt is True:
        ic, ir = caculate_ic_ir_parallel(
            config.symbols,
            config.expression,
            config.start_date,
            config.end_date,
            config.frequency,
        )
    else:
        ic, ir = caculate_ic_ir(
            config.symbols,
            config.expression,
            config.start_date,
            config.end_date,
            config.frequency,
        )
