from data_loader import get_kline
from caculate import calculate_ic, calculate_ir, calculate_sharpe
from typing import Tuple, List
import factor_tree_py as ft
import numpy as np
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed



def process_symbol(symbol, expression, start_date, end_date, frequency):
    """
    Process a single symbol for factor calculation.
    """
    df = get_kline(symbol, start_date, end_date, frequency)
    if df.empty:
        print(f"Failed to fetch data for {symbol}, skipping.")
        return None

    # Ensure timestamp is a regular column
    if "timestamp" not in df.columns:
        if df.index.name == "timestamp":
            df = df.reset_index()  # Convert index to a regular column
        else:
            print(f"{symbol} data is missing 'timestamp' column, columns are: {df.columns}")
            return None

    df["symbol"] = symbol
    df["next_return"] = df["close"].pct_change(1).shift(-1)

    # Initialize factor tree
    init_args = ft.InitArgs(1)  # Single symbol
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    factors = []
    returns = []

    for timestamp in df["timestamp"].unique():
        # Will performance degrade due to repeatedly filtering data?
        current_data = df[df["timestamp"] == timestamp]
        data = {
            "open": current_data["open"].values.astype(np.float64),
            "high": current_data["high"].values.astype(np.float64),
            "low": current_data["low"].values.astype(np.float64),
            "close": current_data["close"].values.astype(np.float64),
            "volume": current_data["volume"].values.astype(np.float64),
        }
        factor_values = factor_tree.update(data)
        factors.append(factor_values)
        returns.append(current_data["next_return"].values.astype(np.float64))

    return np.array(factors).squeeze(axis=1), np.array(returns).squeeze(axis=1)

def caculate_ic_ir_sharpe_parallel(symbols, expression, start_date, end_date, frequency):
    """
    Calculate IC, IR, and Sharpe values in parallel for multiple symbols.
    """
    with ThreadPoolExecutor() as executor:
        futures = {
            executor.submit(process_symbol, symbol, expression, start_date, end_date, frequency): symbol
            for symbol in symbols
        }

        all_factors = []
        all_returns = []

        for future in as_completed(futures):
            symbol = futures[future]
            print(f"Processing {symbol}...")
            factors, returns = future.result()
            all_factors.append(factors)
            all_returns.append(returns)

    factors = np.array(all_factors).T
    returns = np.array(all_returns).T

    print("calculating IC, IR, and Sharpe...")
    ic_mean, ic_std = calculate_ic(factors, returns)
    ir_value = calculate_ir(ic_mean, ic_std)
    sharpe_value = calculate_sharpe(factors, returns)

    return ic_mean, ir_value, sharpe_value

# faster than parallel if symbols count is small
def caculate_ic_ir_sharpe(
    symbols: List[str], expression: str, start_date: str, end_date: str, frequency: str
) -> Tuple[float, float, float]:
    """
    Calculate IC, IR, and Sharpe values for multiple symbols.

    Parameters:
        symbols: List of symbols, e.g., ["BTC/USDT", "ETH/USDT"]
        expression: Factor expression, e.g., "ts_mean(@close, 5)"
        start_date: Start date (format: YYYYMMDD)
        end_date: End date (format: YYYYMMDD)
        frequency: Time frequency, e.g., "5m"

    Returns:
        (IC, IR, Sharpe): Combined IC, IR, and Sharpe values for all symbols.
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
    print("Calculating IC, IR, and Sharpe...")
    ic_mean, ic_std = calculate_ic(factors, returns)
    ir_value = calculate_ir(ic_mean, ic_std)
    sharpe_value = calculate_sharpe(factors, returns)

    return ic_mean, ir_value, sharpe_value

# Example usage
if __name__ == "__main__":
    symbols = ["BTC/USDT", "ETH/USDT", "DOGE/USDT"]  # List of symbols for backtesting
    expression = "divide(subtract(@close,@open),@close)"  # Example factor expression
    # expression = "@close"# basic factor has no performance
    # Combined IC: -0.0042, IR: -4.2292, Sharpe: -2.8821
    # expression = "divide(subtract(@close, ts_ema(@close, 30)),@close)"  # Example factor expression
    # Combined IC: -0.0110, IR: -1.5250, Sharpe: -1.1177
    # expression = "divide(subtract(@close, ts_ema(@close, 5)),@close)"
    # Combined IC: -0.0119, IR: -1.5558, Sharpe: -1.2019
    expression = "divide(subtract(@close, ts_ema(@close, 10)),@close)"
    # Combined IC: -0.0121, IR: -1.5889, Sharpe: -1.1737
    # expression = "divide(subtract(@close, ts_ema(@close, 20)),@close)"  # Example factor expression
    # Combined IC: -0.0117, IR: -1.5938, Sharpe: -1.1529
    # expression = "subtract(@close, ts_mean(@close, 20))"  # Example factor expression
    start_date = "20240101"  # Start date
    end_date = "20250407"  # End date
    frequency = "5m"  # Time frequency

    ic, ir, sharpe = caculate_ic_ir_sharpe(
        symbols, expression, start_date, end_date, frequency
    )

    print(f"Combined IC: {ic:.4f}, IR: {ir:.4f}, Sharpe: {sharpe:.4f}")
