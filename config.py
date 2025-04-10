# datadir = "/root/code/data/"
datadir = "/home/yin/code/agent/data"


# 代理地址，方便国内访问Binance接口
# proxy_url = "http://172.29.80.1:7890"

proxy_url = "http://127.0.0.1:7890"

# expression = "divide(subtract(@close,@open),@close)"
# Combined IC: -0.0065, IR: -1.1323, Sharpe: -1.0541
# expression = "@close"# basic factor has no performance
# Combined IC: -0.0042, IR: -4.2292, Sharpe: -2.8821
# expression = "divide(subtract(@close, ts_ema(@close, 5)),@close)"
# Combined IC: -0.0119, IR: -1.5558, Sharpe: -1.2019
# 10均线回归
expression = "divide(subtract(@close, ts_ema(@close, 10)),@close)"
# Combined IC: -0.0125, IR: -1.7021, Sharpe: -1.2050
# expression = "divide(subtract(@close, ts_ema(@close, 20)),@close)"  # Example factor expression
# Combined IC: -0.0117, IR: -1.5938, Sharpe: -1.1529
# expression = "subtract(@close, ts_mean(@close, 20))"  # Example factor expression

symbols = ["BTC/USDT", "ETH/USDT", "DOGE/USDT"]  # List of symbols for backtesting
start_date = "20240101"  # Start date
end_date = "20250401"  # End date
frequency = "5m"  # Time frequency
ret_frequency = "5m"  # Return frequency

# parallel backtest
enable_parallel_bt = True  # Enable parallel backtesting
bt_interval_days = 90  # compute ic for each interval

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv
