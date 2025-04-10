# datadir = "/home/yin/code/agent/data"

datadir = "/root/code/data"

symbols = ["BTC/USDT", "ETH/USDT", "DOGE/USDT"]  # List of symbols for backtesting
expression = "divide(subtract(@close, ts_ema(@close, 30)),@close)"
# expression = "divide(subtract(@close, ts_ema(@close, 20)),@close)"
# Combined IC: -0.0117, IR: -1.5938, Sharpe: -1.1529
start_date = "20240101"  # Start date
end_date = "20250407"  # End date
frequency = "5m"  # Time frequency
