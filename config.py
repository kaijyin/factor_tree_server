# datadir = "/root/code/data/"
datadir = "/home/yin/code/agent/data"
logdir = "/home/yin/code/agent/factor_tree_server/logs"


# 代理地址，方便国内访问Binance接口
# proxy_url = "http://172.29.80.1:7890"
proxy_url = "http://127.0.0.1:7890"

prompt = "目前的市场是加密货币合约k线数据,输入的基本字段有ohlcv\n"
"表达式中只能包含\n"
"1.基础字段：@open,@high,@low,@close,@volume\n"
"2.回测框架支持的算子函数: 如ts_mean,sign,power2\n"
"3.常数算子:如#0.001\n"
"回测数据频率为5分钟，预测ret为5分钟之后的收益率,需要合理调整窗口大小，适配回测数据频率\n"
"\n"

# 示例表达式:
# expression = "divide(subtract(@close,@open),@close)"
# Combined IC: -0.0065, IR: -1.1323, Sharpe: -1.0541
# expression = "@close"# basic factor has no performance
# Combined IC: -0.0042, IR: -4.2292, Sharpe: -2.8821
# expression = "divide(subtract(@close, ts_ema(@close, 5)),@close)"
# Combined IC: -0.0119, IR: -1.5558, Sharpe: -1.2019
# expression = "divide(subtract(@close, ts_ema(@close, 10)),@close)"
# expression = "divide(subtract(@close, @open), add(subtract(@high, @low), #0.001))"
# expression = "add(@close,@open)"
# expression = "multiply(divide(ts_sum(multiply(negative(ts_ret(@close,1),ts_ema(@volume,15)),20),ts_sum(ts_ema(@volume,15),20)),ts_std(@close,30))"
# expression = "divide(ts_sum(multiply(relu(ts_ret(@close,1), ts_ema(@volume,20)),25), ts_sum(ts_ema(@volume,20),25))"
# expression = "multiply(divide(ts_sum(multiply(negative(ts_ret(@close,1)),ts_ema(@volume,150)),200),ts_sum(ts_ema(@volume,150),200)),ts_std(@close,30))"
expression = "multiply(divide(ts_sum(multiply(negative(ts_ret(@close,1)),ts_ema(@volume,15)),20),ts_sum(ts_ema(@volume,15),20)),ts_std(@close,30))"
# expression = "ts_mean(divide(ts_sum(relu(ts_diff(@close,1)),20), ts_sum(abs(ts_diff(@close,1)),20))"
# expression = "ts_mean(ts_max(subtract(@high,@low),14),14)"
reason = "RS改进版-20周期平滑处理"

# TODO: 如果有的币种在回测时间内没有数据，可能会导致计算错误
symbols = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "DOGE/USDT",
    "SOL/USDT",
    "TRX/USDT",
    "DOT/USDT",
    "LTC/USDT",
    "SHIB/USDT",
    "AVAX/USDT",
    "UNI/USDT",
    "LINK/USDT",
    "ATOM/USDT",
    "ETC/USDT",
    "FIL/USDT",
    "APT/USDT",
]
# has problems
# symbols = ["XMR/USDT","MATIC/USDT"]
# symbols = [
#     "BTC/USDT",
#     "ETH/USDT",
#     "DOGE/USDT",
#     "BNB/USDT",
#     "XRP/USDT",
#     "SOL/USDT",
# ]

start_date = "20240101"  # Start date
end_date = "20250401"  # End date
frequency = "1m"  # Time frequency
ret_frequency = "5m"  # Return frequency

# backtest
bt_interval_days = 30  # compute ic for each interval

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv
