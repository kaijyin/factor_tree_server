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
"\n"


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


# Expression: multiply(ts_rank(@close,20),subtract(#1,ts_rank(ts_diff(@volume,3),10))
# Reason: 超卖反弹：价格20日低位且成交量3日动量增强
# IC Mean: -0.0088, IR: -1.7628, Sharpe Mean: -0.6792
# 示例表达式:
# expression = "divide(subtract(@close, ts_ema(@close, 10)),@close)"
expression = "multiply(ts_rank(@close,20),subtract(#1,ts_rank(ts_diff(@volume,3),10))"
expression = "multiply(ts_rank(@close,20),subtract(#1,ts_rank(ts_diff(@volume,3),10))"
reason = "超卖反弹：价格20日低位且成交量3日动量增强"

# 回测起始时间
start_date = "20240101"  # Start date
# 回测结束时间
end_date = "20250401"  # End date
# 回测数据频率
frequency = "1m"  # Time frequency
# 回测预测收益率的频率
ret_frequency = "30m"  # Return frequency

# backtest
bt_interval_days = 30  # compute ic for each interval

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv
