datadir = "/root/code/data/"
# datadir = "/home/yin/code/agent/data"

# logdir = "/home/yin/code/agent/factor_tree_server/logs"
logdir = "/root/code/factor_tree_server/logs"


# 代理地址，方便国内访问Binance接口
proxy_url = "http://172.29.80.1:7890"
# proxy_url = "http://127.0.0.1:7890"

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
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,20)), 20), ts_std(@close,20))"
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,25)), 20), ts_sum(ts_ema(@volume,25),20))"
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,25), 20), ts_sum(ts_ema(@volume,25),20)"
expression = "minus(divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,25)), 20), ts_sum(ts_ema(@volume,25),20)))"
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,20)),20), ts_sum(ts_ema(@volume,20),20))"
reason = " 25日EMA成交量加权的20日累计收益率因子。通过EMA平滑成交量，计算加权平均收益率，捕捉量能持续放大期间的动量效应"
reason = "修正后的25日EMA成交量加权动量因子。计算逻辑：1.用25日EMA平滑成交量 2.计算每日收益率与EMA成交量的乘积 3.20日累计乘积作为分子 4.20日累计EMA成交量作为分母 5.最后取反显示反向交易信号"
reason = " 优化后的20日EMA成交量加权动量因子。表达式结构：1.使用ts_ema平滑成交量 2.计算收益率与EMA成交量的乘积 3.20日窗口求和并标准化"

# TODO: 引入行业中性约束：在config中增加行业分类数据,比如小市值，低流动性

# 回测起始时间
start_date = "20240101"  # Start date
# 回测结束时间
end_date = "20250401"  # End date
# 最大回撤限制
max_drawdown = 0.15
# 回测数据频率
frequency = "1m"  # Time frequency
# 回测预测收益率的频率
ret_frequency = "30m"  # Return frequency

# backtest
# 每次计算因子IC的时间间隔
bt_interval_days = 30  # compute ic for each interval

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv
