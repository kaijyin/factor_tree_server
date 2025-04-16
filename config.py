# datadir = "/root/code/data/"
datadir = "/home/yin/code/crypto_data"

repositorydir = "/home/yin/code/agent/factor_tree_server"
logdir = f"{repositorydir}/logs"

# 因子值表达式路径
filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"

feature_file_path = f"{repositorydir}/features/features.csv"

# logdir = "/root/code/factor_tree_server/logs"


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
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,20)), 20), ts_std(@close,20))"
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,25)), 20), ts_sum(ts_ema(@volume,25),20))"
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,25), 20), ts_sum(ts_ema(@volume,25),20)"
expression = "minus(divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,25)), 20), ts_sum(ts_ema(@volume,25),20)))"
expression = "divide(ts_sum(multiply(ts_ret(@close,1), ts_ema(@volume,20)),20), ts_sum(ts_ema(@volume,20),20))"
expression = "ts_zscore(@close,20)"
expression = "add(ts_ema(@close,20), multiply(#2, ts_std(@close,20)))"
expression = "multiply(divide(ts_sum(multiply(negative(ts_ret(@close,1)),ts_ema(@volume,15)),20),ts_sum(ts_ema(@volume,15),20)),ts_std(@close,30))"
expression = "subtract(ts_ema(@close,15), multiply(#2, ts_std(@close,30)))"
reason = "布林带下轨"

# TODO: 引入行业中性约束：在config中增加行业分类数据,比如小市值，低流动性

# 原始k线数据和因子回测起止时间
start_date = "20240101"  # Start date
end_date = "20250301"  # End date

# 是否在回测时就下载因子数据并检查因子表达式与现有因子表达式的相关性
dump_factor_within_bt = True
# 接受的因子表达式与现有因子表达式的相关性阈值
correlation_threshold = 0.8  # Correlation threshold for filtering new features

# 对于有效因子，数据存储起始时间.不能太长,主要是把因子值提前计算存储，快速验证相关性
factor_start_date = "20250101"  # Start date
# 有效因子存储结束时间
factor_end_date = "20250301"  # End date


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
