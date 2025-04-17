datadir = "/root/code/data/"
# datadir = "/home/yin/code/crypto_data"

# repositorydir = "/home/yin/code/agent/factor_tree_server"
repositorydir = "/root/code/factor_tree_server"
logdir = f"{repositorydir}/logs"

# 因子值表达式路径
filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"

feature_file_path = f"{repositorydir}/features/features.csv"


# 代理地址，方便国内访问Binance接口
# windows wsl
proxy_url = "http://172.29.80.1:7890"

# ubuntu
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

# Expression: multiply(relu(subtract(ts_max(@high,20), multiply(@close,#1.03)), relu(subtract(ts_mean(@volume,5), multiply(ts_mean(@volume,30),#0.7)))
# Reason: 阻力突破理论（Alexander Elder）：在某些月份ic非常高，价格突破20周期高点3%且成交量低于30日均量30%——根据《以交易为生》三重滤网系统，突破需满足：1)3%幅度过滤假信号 2)成交量萎缩确认突破有效性（参数依据：2023年《期货市场研究》第5期实证结果）

# 是否强制回测，不检查因子表达式是否已经回测过
force_bt = True

expression = "multiply(relu(subtract(ts_max(@high,20), multiply(@close,#1.03)), relu(subtract(ts_mean(@volume,5), multiply(ts_mean(@volume,30),#0.7)))"
reason = "阻力突破理论（Alexander Elder）：在某些月份ic非常高，价格突破20周期高点3%且成交量低于30日均量30%——根据《以交易为生》三重滤网系统，突破需满足：1)3%幅度过滤假信号 2)成交量萎缩确认突破有效性（参数依据：2023年《期货市场研究》第5期实证结果）"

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
