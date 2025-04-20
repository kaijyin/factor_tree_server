# datadir = "/root/code/data/"
datadir = "/home/yin/code/crypto_data"

repositorydir = "/home/yin/code/agent/factor_tree_server"
# repositorydir = "/root/code/factor_tree_server"

logdir = f"{repositorydir}/logs"

# 因子值表达式路径
filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"

feature_file_path = f"{repositorydir}/features/features.csv"
featuresdir = f"{repositorydir}/features"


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
# 不要随意变，现在因子都是默认symbols不变的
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
expression = "multiply(positive(subtract(#0.15,ts_rank(@close,45))),positive(subtract(ts_sum(@volume,5),multiply(ts_mean(@volume,30),#2.2))))"
reason = "量价背离理论（Granville）+ 波动率压缩（Bollinger）：将价格窗口扩展至45分钟捕捉中期趋势，成交量阈值提升至2.2倍，根据《市场微观结构》理论，更严格的波动过滤可减少假突破,"
#  ic: 0.04847887531514959, ir: 1.095219805817371, sharpe: 0.0
#  Combined IC: 0.0510, IR: 0.7303, Sharpe: 0.0000
# TODO: 引入行业中性约束：在config中增加行业分类数据,比如小市值，低流动性

# 回测是左闭右开区间
# 原始k线数据和因子回测起止时间
start_date = "20240101"  # Start date
end_date = "20250301"  # End date

# 是否在回测时就下载因子数据并检查因子表达式与现有因子表达式的相关性
dump_factor_within_bt = True
# 接受的因子表达式与现有因子表达式的相关性阈值
correlation_threshold = 0.8  # Correlation threshold for filtering new features

# 因子值和相互相关性计算,是左闭右闭区间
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

# 因子收益率分层层数,例如segregate_num=5时，因子值前20%和后20%的收益率会被计算出来
segregate_num = 5

# backtest
# 每次计算因子IC的时间间隔
bt_interval_days = 30  # compute ic for each interval

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv
