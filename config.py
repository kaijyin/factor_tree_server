# datadir = "/root/code/data/"
datadir = "/home/yin/code/crypto_data"

repositorydir = "/home/yin/code/agent/factor_tree_server"
# repositorydir = "/root/code/factor_tree_server"

logdir = f"{repositorydir}/logs"
cachedir = f"{repositorydir}/.cache"

# ----------------------------------------------------------------------
# for backtest

# 因子值表达式路径
filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"

feature_file_path = f"{repositorydir}/features/features.csv"
featuresdir = f"{repositorydir}/features"


# 代理地址，方便国内访问Binance接口
# windows wsl
# proxy_url = "http://172.29.80.1:7890"

# ubuntu
proxy_url = "http://127.0.0.1:7890"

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

# -0.0646,-2.7733,1.3726,-1.2874,False,
expression = "subtract(ts_filter_top_ratio(@close,ts_rank(@volume,13),21,0.382),ts_filter_top_ratio(imbalance(@high,@low),@volume,21,0.382))"
# 反身性v4：38.2%量价强势股 - 同比例多空失衡股。黄金比例动态平衡策略,20240101,20250301,1m,30m,30,2025-04-21 10:22:09
# -0.0636,-2.4784,1.9318,-1.7072,False,
# expression = "ts_zscore(divide(ts_gammaalpha(@close,20),ts_gammabeta(@close,20)),150)"

# expression = "ts_accelerate(ts_ret(@volume,1),5)"  # Factor expression
# expression = "ts_zscore(ts_wmean(@close,@volume,30),150)"
expression = "ts_zscore(ts_rank(@close,150),150)"  # Factor expression
reason = "标准化价格"  # Reason for the factor expression

# 所有日期都是左闭右闭区间
# 原始k线数据和因子回测起止时间
start_date = "20230101"  # Start date
end_date = "20240101"  # End date

# 是否在回测时就下载因子数据并检查因子表达式与现有因子表达式的相关性
check_corr_within_bt = False

# 是否在同步因子数据时过滤标记为删除的因子
filter_deleted = False

# 下载数据时是否强制重新下载,即使文件已经存在;用于文件格式/内容改变时
# k线或者因子数据
force_download = False

# 接受的因子表达式与现有因子表达式的相关性阈值
correlation_threshold = 0.7

# 因子值和相互相关性计算,是左闭右闭区间
# 对于有效因子，数据存储起始时间.不能太长,主要是把因子值提前计算存储，快速验证相关性
factor_start_date = "20230101"  # Start date
# 有效因子存储结束时间
factor_end_date = "20250401"  # End date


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

# ----------------------------------------------------------------------
# for training
# 训练数据的起始时间

train_symbols = [
    "DOGE/USDT",
]
# 最长
# train_start_date = "20230101"  # Start date
# train_end_date = "20230501"  # End date

train_start_date = "20240101"  # Start date
# 训练数据的结束时间
train_end_date = "20240330"  # End date

target_symbol = "DOGE/USDT"  # Target symbol for training


# 模型设计
# Label特征选取
# Label信号的最低收益率限制
min_return = 0.01
# Label信号发出到最大收益期间，允许的最大亏损限制
max_loss = 0.002

# 交易策略
# 开仓

# 最小置信度
min_probability = 0.5
# 最少连续信号出现的次数
min_signal_count = 2

# 最小开仓时间间隔
min_signal_interval = 5


# 平仓
# 强制止损限制，开仓后损失超过该限制则平仓
max_drawdown = 1
# 止盈限制,

# 某个仓位到达止盈限制后，平仓
take_profit = 1

# 最大持仓时间,到达最大持仓时间后还没有止盈或止损，则强制平仓
max_hold_time = 30  # 30 minutes

eval_start_date = "20240101"  # Start date
eval_end_date = "20240131"  # End date
