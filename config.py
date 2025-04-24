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

expression = (
    "divide(ts_sum(multiply(ts_ret(@close,5),ts_ema(@volume,30)),30),ts_std(@close,30))"
)
reason = "量价动量优化：30日EMA成交量加权的5日收益累计，波动率调整。加入成交量平滑处理"

# 所有日期都是左闭右闭区间
# 原始k线数据和因子回测起止时间
start_date = "20230101"  # Start date
end_date = "20250401"  # End date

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

train_start_date = "20230101"  # Start date
# 训练数据的结束时间
train_end_date = "20230301"  # End date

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
min_signal_count = 3

# 最大持仓数量,同时持有的仓位数量
max_position = 5

# 平仓
# 强制止损限制，开仓后损失超过该限制则平仓
max_drawdown = 0.002
# 止盈限制,
# 到达止盈限制的一半后，如果信号还是同向，则加仓一倍。
# 如果预期不会涨，就平一半
# 到达止盈限制后，平仓
take_profit = 0.01

# 最大持仓时间,到达最大持仓时间后还没有止盈或止损，则强制平仓
max_hold_time = 30  # 30 minutes

eval_start_date = "20240101"  # Start date
eval_end_date = "20240301"  # End date
