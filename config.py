# datadir = "/root/code/data/"
# diskdir = "/home/yin"
diskdir = "/home/yin/data"
datadir = f"{diskdir}/crypto_data"

repositorydir = "/home/yin/code/agent/factor_tree_server"
# repositorydir = "/root/code/factor_tree_server"

logdir = f"{repositorydir}/logs"
cachedir = f"{diskdir}/.cache"
# cachedir = f"{repositorydir}/.cache"

# ----------------------------------------------------------------------
# for backtest
# 因子值表达式路径
# normalized_features_file_path = (
#     f"{repositorydir}/features/cross_session_features_filtered.csv"
# )
normalized_features_file_path = (
    f"{repositorydir}/features/normalized_filtered_features_train.csv"
)

# normalized_features_file_path = f"{repositorydir}/features/single_feature.csv"
gen_normalized_features_file_path = (
    f"{repositorydir}/features/gen_normalized_features.csv"
)
filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"
feature_file_path = f"{repositorydir}/features/rankic_features.csv"
# feature_file_path = f"{repositorydir}/features/features.csv"

featuresdir = f"{repositorydir}/features"
feature_seg_file_path = f"{repositorydir}/features/features_seg.csv"


# 代理地址，方便国内访问Binance接口
# windows wsl
# proxy_url = "http://172.29.80.1:7890"
# proxy_url = "http://172.19.144.1:7890"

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
    # "BTCUSDT",
    # "ETHUSDT",
    # "BNBUSDT",
    # "XRPUSDT",
    "DOGEUSDT",
    # "SOLUSDT",
    # "ADAUSDT",
    # "TRXUSDT",
    # "DOTUSDT",
    # "LTCUSDT",
    # "AVAXUSDT",
    # "UNIUSDT",
    # "LINKUSDT",
    # "ATOMUSDT",
    # "ETCUSDT",
    # "FILUSDT",
    # "1000SHIBUSDT",
]
symbol_weights = {
    "ETHUSDT": 1.0,
    "BTCUSDT": 1.0,
    "BNBUSDT": 1.0,
    "XRPUSDT": 1.0,
    "DOGEUSDT": 1.0,
    "SOLUSDT": 1.0,
    "ADAUSDT": 1.0,
    "TRXUSDT": 1.0,
    "DOTUSDT": 1.0,
    "LTCUSDT": 1.0,
    "AVAXUSDT": 1.0,
    "UNIUSDT": 1.0,
    "LINKUSDT": 1.0,
    "ATOMUSDT": 1.0,
    "ETCUSDT": 1.0,
    "FILUSDT": 1.0,
    "1000SHIBUSDT": 1.0,
}


plot_output_dir = f"{repositorydir}/plots"

market = "binance"  # 交易所
market_type = "futures"  # 交易类型,futures或者spot

# 是否采用时序IC，True为采用时序RankIC，False为采用截面RankIC
timeserise_ic = True
rank_ic = False  # 是否采用RankIC

expression = "ts_zscore(divide(subtract(ts_ema(@close,8),ts_ema(@close,30)),ts_std(@close,30)),10000)"
# expression = "ts_zscore(divide(subtract(ts_ema(@close,8),ts_ema(@close,30)),ts_std(@close,30)),10000)"
# expression = "ts_rsi(@close,30)"
reason = "test"

# 标准化时回看窗口大小
normalize_function = "ts_zscore"  # 标准化函数
normalize_window = 10000
auto_normalize = False  # 是否自动标准化因子值
# generate_feature_windows = [15, 30]  # 生成特征的窗口大小

# 所有日期都是左闭右闭区间
# 原始k线数据和因子回测起止时间
start_date = "20221201"  # Start date
end_date = "20250501"  # End date

# 如果有之前的错误缓存，可以把上一个月的缓存目录给删掉
# 202106-202506
start_month = "202301"  #
end_month = "202507"  #

factor_start_month = "202107"  # Start date
factor_end_month = "202506"  # End date

# 最大线程数
max_workers = 12

# 是否在回测时就下载因子数据并检查因子表达式与现有因子表达式的相关性
check_corr_within_bt = False

# limit download rate,to avoid hitting API limits
limit_download_speed = 1  # sleep 1 seconds

# 是否在同步因子数据时过滤标记为删除的因子
filter_deleted = True

# 下载数据时是否强制重新下载,即使文件已经存在;用于文件格式/内容改变时
# k线或者因子数据
force_download = False

# 接受的因子表达式与现有因子表达式的相关性阈值
correlation_threshold = 0.3

# NOTE:如果需要dump因子数据，且其中有一部分日期的因子数据已经存在，
# 则需要在dump结束之后，从这些开始日期，重新强制dump一段时间，
# 目的是把前面刚下载的缓存计算上，保证因子值一致,只要是dump超过因子归一化window长度就行，
# 如果window为10000的话，则再下载七天的数据即可(10000/(60*24)=6.94)


# 下载日志
# 1.0427 20231220-20250301

# 因子值和相互相关性计算,是左闭右闭区间
# factor_start_date = "20231220"  # Start date
# factor_start_date = "20250501"  # Start date
# 出问题,241220-250101的因子数据需要重新下载
# factor_start_date = "20231201"  # Start date
# factor_end_date = "20250501"  # End date


# factor_start_month = "202407"  # Start date
# factor_end_month = "202506"  # End date

# 固定每个月的01号 保存上一个月的checkpoint
# 以后生成新数据也必须从01开始重新计算

# 回测数据频率
frequency = "1m"  # Time frequency

train_frequency = "1m"
# 回测预测收益率的频率
ret_frequency = "30m"  # Return frequency

# 因子收益率分层层数,例如segregate_num=5时，因子值前20%和后20%的收益率会被计算出来
segregate_num = 10

# backtest
# 每次计算因子IC的时间间隔
# bt_interval_days = 60  # compute ic for each interval
bt_interval_months = 30

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv

generate_feature_windows = []  # 生成特征的窗口大小
generate_beta = False  # 是否生成beta因子

# ----------------------------------------------------------------------
# for training
# 训练数据的起始时间

train_symbols = [
    "DOGEUSDT",
    "BTCUSDT",
    "ETHUSDT",
    # "BNBUSDT",
    # "XRPUSDT",
]
target_symbol = "DOGEUSDT"  # Target symbol for training

# 滚动训练的起始时间
train_start_month = "202107"  # Start date
# 滚动训练的结束时间
train_end_month = "202506"  # End date

# 一次训练的batch大小
# train_batch_months = 12
# # 一次训练的测试集大小
# test_batch_months = 12
test_months = 1

random_state = 42

train_size = 0.8  # 训练集占比

meta_threshold = 0.1  # meta模型的阈值


replace_nan_feature = True  # 是否替换nan特征值

model_feature_path = normalized_features_file_path
# model_feature_path = f"{repositorydir}/features/normalized_filtered_features.csv"
# model_feature_path = f"{repositorydir}/features/single_feature.csv"

# 交易成本
transaction_cost = 0.0002  # Transaction cost

# 模型设计

# 分类Label特征选取
# Label信号的最低收益率限制
min_return = 0.01
min_returns = [0.01]  # 最低收益率限制列表
# Label信号发出到最大收益期间，允许的最大亏损限制
max_loss = 0.01

binary_direction = "bull"  # 单向预测的label方向

# 回归:label就是30分钟收益率


# 开仓

# 分类
# 最小置信度
min_probability = 0.38
max_probability = 0.45
use_strategy = "s3"  # 策略名称
# 最少连续信号出现的次数
min_signal_count = 1

# 回归:
# 最小期望收益率
# min_return = 0.01

# 最小开仓和加仓时间间隔
min_signal_interval = 5
# ts_zscore(multiply(relu(subtract(ts_max(@high,20),multiply(@close,1.03))),relu(subtract(ts_mean(@volume,5),multiply(ts_mean(@volume,30),0.7)))),10000)

# min_additional_return = min_return / 2
min_additional_return = 0

only_direct = "short"  # long short both

# 平仓
# 强制止损限制，开仓后损失超过该限制则平仓
max_drawdown = 0.01
# 止盈限制,
# 某个仓位到达止盈限制后，平仓
take_profit = 0.01

# 最大持仓时间,到达最大持仓时间后还没有止盈或止损，则强制平仓
max_hold_time = 30  # 30 minutes
# eval_start_date = "20250217"  # Start date
# eval_end_date = "20250430"  # End date
eval_start_month = "202410"  # Start date
eval_end_month = "202504"  # End date

modeldir = f"{repositorydir}/model/current_model"
validatedir = "/home/yin/code/agent/factor_tree_server/model/current_model/lgbm_finance_20250531_231656"


# symbols = [
#     "BTC/USDT",
#     "RLC/USDT",
#     "MKR/USDT",
#     "SNX/USDT",
#     "DOT/USDT",
#     "DEFI/USDT",
#     "YFI/USDT",
#     "CRV/USDT",
#     "TRB/USDT",
#     "RUNE/USDT",
#     "SUSHI/USDT",
#     "EGLD/USDT",
#     "SOL/USDT",
#     "ICX/USDT",
#     "STORJ/USDT",
#     "UNI/USDT",
#     "AVAX/USDT",
#     "ENJ/USDT",
#     "FLM/USDT",
#     "KSM/USDT",
#     "NEAR/USDT",
#     "FIL/USDT",
#     "RSR/USDT",
#     "LRC/USDT",
#     "BEL/USDT",
#     "AXS/USDT",
#     "ALPHA/USDT",
#     "ZEN/USDT",
#     "BAND/USDT",
#     "KAVA/USDT",
#     "AAVE/USDT",
#     "DOGE/USDT",
#     "ETH/USDT",
#     "BCH/USDT",
#     "XRP/USDT",
#     "LTC/USDT",
#     "TRX/USDT",
#     "ETC/USDT",
#     "LINK/USDT",
#     "SXP/USDT",
#     "XLM/USDT",
#     "ADA/USDT",
#     "XMR/USDT",
#     "ZEC/USDT",
#     "XTZ/USDT",
#     "BNB/USDT",
#     "DASH/USDT",
#     "ONT/USDT",
#     "COMP/USDT",
#     "ZRX/USDT",
#     "KNC/USDT",
#     "ATOM/USDT",
#     "ALGO/USDT",
#     "THETA/USDT",
#     "ZIL/USDT",
#     "QTUM/USDT",
#     "NEO/USDT",
#     "VET/USDT",
#     "BAT/USDT",
#     "IOTA/USDT",
#     "IOST/USDT",
#     "SKL/USDT",
#     "GRT/USDT",
#     "1INCH/USDT",
#     "SAND/USDT",
#     "CHZ/USDT",
#     "ANKR/USDT",
#     "RVN/USDT",
#     "SFP/USDT",
#     "COTI/USDT",
#     "CHR/USDT",
#     "MANA/USDT",
#     "ALICE/USDT",
#     "GTC/USDT",
#     "HBAR/USDT",
#     "ONE/USDT",
#     "DENT/USDT",
#     "CELR/USDT",
#     "HOT/USDT",
#     "MTL/USDT",
#     "OGN/USDT",
#     "NKN/USDT",
#     "1000SHIB/USDT",
#     "BAKE/USDT",
#     "BTCDOM/USDT",
#     "MASK/USDT",
#     "ICP/USDT",
#     "IOTX/USDT",
#     "C98/USDT",
#     "ATA/USDT",
#     "DYDX/USDT",
#     "1000XEC/USDT",
#     "GALA/USDT",
#     "CELO/USDT",
#     "AR/USDT",
#     "ARPA/USDT",
#     "CTSI/USDT",
#     "LPT/USDT",
#     "ENS/USDT",
#     "PEOPLE/USDT",
#     "ROSE/USDT",
#     "DUSK/USDT",
#     "FLOW/USDT",
#     "IMX/USDT",
#     "API3/USDT",
#     "GMT/USDT",
#     "APE/USDT",
#     "WOO/USDT",
#     "JASMY/USDT",
#     "OP/USDT",
#     "INJ/USDT",
#     "STG/USDT",
#     "SPELL/USDT",
#     "1000LUNC/USDT",
#     "LUNA2/USDT",
#     "LDO/USDT",
#     "APT/USDT",
#     "QNT/USDT",
#     "FET/USDT",
#     "HOOK/USDT",
#     "FXS/USDT",
#     "MAGIC/USDT",
#     "T/USDT",
#     "HIGH/USDT",
#     "MINA/USDT",
#     "ASTR/USDT",
#     "PHB/USDT",
#     "GMX/USDT",
#     "CFX/USDT",
#     "STX/USDT",
#     "ACH/USDT",
#     "SSV/USDT",
#     "CKB/USDT",
#     "PERP/USDT",
#     "TRU/USDT",
#     "LQTY/USDT",
#     "USDC/USDT",
#     "ID/USDT",
#     "ARB/USDT",
#     "JOE/USDT",
#     "TLM/USDT",
#     "LEVER/USDT",
#     "RDNT/USDT",
#     "HFT/USDT",
#     "XVS/USDT",
#     "BLUR/USDT",
#     "EDU/USDT",
#     "SUI/USDT",
#     "1000PEPE/USDT",
#     "1000FLOKI/USDT",
#     "UMA/USDT",
#     "NMR/USDT",
#     "MAV/USDT",
#     "XVG/USDT",
#     "WLD/USDT",
#     "PENDLE/USDT",
#     "ARKM/USDT",
#     "AGLD/USDT",
#     "YGG/USDT",
#     "DODOX/USDT",
#     "BNT/USDT",
#     "OXT/USDT",
#     "SEI/USDT",
#     "CYBER/USDT",
#     "HIFI/USDT",
#     "ARK/USDT",
#     "BICO/USDT",
#     "BIGTIME/USDT",
#     "WAXP/USDT",
#     "BSV/USDT",
#     "RIF/USDT",
#     "GAS/USDT",
#     "POLYX/USDT",
#     "POWR/USDT",
#     "TIA/USDT",
#     "CAKE/USDT",
#     "MEME/USDT",
#     "TWT/USDT",
#     "TOKEN/USDT",
#     "ORDI/USDT",
#     "STEEM/USDT",
#     "ILV/USDT",
#     "NTRN/USDT",
#     "KAS/USDT",
#     "BEAMX/USDT",
#     "PYTH/USDT",
#     "1000BONK/USDT",
#     "SUPER/USDT",
#     "USTC/USDT",
#     "ONG/USDT",
#     "ETHW/USDT",
#     "JTO/USDT",
#     "1000SATS/USDT",
#     "AUCTION/USDT",
#     "1000RATS/USDT",
#     "ACE/USDT",
#     "MOVR/USDT",
#     "NFP/USDT",
# ]

# train_symbols = symbols

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{logdir}/factor_tree.log"),
    ],
)
