# diskdir = "/home/yin/data"
diskdir = "/mnt/nas/yinqiang"
datadir = f"{diskdir}/crypto_data"

repositorydir = "/home/yinqiang/code/factor_tree_server"
# repositorydir = "/home/yin/code/agent/factor_tree_server"

logdir = f"{repositorydir}/logs"
cachedir = f"{diskdir}/.cache"
outputdir = f"{repositorydir}/output"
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
saved_factors = f"{repositorydir}/features/saved_factors.csv"
all_factors = f"{repositorydir}/features/all_factors.csv"

filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"
feature_file_path = f"{repositorydir}/features/rankic_features.csv"

featuresdir = f"{repositorydir}/features"
feature_seg_file_path = f"{repositorydir}/features/features_seg.csv"


# 代理地址，方便国内访问Binance接口
# windows wsl
# proxy_url = "http://172.19.144.1:7890"

# ubuntu
proxy_url = "http://127.0.0.1:7890"

# cta五大因子
# 基差因子
# 时序动量趋势因子
# 偏度因子
# 突破因子
# 反转因子
symbols = [
    "BTCUSDT",
    "ETHUSDT",
    # "BNBUSDT",
    # "SOLUSDT",
    # "XRPUSDT",
    # "DOGEUSDT",
    # "ADAUSDT",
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


market = "binance"  # 交易所
market_type = "futures"  # 交易类型,futures或者spot

# 是否采用时序IC，True为采用时序RankIC，False为采用截面RankIC
timeserise_ic = True
rank_ic = False  # 是否采用RankIC

# 因子组合回看窗口大小
valid_frequencies = [
    1,  # 1分钟
    5,  # 5分钟
    10,  # 10分钟
    20,  # 20分钟
    30,  # 30分钟
    60,  # 1小时
    240,  # 4小时
    1440,  # 一天
    1440 * 7,  # 一周
    1440 * 30,  # 一个月
]

expression = "ts_demeanmax(ts_mean(-@huge_amt_imb,20),10080)"
expression = "relu(0.5-ts_rsi(@close,20))"
# expression = "ts_demeanmax(positive(0.5-ts_rsi(@close,20)),100800)"
expression = "minus(ts_mean(@large_amt_imb,20))"
expression = "ts_zscore(-ts_accelerate(@close,5),60)"
expression = "relu(minus(ts_zscore(@close,60)))"
expression = "multiply(minus(@p_acorr),ts_rank(ts_std(ts_mom(@ret_oc,10),30),240))"
# expression = "ts_zscore(subtract(@vwap,@twap),10)"
expression = "multiply(ts_accelerate(@p_impact,20),ts_kurt(@hl_spread_pct,60))"
expression = "ts_rms(@high,30)"
expression = "divide(ts_std(@tiny_amt,30),ts_mean(@tiny_amt,30))"
expression = "minus(imbalance(@buy_vol,@sell_vol))"
expression = "multiply(ts_accelerate(@p_impact,20),ts_kurt(@hl_spread_pct,60))"
expression = "ts_rank(multiply(multiply(minus(@p_acorr),@ret_rv),ts_mom(@tps,10)),240)"
expression = "minus(ts_rankcorr(@ret_oc,@ret_rv,30))"
expression = "minus(imbalance(ts_sum(@buy_vol,5),ts_sum(@sell_vol,5)))"
expression = "less(@volume, if(ts_ols_beta(@large_amt_imb, @low, 120) > 0, (@close * @sell_amt), if(@amount > 0, @p_acorr, @high)))"
expression = "greater(@amihud_illq,sign(@p_acorr))"
expression = "ts_zscore(@ret_rv_mom_120,10)"
reason = "test"
# 回测数据频率,以及调仓频率
frequency = "1m"  # Time frequency

# 调仓频率
reb_frequency = "1m"
# 回测预测收益率的频率
ret_frequency = "5m"  # Return frequency

draw = False
min_sharpe = 2.0


# 标准化时回看窗口大小
normalize_function = "ts_demeanmax"  # 标准化函数
normalize_window = 24 * 60 * 7
auto_normalize = False  # 是否自动标准化因子值

# 所有日期都是左闭右闭区间
# 原始k线数据和因子回测起止时间
start_date = "20221201"  # Start date
end_date = "20250501"  # End date

# 如果有之前的错误缓存，可以把上一个月的缓存目录给删掉
# 202106-202506
start_month = "202301"  #
end_month = "202507"  #

factor_start_month = "202301"  # Start date
factor_end_month = "202412"  # End date

# 最大线程数
max_workers = 30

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

train_frequency = "1m"

# 因子收益率分层层数,例如segregate_num=5时，因子值前20%和后20%的收益率会被计算出来
segregate_num = 10

# backtest
# 每次计算因子IC的时间间隔
# bt_interval_days = 60  # compute ic for each interval
bt_interval_months = 1

# downloading and reading data
data_format = "parquet"  # Data format for saving, parquet or csv

generate_feature_windows = []  # 生成特征的窗口大小
generate_beta = False  # 是否生成beta因子

# ----------------------------------------------------------------------
# for training
# 训练数据的起始时间

train_symbols = [
    # "DOGEUSDT",
    "BTCUSDT",
    # "ETHUSDT",
    # "BNBUSDT",
    # "XRPUSDT",
]
target_symbol = "BTCUSDT"  # Target symbol for training

# 滚动训练的起始时间
train_start_month = "202301"  # Start date
# 滚动训练的结束时间
train_end_month = "202301"  # End date

# 一次训练的batch大小
# train_batch_months = 12
# # 一次训练的测试集大小
# test_batch_months = 12
test_months = 1

random_state = 42

train_size = 0.8  # 训练集占比

meta_threshold = 0.1  # meta模型的阈值


replace_nan_feature = True  # 是否替换nan特征值

model_feature_path = saved_factors
# model_feature_path = f"{repositorydir}/features/normalized_filtered_features.csv"
# model_feature_path = f"{repositorydir}/features/single_feature.csv"

# 交易成本
transaction_cost = 0.0002  # Transaction cost

# 模型设计
# 分类Label特征选取
# Label信号的最低收益率限制
min_return = 0.015
min_returns = [0.015]  # 最低收益率限制列表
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
max_drawdown = 0.001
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


symbol = [
    "BTCUSDT",
    "RLCUSDT",
    "MKRUSDT",
    "SNXUSDT",
    "DOTUSDT",
    "DEFIUSDT",
    "YFIUSDT",
    "CRVUSDT",
    "TRBUSDT",
    "RUNEUSDT",
    "SUSHIUSDT",
    "EGLDUSDT",
    "SOLUSDT",
    "ICXUSDT",
    "STORJUSDT",
    "UNIUSDT",
    "AVAXUSDT",
    "ENJUSDT",
    "FLMUSDT",
    "KSMUSDT",
    "NEARUSDT",
    "FILUSDT",
    "RSRUSDT",
    "LRCUSDT",
    "BELUSDT",
    "AXSUSDT",
    "ALPHAUSDT",
    "ZENUSDT",
    "BANDUSDT",
    "KAVAUSDT",
    "AAVEUSDT",
    "DOGEUSDT",
    "ETHUSDT",
    "BCHUSDT",
    "XRPUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "ETCUSDT",
    "LINKUSDT",
    "SXPUSDT",
    "XLMUSDT",
    "ADAUSDT",
    "XMRUSDT",
    "ZECUSDT",
    "XTZUSDT",
    "BNBUSDT",
    "DASHUSDT",
    "ONTUSDT",
    "COMPUSDT",
    "ZRXUSDT",
    "KNCUSDT",
    "ATOMUSDT",
    "ALGOUSDT",
    "THETAUSDT",
    "ZILUSDT",
    "QTUMUSDT",
    "NEOUSDT",
    "VETUSDT",
    "BATUSDT",
    "IOTAUSDT",
    "IOSTUSDT",
    "SKLUSDT",
    "GRTUSDT",
    "1INCHUSDT",
    "SANDUSDT",
    "CHZUSDT",
    "ANKRUSDT",
    "RVNUSDT",
    "SFPUSDT",
    "COTIUSDT",
    "CHRUSDT",
    "MANAUSDT",
    "ALICEUSDT",
    "GTCUSDT",
    "HBARUSDT",
    "ONEUSDT",
    "DENTUSDT",
    "CELRUSDT",
    "HOTUSDT",
    "MTLUSDT",
    "OGNUSDT",
    "NKNUSDT",
    "1000SHIBUSDT",
    "BAKEUSDT",
    "BTCDOMUSDT",
    "MASKUSDT",
    "ICPUSDT",
    "IOTXUSDT",
    "C98USDT",
    "ATAUSDT",
    "DYDXUSDT",
    "1000XECUSDT",
    "GALAUSDT",
    "CELOUSDT",
    "ARUSDT",
    "ARPAUSDT",
    "CTSIUSDT",
    "LPTUSDT",
    "ENSUSDT",
    "PEOPLEUSDT",
    "ROSEUSDT",
    "DUSKUSDT",
    "FLOWUSDT",
    "IMXUSDT",
    "API3USDT",
    "GMTUSDT",
    "APEUSDT",
    "WOOUSDT",
    "JASMYUSDT",
    "OPUSDT",
    "INJUSDT",
    "STGUSDT",
    "SPELLUSDT",
    "1000LUNCUSDT",
    "LUNA2USDT",
    "LDOUSDT",
    "APTUSDT",
    "QNTUSDT",
    "FETUSDT",
    "HOOKUSDT",
    "FXSUSDT",
    "MAGICUSDT",
    "TUSDT",
    "HIGHUSDT",
    "MINAUSDT",
    "ASTRUSDT",
    "PHBUSDT",
    "GMXUSDT",
    "CFXUSDT",
    "STXUSDT",
    "ACHUSDT",
    "SSVUSDT",
    "CKBUSDT",
    "PERPUSDT",
    "TRUUSDT",
    "LQTYUSDT",
    "USDCUSDT",
    "IDUSDT",
    "ARBUSDT",
    "JOEUSDT",
    "TLMUSDT",
    "LEVERUSDT",
    "RDNTUSDT",
    "HFTUSDT",
    "XVSUSDT",
    "BLURUSDT",
    "EDUUSDT",
    "SUIUSDT",
    "1000PEPEUSDT",
    "1000FLOKIUSDT",
    "UMAUSDT",
    "NMRUSDT",
    "MAVUSDT",
    "XVGUSDT",
    "WLDUSDT",
    "PENDLEUSDT",
    "ARKMUSDT",
    "AGLDUSDT",
    "YGGUSDT",
    "DODOXUSDT",
    "BNTUSDT",
    "OXTUSDT",
    "SEIUSDT",
    "CYBERUSDT",
    "HIFIUSDT",
    "ARKUSDT",
    "BICOUSDT",
    "BIGTIMEUSDT",
    "WAXPUSDT",
    "BSVUSDT",
    "RIFUSDT",
    "GASUSDT",
    "POLYXUSDT",
    "POWRUSDT",
    "TIAUSDT",
    "CAKEUSDT",
    "MEMEUSDT",
    "TWTUSDT",
    "TOKENUSDT",
    "ORDIUSDT",
    "STEEMUSDT",
    "ILVUSDT",
    "NTRNUSDT",
    "KASUSDT",
    "BEAMXUSDT",
    "PYTHUSDT",
    "1000BONKUSDT",
    "SUPERUSDT",
    "USTCUSDT",
    "ONGUSDT",
    "ETHWUSDT",
    "JTOUSDT",
    "1000SATSUSDT",
    "AUCTIONUSDT",
    "1000RATSUSDT",
    "ACEUSDT",
    "MOVRUSDT",
    "NFPUSDT",
]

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
