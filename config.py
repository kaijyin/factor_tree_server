diskdir = "/media/yin/Fanxiang7702TB1"
datadir = f"{diskdir}/crypto_data"

repositorydir = "/home/yin/code/agent/factor_tree_server"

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
saved_factors_cs = f"{repositorydir}/features/saved_factors_cs.csv"
saved_factors_cs_with_large = (
    f"{repositorydir}/features/saved_factors_cs _with_large_for_model.csv"
)
new_saved_factors_cs = f"{repositorydir}/features/new_saved_factors_cs.csv"
llm_saved_factors_cs = f"{repositorydir}/features/llm_saved_factors_cs.csv"
all_factors = f"{repositorydir}/features/all_factors.csv"
all_factors_cs = f"{repositorydir}/features/all_factors_cs.csv"
all_llm_factors_cs = f"{repositorydir}/features/all_llm_factors_cs.csv"

filtered_features_file_path = f"{repositorydir}/features/filtered_features.csv"
feature_file_path = f"{repositorydir}/features/rankic_features.csv"
symbols_file_path = f"{repositorydir}/symbols/bn_okx_symbols.csv"
binance_symbols_file_path = f"{repositorydir}/symbols/binance_symbols.csv"
okx_symbols_file_path = f"{repositorydir}/symbols/okx_symbols.csv"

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
    "1000SHIBUSDT",
    "1000PEPEUSDT",
    # "DOGEUSDT",
    # "BTCUSDT",
    # "ETHUSDT",
    # "BNBUSDT",
    # "SOLUSDT",
    # "XRPUSDT",
    # "ADAUSDT",
    # "DOTUSDT",
    # "LTCUSDT",
    # "AVAXUSDT",
    # "UNIUSDT",
    # "LINKUSDT",
    # "ATOMUSDT",
    # "ETCUSDT",
    # "FILUSDT",
]


market = "binance"  # 交易所 binance or okx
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
expression = "(@minp_240 / (ts_sum(@huge_amt_rt_5, 240) * ((log1p(ts_wstd(@huge_amt_imb, @ret_rv_mom_120, 120)) / ts_mom(relu(@large_cnt_rt_30), 10)) / @minp_240)))"
expression = "minus(ts_max(@price_ret_60, 60))"
expression = "(ts_wstd(@price_ret_240, @price_ret_120, 30) / minus(@minp_60))"
expression = "minus(ts_sum(@large_cnt_rt_10, 240))"
expression = "minus(imbalance(@buy_vol,@sell_vol))"
expression = "-ts_corr(ts_rsi(@highlow_60, 120), ts_std(@amt_imb_10, 20), 120)"
expression = "minus(divide(ts_mean(@large_cnt,30),ts_mean(@small_cnt,30)))"
# expression = "ts_rsi(@close, 60) * ts_mean(@amt_imb, 30)"
# expression = "-ts_sum(ts_ret(@close,120),30)"
reason = "test"
# 回测数据频率,以及调仓频率
frequency = "1m"  # Time frequency

field_frequency = "1m"

# 调仓频率
reb_frequency = "1m"
# 回测预测收益率的频率
ret_frequency = "2h"  # Return frequency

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
start_month = "202401"  #
end_month = "202412"  #

factor_start_month = "202405"
factor_end_month = "202503"

# 最大线程数
max_workers = 11

# 是否在回测时就下载因子数据并检查因子表达式与现有因子表达式的相关性
check_corr_within_bt = False

# limit download rate,to avoid hitting API limits
limit_download_speed = 1  # sleep 1 seconds

# 是否在同步因子数据时过滤标记为删除的因子
filter_deleted = False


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


cs_symbols = [
    "ETHUSDT",
    "BTCUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "AVAXUSDT",
    "SUIUSDT",
    "1000PEPEUSDT",
    "ENAUSDT",
    "ADAUSDT",
    "TWTUSDT",
    "WLDUSDT",
    "LINKUSDT",
    "NEARUSDT",
    "WIFUSDT",
    "DOTUSDT",
    "AEVOUSDT",
    "LTCUSDT",
    "WUSDT",
    "CAKEUSDT",
    "ARBUSDT",
    "1000BONKUSDT",
    "EDUUSDT",
    "APTUSDT",
    "DYDXUSDT",
    "BCHUSDT",
    "AAVEUSDT",
    "TRXUSDT",
    "OPUSDT",
    "FILUSDT",
    "CRVUSDT",
    "ONDOUSDT",
    "UNIUSDT",
    "ETHFIUSDT",
    "ETCUSDT",
    "HIFIUSDT",
    "HBARUSDT",
    "TIAUSDT",
    "XLMUSDT",
    "LDOUSDT",
    "SEIUSDT",
    "1000SHIBUSDT",
    "HOOKUSDT",
    "PYTHUSDT",
    "TAOUSDT",
    "SKLUSDT",
    "MEMEUSDT",
    "GALAUSDT",
    "ATOMUSDT",
    "FETUSDT",
    "TONUSDT",
    "INJUSDT",
    "C98USDT",
    "IMXUSDT",
    "JUPUSDT",
    "PERPUSDT",
    "AUCTIONUSDT",
    "1000FLOKIUSDT",
    "GMXUSDT",
    "RONINUSDT",
    "PENDLEUSDT",
    "IDUSDT",
    "NMRUSDT",
    "SFPUSDT",
    "OMNIUSDT",
    "BAKEUSDT",
    "ORDIUSDT",
    "OMUSDT",
    "CFXUSDT",
    "ALGOUSDT",
    "ARKMUSDT",
    "ICPUSDT",
    "TRBUSDT",
    "JTOUSDT",
    "STRKUSDT",
    "BOMEUSDT",
    "VETUSDT",
    "SAGAUSDT",
    "CYBERUSDT",
    "APEUSDT",
    "AIUSDT",
    "ENSUSDT",
    "USDCUSDT",
    "SANDUSDT",
    "MAVUSDT",
    "ARUSDT",
    "XMRUSDT",
    "XVSUSDT",
    "YGGUSDT",
    "MAGICUSDT",
    "1000SATSUSDT",
    "MANAUSDT",
    "ALPHAUSDT",
    "ROSEUSDT",
    "SNXUSDT",
    "WOOUSDT",
    "PEOPLEUSDT",
    "CELOUSDT",
    "KAVAUSDT",
]

# since 20240501
cs_symbols_240501_full = [
    "ETHUSDT",
    "BTCUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "HIFIUSDT",
    "AVAXUSDT",
    "SUPERUSDT",
    "SUIUSDT",
    "LINKUSDT",
    "ENAUSDT",
    "1000PEPEUSDT",
    "ADAUSDT",
    "WLDUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "NEARUSDT",
    "WIFUSDT",
    "SNXUSDT",
    "AAVEUSDT",
    "BAKEUSDT",
    "ETHFIUSDT",
    "BCHUSDT",
    "ARBUSDT",
    "CRVUSDT",
    "ZECUSDT",
    "1000BONKUSDT",
    "1000SATSUSDT",
    "FILUSDT",
    "SKLUSDT",
    "TRXUSDT",
    "UNIUSDT",
    "APTUSDT",
    "TIAUSDT",
    "XLMUSDT",
    "1000SHIBUSDT",
    "LDOUSDT",
    "AEVOUSDT",
    "TAOUSDT",
    "ONDOUSDT",
    "SEIUSDT",
    "HBARUSDT",
    "OPUSDT",
    "ETCUSDT",
    "WUSDT",
    "NMRUSDT",
    "INJUSDT",
    "GALAUSDT",
    "FETUSDT",
    "OMUSDT",
    "ATOMUSDT",
    "TONUSDT",
    "ZENUSDT",
    "IMXUSDT",
    "ORDIUSDT",
    "PENDLEUSDT",
    "PYTHUSDT",
    "JUPUSDT",
    "CAKEUSDT",
    "ICPUSDT",
    "CFXUSDT",
    "1000FLOKIUSDT",
    "DYDXUSDT",
    "ENSUSDT",
    "ALGOUSDT",
    "TWTUSDT",
    "MEMEUSDT",
    "BOMEUSDT",
    "APEUSDT",
    "XMRUSDT",
    "SANDUSDT",
    "USDCUSDT",
    "YGGUSDT",
    "WOOUSDT",
    "STRKUSDT",
    "LRCUSDT",
    "ARKMUSDT",
    "YFIUSDT",
    "JTOUSDT",
    "MAVUSDT",
    "TRBUSDT",
    "VETUSDT",
    "AXSUSDT",
    "REZUSDT",
    "KSMUSDT",
    "QNTUSDT",
    "KAVAUSDT",
    "RLCUSDT",
    "MANAUSDT",
    "RUNEUSDT",
    "PEOPLEUSDT",
    "FLOWUSDT",
    "BLURUSDT",
    "RVNUSDT",
    "THETAUSDT",
    "LQTYUSDT",
    "STXUSDT",
    "LPTUSDT",
    "ARUSDT",
    "MAGICUSDT",
    "ALICEUSDT",
    "KASUSDT",
    "XTZUSDT",
    "SUSHIUSDT",
    "NEOUSDT",
    "API3USDT",
    "IDUSDT",
    "COMPUSDT",
    "STGUSDT",
    "GRTUSDT",
    "DASHUSDT",
    "CHZUSDT",
    "EDUUSDT",
    "EGLDUSDT",
    "SFPUSDT",
    "GMXUSDT",
    "MASKUSDT",
    "HOOKUSDT",
    "ALTUSDT",
    "CELOUSDT",
    "RSRUSDT",
    "ACHUSDT",
    "BTCDOMUSDT",
    "CTSIUSDT",
    "SAGAUSDT",
    "GMTUSDT",
    "1000LUNCUSDT",
    "ROSEUSDT",
    "IOTAUSDT",
    "CYBERUSDT",
    "ZRXUSDT",
    "JASMYUSDT",
    "QTUMUSDT",
    "AUCTIONUSDT",
    "SSVUSDT",
    "XAIUSDT",
    "1000RATSUSDT",
    "FXSUSDT",
    "C98USDT",
    "PIXELUSDT",
    "FLMUSDT",
    "AIUSDT",
    "ZILUSDT",
    "MINAUSDT",
    "BEAMXUSDT",
    "1INCHUSDT",
    "OGNUSDT",
    "HFTUSDT",
    "JOEUSDT",
    "XVGUSDT",
    "VANRYUSDT",
    "TRUUSDT",
    "BIGTIMEUSDT",
    "AXLUSDT",
    "UMAUSDT",
    "ONTUSDT",
    "COTIUSDT",
    "PORTALUSDT",
    "ILVUSDT",
    "1000XECUSDT",
    "LUNA2USDT",
    "AGLDUSDT",
    "METISUSDT",
    "BANDUSDT",
    "USTCUSDT",
    "DYMUSDT",
    "BELUSDT",
    "MANTAUSDT",
    "RONINUSDT",
    "GLMUSDT",
    "BSVUSDT",
    "TOKENUSDT",
    "PERPUSDT",
    "ASTRUSDT",
    "GTCUSDT",
    "ENJUSDT",
    "ACEUSDT",
    "CKBUSDT",
    "IOTXUSDT",
    "ONEUSDT",
    "DENTUSDT",
    "IOSTUSDT",
    "BATUSDT",
    "ICXUSDT",
    "ANKRUSDT",
    "SXPUSDT",
    "HOTUSDT",
    "STORJUSDT",
    "TNSRUSDT",
    "NTRNUSDT",
    "CHRUSDT",
    "NFPUSDT",
    "PHBUSDT",
    "NKNUSDT",
    "KNCUSDT",
    "RDNTUSDT",
    "BNTUSDT",
    "HIGHUSDT",
    "XVSUSDT",
    "ZETAUSDT",
    "ATAUSDT",
    "TUSDT",
    "CELRUSDT",
    "TLMUSDT",
    "GASUSDT",
    "SPELLUSDT",
    "BICOUSDT",
    "OXTUSDT",
    "DODOXUSDT",
    "ARKUSDT",
    "DUSKUSDT",
    "ONGUSDT",
    "ARPAUSDT",
    "POLYXUSDT",
    "MYROUSDT",
    "POWRUSDT",
    "MOVRUSDT",
    "MTLUSDT",
    "LSKUSDT",
    "STEEMUSDT",
    "WAXPUSDT",
    "ETHWUSDT",
    "RIFUSDT",
]

cs_symbols_240101_full = [
    "ETHUSDT",
    "BTCUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "HIFIUSDT",
    "AVAXUSDT",
    "SUPERUSDT",
    "SUIUSDT",
    "LINKUSDT",
    "1000PEPEUSDT",
    "ADAUSDT",
    "WLDUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "NEARUSDT",
    "SNXUSDT",
    "AAVEUSDT",
    "BAKEUSDT",
    "BCHUSDT",
    "ARBUSDT",
    "CRVUSDT",
    "ZECUSDT",
    "1000BONKUSDT",
    "1000SATSUSDT",
    "FILUSDT",
    "SKLUSDT",
    "TRXUSDT",
    "UNIUSDT",
    "APTUSDT",
    "TIAUSDT",
    "XLMUSDT",
    "1000SHIBUSDT",
    "LDOUSDT",
    "SEIUSDT",
    "HBARUSDT",
    "OPUSDT",
    "ETCUSDT",
    "NMRUSDT",
    "INJUSDT",
    "GALAUSDT",
    "FETUSDT",
    "ATOMUSDT",
    "ZENUSDT",
    "IMXUSDT",
    "ORDIUSDT",
    "PENDLEUSDT",
    "PYTHUSDT",
    "CAKEUSDT",
    "ICPUSDT",
    "CFXUSDT",
    "1000FLOKIUSDT",
    "DYDXUSDT",
    "ENSUSDT",
    "ALGOUSDT",
    "TWTUSDT",
    "MEMEUSDT",
    "APEUSDT",
    "XMRUSDT",
    "SANDUSDT",
    "USDCUSDT",
    "WOOUSDT",
    "YGGUSDT",
    "LRCUSDT",
    "ARKMUSDT",
    "YFIUSDT",
    "JTOUSDT",
    "MAVUSDT",
    "TRBUSDT",
    "VETUSDT",
    "AXSUSDT",
    "KSMUSDT",
    "QNTUSDT",
    "KAVAUSDT",
    "RLCUSDT",
    "MANAUSDT",
    "RUNEUSDT",
    "PEOPLEUSDT",
    "FLOWUSDT",
    "BLURUSDT",
    "RVNUSDT",
    "THETAUSDT",
    "LQTYUSDT",
    "STXUSDT",
    "LPTUSDT",
    "ARUSDT",
    "MAGICUSDT",
    "ALICEUSDT",
    "KASUSDT",
    "XTZUSDT",
    "SUSHIUSDT",
    "NEOUSDT",
    "API3USDT",
    "IDUSDT",
    "COMPUSDT",
    "STGUSDT",
    "GRTUSDT",
    "DASHUSDT",
    "CHZUSDT",
    "EDUUSDT",
    "EGLDUSDT",
    "SFPUSDT",
    "GMXUSDT",
    "MASKUSDT",
    "HOOKUSDT",
    "CELOUSDT",
    "RSRUSDT",
    "ACHUSDT",
    "BTCDOMUSDT",
    "CTSIUSDT",
    "GMTUSDT",
    "1000LUNCUSDT",
    "ROSEUSDT",
    "IOTAUSDT",
    "CYBERUSDT",
    "ZRXUSDT",
    "JASMYUSDT",
    "AUCTIONUSDT",
    "QTUMUSDT",
    "SSVUSDT",
    "1000RATSUSDT",
    "FXSUSDT",
    "C98USDT",
    "FLMUSDT",
    "ZILUSDT",
    "MINAUSDT",
    "BEAMXUSDT",
    "1INCHUSDT",
    "OGNUSDT",
    "HFTUSDT",
    "JOEUSDT",
    "XVGUSDT",
    "TRUUSDT",
    "BIGTIMEUSDT",
    "UMAUSDT",
    "ONTUSDT",
    "COTIUSDT",
    "ILVUSDT",
    "1000XECUSDT",
    "LUNA2USDT",
    "AGLDUSDT",
    "USTCUSDT",
    "BANDUSDT",
    "BELUSDT",
    "BSVUSDT",
    "TOKENUSDT",
    "PERPUSDT",
    "ASTRUSDT",
    "GTCUSDT",
    "ENJUSDT",
    "ACEUSDT",
    "CKBUSDT",
    "IOTXUSDT",
    "ONEUSDT",
    "DENTUSDT",
    "IOSTUSDT",
    "BATUSDT",
    "ICXUSDT",
    "ANKRUSDT",
    "SXPUSDT",
    "HOTUSDT",
    "STORJUSDT",
    "NTRNUSDT",
    "CHRUSDT",
    "NFPUSDT",
    "PHBUSDT",
    "NKNUSDT",
    "KNCUSDT",
    "RDNTUSDT",
    "HIGHUSDT",
    "BNTUSDT",
    "XVSUSDT",
    "ATAUSDT",
    "TUSDT",
    "CELRUSDT",
    "TLMUSDT",
    "GASUSDT",
    "SPELLUSDT",
    "BICOUSDT",
    "OXTUSDT",
    "DODOXUSDT",
    "ARKUSDT",
    "DUSKUSDT",
    "ONGUSDT",
    "ARPAUSDT",
    "POLYXUSDT",
    "POWRUSDT",
    "MOVRUSDT",
    "MTLUSDT",
    "STEEMUSDT",
    "WAXPUSDT",
    "ETHWUSDT",
    "RIFUSDT",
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

import env_config
