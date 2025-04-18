prompt = "目前的市场是加密货币合约k线数据,输入的基本字段有ohlcv\n"
"表达式中只能包含\n"
"1.基础字段：@open,@high,@low,@close,@volume\n"
"2.回测框架支持的算子函数: 如ts_mean,sign,power2\n"
"3.常数算子:如#0.001\n"
"回测数据频率为frequency分钟，预测值为ret_frequency分钟之后的收益率,需要合理调整窗口大小，适配回测数据和预测收益率频率\n"
"回测计算ic的方式：通过对数据按照interval的时间拆分，对每一个标的单独计算ic，最后对所有标的算出来的ic取平均\n"
"主观经验："
"算子：不同的窗口也会有区别，但区别普遍不大"
"修改后区别不大的原因：很可能是只修改了常数级，如果修改10倍的话，可能就会体现出区别"

"数据：不同数据频率，不同预测评率，因子的ic都不一样"
"\n"

# 示例表达式:
# expression = "subtract(#1,@open)"
# expression = "divide(subtract(@close,@open),@close)"
# Combined IC: -0.0065, IR: -1.1323, Sharpe: -1.0541
# expression = "@close"# basic factor has no performance
# Combined IC: -0.0042, IR: -4.2292, Sharpe: -2.8821
# expression = "divide(subtract(@close, ts_ema(@close, 5)),@close)"
# Combined IC: -0.0119, IR: -1.5558, Sharpe: -1.2019
# expression = "divide(subtract(@close, ts_ema(@close, 10)),@close)"
# expression = "divide(subtract(@close, @open), add(subtract(@high, @low), #0.001))"
# expression = "add(@close,@open)"
# expression = "multiply(divide(ts_sum(multiply(negative(ts_ret(@close,1),ts_ema(@volume,15)),20),ts_sum(ts_ema(@volume,15),20)),ts_std(@close,30))"
# expression = "divide(ts_sum(multiply(relu(ts_ret(@close,1), ts_ema(@volume,20)),25), ts_sum(ts_ema(@volume,20),25))"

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
