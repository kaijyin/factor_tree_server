import pandas as pd
import os
import pytz

# 数据路径和token ID
dir_path = "/home/yinqiang/code/factor_tree_server/onchain/polymarket_arbitrage/logs/orderbook_data"
token_id = (
    "6731672914811391795438806354322485363887145514694986405377525968283720007831"
)

# 读取数据
df = pd.read_parquet(os.path.join(dir_path, f"{token_id}.parquet"))
trade_history_df = pd.read_parquet(os.path.join(dir_path, "trades.parquet"))
trade_history_df = trade_history_df[trade_history_df["token_id"] == token_id]
trade_history_df["timestamp"] = (trade_history_df["timestamp"] * 1000).astype(int)

# 转换时间
beijing_timezone = pytz.timezone("Asia/Shanghai")
df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(
    beijing_timezone
)
trade_history_df["datetime"] = pd.to_datetime(
    trade_history_df["timestamp"], unit="ms", utc=True
).dt.tz_convert(beijing_timezone)

print("订单簿数据时间范围:")
print(f"开始时间: {df['datetime'].min()}")
print(f"结束时间: {df['datetime'].max()}")
print(f"总数据点: {len(df):,}")

print("\n交易数据时间范围:")
if not trade_history_df.empty:
    print(f"开始时间: {trade_history_df['datetime'].min()}")
    print(f"结束时间: {trade_history_df['datetime'].max()}")
    print(f"总交易数: {len(trade_history_df)}")
    print("\n具体交易时间:")
    for _, trade in trade_history_df.iterrows():
        print(f"  {trade['action']} 于 {trade['datetime']} 价格: ${trade['price']:.4f}")
else:
    print("没有交易数据")

# 获取一些样本时间段
sample_start = df["datetime"].min()
sample_end = sample_start + pd.Timedelta(hours=3)
print(f"\n建议的时间段示例 (前3小时):")
print(f"开始: {sample_start.strftime('%Y%m%d %H:%M')}")
print(f"结束: {sample_end.strftime('%Y%m%d %H:%M')}")
