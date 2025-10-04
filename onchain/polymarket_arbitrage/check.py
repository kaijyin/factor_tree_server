import pandas as pd
import os


dir = "/home/yinqiang/code/factor_tree_server/onchain/polymarket_arbitrage/logs/orderbook_data"
token_id = (
    "10460993529314682846194849380478084208165145715329731362493798618583708958408"
    # "10964880356586371509627424193260110238841722752459021743905512393255001826362",
)
df = pd.read_parquet(os.path.join(dir, f"{token_id}.parquet"))

trade_history_df = pd.read_parquet(os.path.join(dir, f"trades.parquet"))
trade_history_df = trade_history_df[trade_history_df["token_id"] == token_id]
trade_history_df["timestamp"] = (trade_history_df["timestamp"] * 1000).astype(int)

print(df.columns)
print(df.head())
print(trade_history_df.columns)
print(trade_history_df.head())
for index, row in trade_history_df.iterrows():
    timestamp = row["timestamp"]
    # 找到df中timestamp最接近当前trade的timestamp的索引
    idx = df["timestamp"].sub(timestamp).abs().idxmin()
    # 获取前后各三条数据（共7条），注意边界
    start_idx = max(0, idx - 3)
    end_idx = min(len(df), idx + 4)
    nearby_rows = df.iloc[start_idx:end_idx]
    print(f"Trade timestamp: {timestamp}")
    print(nearby_rows)
