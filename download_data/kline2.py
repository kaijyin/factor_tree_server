import os
import pandas as pd
import ccxt
from datetime import datetime, timedelta


def fetch_and_save_futures_data(
    base_path: str, start_date: str, end_date: str, symbol: str, timeframe: str
):
    """
    使用 ccxt 获取期货的历史 K 线数据，并按天保存到文件。

    参数:
        base_path: 保存文件的基础路径
        start_date: 起始日期（格式：YYYY-MM-DD）
        end_date: 截止日期（格式：YYYY-MM-DD）
        symbol: 期货品种（如 "BTC/USDT"）
        timeframe: 时间频率（如 "5m", "1h"）
    """
    try:
        # 使用 Binance Futures API
        proxy_url = "http://127.0.0.1:7890"  # 如果需要代理，设置代理地址
        exchange = ccxt.binance(
            {
                "enableRateLimit": True,  # 启用速率限制
                "proxies": {
                    "http": proxy_url,
                    "https": proxy_url,
                },
            }
        )

        # 确保基础路径存在
        os.makedirs(base_path, exist_ok=True)

        # 将日期字符串转换为 datetime 对象
        start_time = datetime.strptime(start_date, "%Y-%m-%d").replace(
            hour=8, minute=0, second=0, microsecond=0
        )
        end_time = datetime.strptime(end_date, "%Y-%m-%d").replace(
            hour=8, minute=0, second=0, microsecond=0
        )

        while start_time < end_time:
            # 计算每天的时间范围（从早上 8 点到下一天早上 8 点）
            next_time = start_time + timedelta(days=1)

            # 转换为毫秒时间戳
            since = int(start_time.timestamp() * 1000)

            # 获取数据
            ohlcv = exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=since,
                limit=1500,  # Binance 每次最多返回 1500 条数据
            )

            # 转换为 DataFrame
            df = pd.DataFrame(
                ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
            )

            # 将时间戳转换为日期时间格式
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)

            # 过滤数据，确保时间范围为 [start_time, next_time)
            df = df[(df.index >= start_time) & (df.index < next_time)]

            # 保存到文件
            date_str = start_time.strftime("%Y%m%d")
            daily_path = os.path.join(base_path, date_str, timeframe)
            os.makedirs(daily_path, exist_ok=True)
            file_path = os.path.join(
                daily_path, f"{symbol.replace('/', '_').lower()}.csv"
            )
            df.to_csv(file_path, index=True)
            print(f"数据已保存到: {file_path}")

            # 更新开始时间为下一天的早上 8 点
            start_time = next_time

    except Exception as e:
        print(f"获取 {symbol} 数据失败: {e}")


if __name__ == "__main__":
    base_path = os.path.expanduser("/home/yin/code/agent/data/future/kline")  # 保存路径
    start_date = "2023-01-01"  # 起始日期
    end_date = "2025-04-08"  # 截止日期
    symbol = "DOGE/USDT"  # 期货品种
    timeframe = "5m"  # 时间频率

    # 获取并保存数据
    fetch_and_save_futures_data(base_path, start_date, end_date, symbol, timeframe)
