import os
import pandas as pd
import ccxt
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing


def fetch_and_save_futures_data_for_day(
    base_path: str, date: datetime, symbol: str, timeframe: str, exchange
):
    """
    获取某一天的期货历史 K 线数据并保存到文件。
    """
    try:
        # 计算当天的时间范围（从早上 8 点到下一天早上 8 点）
        start_time = date.replace(hour=8, minute=0, second=0, microsecond=0)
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

    except Exception as e:
        print(f"获取 {symbol} {date.strftime('%Y-%m-%d')} 数据失败: {e}")


def download_by_day(base_path, start_date, end_date, symbols, timeframe):
    """
    按天并行下载多个 symbols 的数据。
    """
    max_workers = multiprocessing.cpu_count()  # 获取 CPU 核心数
    start_time = datetime.strptime(start_date, "%Y-%m-%d").replace(
        hour=8, minute=0, second=0, microsecond=0
    )
    end_time = datetime.strptime(end_date, "%Y-%m-%d").replace(
        hour=8, minute=0, second=0, microsecond=0
    )

    # 使用 Binance Futures API
    proxy_url = "http://172.29.80.1:7890"  # 如果需要代理，设置代理地址
    exchange = ccxt.binance(
        {
            "enableRateLimit": True,  # 启用速率限制
            "proxies": {
                "http": proxy_url,
                "https": proxy_url,
            },
        }
    )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        while start_time < end_time:
            for symbol in symbols:
                futures.append(
                    executor.submit(
                        fetch_and_save_futures_data_for_day,
                        base_path,
                        start_time,
                        symbol,
                        timeframe,
                        exchange,
                    )
                )
            start_time += timedelta(days=1)

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"任务失败: {e}")

if __name__ == "__main__":
    base_path = os.path.expanduser("/root/code/data/future/kline")  # 保存路径
    start_date = "2023-01-01"  # 起始日期
    end_date = "2025-04-08"  # 截止日期
    symbols = ["BTC/USDT", "ETH/USDT", "DOGE/USDT"]  # 期货品种列表
    timeframe = "1m"  # 时间频率

    # 按天并行获取并保存数据
    download_by_day(base_path, start_date, end_date, symbols, timeframe)