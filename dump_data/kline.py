import os
import pandas as pd
import ccxt
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import sys, os
import logging

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/dump_data.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def fetch_and_save_futures_data_for_day(
    base_path: str,
    date: datetime,
    symbol: str,
    timeframe: str,
    data_format: str,
    exchange,
):
    """
    获取某一天的期货历史 K 线数据并保存到文件。
    """
    try:
        # 计算当天的时间范围（从早上 8 点到下一天早上 8 点）
        start_time = date.replace(hour=8, minute=0, second=0, microsecond=0)
        next_time = start_time + timedelta(days=1)

        date_str = start_time.strftime("%Y%m%d")
        daily_path = os.path.join(base_path, date_str, timeframe)

        # 检查文件是否存在
        if config.data_format == "parquet":
            file_path = os.path.join(
                daily_path, f"{symbol.replace('/', '_').lower()}.parquet"
            )
            if os.path.exists(file_path):
                logger.info(f"文件已存在: {file_path}")
                return
        elif config.data_format == "csv":
            file_path = os.path.join(
                daily_path, f"{symbol.replace('/', '_').lower()}.csv"
            )
            if os.path.exists(file_path):
                logger.info(f"文件已存在: {file_path}")
                return
        else:
            raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")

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
        os.makedirs(daily_path, exist_ok=True)
        if data_format == "parquet":
            file_path = os.path.join(
                daily_path, f"{symbol.replace('/', '_').lower()}.parquet"
            )
            df.to_parquet(file_path, compression="snappy", index=True)
        elif data_format == "csv":
            file_path = os.path.join(
                daily_path, f"{symbol.replace('/', '_').lower()}.csv"
            )
            df.to_csv(file_path)
        else:
            raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")

    except Exception as e:
        logger.error(
            f"获取 {symbol} frequency:{timeframe} date:{date.strftime('%Y-%m-%d')} 数据失败: {e}"
        )


def download_by_day(
    base_path: str,
    start_date: str,
    end_date: str,
    symbols: str,
    timeframe: str,
    data_format: str,
):
    """
    按天并行下载多个 symbols 的数据。
    """
    max_workers = multiprocessing.cpu_count()  # 获取 CPU 核心数
    start_time = datetime.strptime(start_date, "%Y%m%d").replace(
        hour=8, minute=0, second=0, microsecond=0
    )
    end_time = datetime.strptime(end_date, "%Y%m%d").replace(
        hour=8, minute=0, second=0, microsecond=0
    )

    # 使用 Binance Futures API
    proxy_url = config.proxy_url
    exchange = ccxt.binance(
        {
            "enableRateLimit": True,  # 启用速率限制
            "proxies": {
                "http": proxy_url,
                "https": proxy_url,
            },
            "requests_params": {
                "pool_maxsize": 50,  # 增加连接池大小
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
                        data_format,
                        exchange,
                    )
                )
            start_time += timedelta(days=1)

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"任务失败: {e}")


if __name__ == "__main__":
    base_path = os.path.join(config.datadir, "future/kline")  # 保存路径

    # 按天并行获取并保存数据
    download_by_day(
        base_path,
        config.start_date,
        config.end_date,
        config.symbols,
        config.frequency,
        config.data_format,
    )
    # 下载完成后，输出本轮下载的所有参数信息
    logger.info(
        f"base_path:{base_path} start_date:{config.start_date}, end_date:{config.end_date},symbols:{config.symbols}, frequency:{config.frequency}"
    )
