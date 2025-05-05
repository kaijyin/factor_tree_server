import os
import pandas as pd
import time
import ccxt
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def fetch_and_save_kline_data_for_day(
    base_path: str,
    date: datetime,
    symbol: str,
    timeframe: str,
    data_format: str,
    exchange,
    force_download: bool = False,
):
    """获取某一天的K线数据并保存到文件，确保数据完整"""
    try:
        # 计算当天的时间范围（从00:00到23:59:59）
        start_time = date.replace(hour=0, minute=0, second=0, microsecond=0)
        next_time = start_time + timedelta(days=1)

        date_str = start_time.strftime("%Y%m%d")
        daily_path = os.path.join(base_path, date_str, timeframe)
        os.makedirs(daily_path, exist_ok=True)

        # 检查文件是否存在
        file_ext = "parquet" if data_format == "parquet" else "csv"
        file_path = os.path.join(
            daily_path, f"{symbol.replace('/', '_').lower()}.{file_ext}"
        )
        not_finish_flag_file = file_path + ".not_finish"
        if (
            (not force_download)
            and (not os.path.exists(not_finish_flag_file))
            and os.path.exists(file_path)
        ):
            logger.info(f"文件已存在: {file_path}")
            return

        # 创建标记文件，表示正在下载
        with open(not_finish_flag_file, "w") as f:
            f.write("正在下载k线数据...")

        # 准备接收数据的列表
        all_data = []
        current_since = int(start_time.timestamp() * 1000)
        end_timestamp = int(next_time.timestamp() * 1000)

        # 循环获取数据直到覆盖整天
        while current_since < end_timestamp:
            logger.info(
                f"获取 {symbol} 从 {datetime.fromtimestamp(current_since/1000)} 开始的数据"
            )

            # 获取一批数据
            ohlcv = exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=current_since,
                limit=1000,
            )

            if not ohlcv:
                logger.warning(
                    f"No data returned for {symbol} at {datetime.fromtimestamp(current_since/1000)}"
                )
                break

            all_data.extend(ohlcv)

            # 更新下一次请求的起始时间 (最后一条记录的时间 + 一个时间单位)
            last_timestamp = ohlcv[-1][0]

            # 添加时间单位，确保不会重复获取同一条数据
            if timeframe == "1m":
                current_since = last_timestamp + 60000  # 增加1分钟
            elif timeframe == "5m":
                current_since = last_timestamp + 300000  # 增加5分钟
            else:
                raise ValueError(
                    f"Unsupported timeframe: {timeframe}. Supported timeframes are '1m' and '5m'."
                )

            # 强制休息以避免API速率限制
            time.sleep(config.limit_download_speed)

        # 转换为DataFrame
        df = pd.DataFrame(
            all_data, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )

        # 将时间戳转换为日期时间格式并过滤范围
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df[(df["timestamp"] >= start_time) & (df["timestamp"] < next_time)]

        # 去重并按时间排序
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        df.set_index("timestamp", inplace=True)

        # 记录获取的数据量
        data_count = len(df)
        expected_count = (
            1440 if timeframe == "1m" else 288 if timeframe == "5m" else None
        )
        logger.info(f"获取到 {symbol} 的 {data_count} 条数据，预期 {expected_count} 条")
        if expected_count and data_count != expected_count:
            raise ValueError(
                f"获取的数据量 ({data_count}) 不如预期 ({expected_count})，可能数据不完整"
            )

        # 保存到文件
        if data_format == "parquet":
            df.to_parquet(file_path, compression="snappy", index=True)
        else:
            df.to_csv(file_path)

        # 删除标记文件
        os.remove(not_finish_flag_file)
        logger.info(f"成功保存数据到 {file_path}")

    except Exception as e:
        logger.error(
            f"获取 {symbol} frequency:{timeframe} date:{date.strftime('%Y-%m-%d')} 数据失败: {e}"
        )
        raise ValueError(
            f"获取 {symbol} frequency:{timeframe} date:{date.strftime('%Y-%m-%d')} 数据失败: {e}"
        ) from e


def download_by_day(
    base_path: str,
    start_date: str,
    end_date: str,
    symbols: str,
    timeframe: str,
    data_format: str,
    force_download: bool = False,
):
    """
    按天并行下载多个 symbols 的数据。
    """
    start_time = datetime.strptime(start_date, "%Y%m%d").replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    #    处理结束日期，确保包含结束日期
    end_time = datetime.strptime(end_date, "%Y%m%d").replace(
        hour=0, minute=0, second=0, microsecond=0
    ) + timedelta(days=1)

    # 使用 Binance Futures API
    proxy_url = config.proxy_url
    params = {
        "enableRateLimit": True,  # 启用速率限制
        "proxies": {
            "http": proxy_url,
            "https": proxy_url,
        },
        "requests_params": {
            "pool_maxsize": 50,  # 增加连接池大小
        },
    }
    if config.market != "binance":
        raise ValueError(
            f"Unsupported market: {config.market}. Supported market is 'binance'."
        )
    if config.market_type == "futures":
        exchange = ccxt.binanceusdm(params)
    elif config.market_type == "spot":
        exchange = ccxt.binance(params)
    else:
        raise ValueError(
            f"Unsupported market type: {config.market_type}. Supported types are 'futures' and 'spot'."
        )

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        while start_time < end_time:
            for symbol in symbols:
                futures.append(
                    executor.submit(
                        fetch_and_save_kline_data_for_day,
                        base_path,
                        start_time,
                        symbol,
                        timeframe,
                        data_format,
                        exchange,
                        force_download,
                    )
                )
            start_time += timedelta(days=1)

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"任务失败: {e}")
                raise ValueError(f"任务失败: {e}") from e


if __name__ == "__main__":
    base_path = os.path.join(config.datadir, config.market_type, "kline")  # 保存路径

    # 按天并行获取并保存数据
    download_by_day(
        base_path,
        config.start_date,
        config.end_date,
        config.symbols,
        config.frequency,
        config.data_format,
        config.force_download,
    )
    # 下载完成后，输出本轮下载的所有参数信息
    logger.info(
        f"k线下载完成 base_path:{base_path} start_date:{config.start_date}, end_date:{config.end_date},symbols:{config.symbols}, frequency:{config.frequency}"
    )
