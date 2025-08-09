import os
import pandas as pd
import time
import ccxt
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys, os
import logging
from tqdm import tqdm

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


def fetch_and_save_kline_data_for_month(
    base_path: str,
    month: str,
    symbol: str,
    timeframe: str,
    data_format: str,
    exchange,
    force_download: bool = False,
):
    """获取某一个月的K线数据并保存到文件，确保数据完整"""
    # 解析月份字符串(格式: YYYYMM)
    year = int(month[:4])
    month_num = int(month[4:6])

    # 计算该月第一天和下个月第一天
    start_time = datetime(year, month_num, 1, 0, 0, 0, tzinfo=timezone.utc)

    # 计算下一个月的第一天
    if month_num == 12:
        end_time = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    else:
        end_time = datetime(year, month_num + 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    # 创建月度目录
    month_path = os.path.join(base_path, month, timeframe)
    os.makedirs(month_path, exist_ok=True)

    # 检查文件是否存在
    file_ext = "parquet" if data_format == "parquet" else "csv"
    file_path = os.path.join(month_path, f"{symbol}.{file_ext}")
    not_finish_flag_file = file_path + ".not_finish"

    if (
        (not force_download)
        and (not os.path.exists(not_finish_flag_file))
        and os.path.exists(file_path)
    ):
        logger.info(f"月度K线文件已存在: {file_path}")
        return

    logger.info(f"获取 {symbol} 从 {start_time} 开始的月度数据")
    # 创建标记文件，表示正在下载
    with open(not_finish_flag_file, "w") as f:
        f.write("正在下载月度k线数据...")

    # 准备接收数据的列表
    all_data = []
    current_since = int(start_time.timestamp() * 1000)
    end_timestamp = int(end_time.timestamp() * 1000)
    logger.info(f"start_time: {start_time}, end_timestamp: {end_time}")

    # 循环获取数据直到覆盖整个月
    while current_since < end_timestamp:
        # 获取一批数据
        ohlcv = exchange.fetch_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            since=current_since,
            limit=1440,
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
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    # 去重并按时间排序
    df.set_index("timestamp", inplace=True)

    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
        logger.warning(f"时间索引不连续，已重新排序")
    # 记录获取的数据量
    data_count = len(df)
    days_in_month = (end_time - start_time).days
    expected_count = (
        days_in_month * 1440
        if timeframe == "1m"
        else days_in_month * 288 if timeframe == "5m" else None
    )
    logger.info(
        f"获取到 {symbol} {month} 的 {data_count} 条数据，预期约 {expected_count} 条"
    )
    if expected_count and data_count != expected_count:
        raise ValueError(
            f"获取的数据量 ({data_count}) 不如预期 ({expected_count})，可能数据不完整"
        )
    # 保存到文件
    if data_format == "parquet":
        df.to_parquet(file_path, compression="zstd", index=True)
    else:
        df.to_csv(file_path)
    # 删除标记文件
    os.remove(not_finish_flag_file)
    logger.info(f"成功保存月度数据到 {file_path}")


def download_by_month(
    base_path: str,
    start_month: str,
    end_month: str,
    symbols: list,
    timeframe: str,
    data_format: str,
    force_download: bool = False,
):
    """
    按月并行下载多个 symbols 的数据。

    Args:
        base_path: 保存数据的基础路径
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols: 交易对列表
        timeframe: 时间频率
        data_format: 数据保存格式
        force_download: 是否强制重新下载
    """
    # 解析起始月份和结束月份
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:6])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:6])

    # 生成所有需要下载的月份
    months = []
    current_year = start_year
    current_month = start_month_num

    while current_year < end_year or (
        current_year == end_year and current_month <= end_month_num
    ):
        months.append(f"{current_year}{current_month:02d}")

        # 更新到下一个月
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    # 使用 Binance API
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

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = []
        for month in months:
            for symbol in symbols:
                futures.append(
                    executor.submit(
                        fetch_and_save_kline_data_for_month,
                        base_path,
                        month,
                        symbol,
                        timeframe,
                        data_format,
                        exchange,
                        force_download,
                    )
                )

        unfinished_task = 0
        # 等待所有任务完成
        for future in tqdm(as_completed(futures), total=len(futures), desc="下载进度"):
            try:
                future.result()  # 获取任务结果，捕获异常
            except Exception as e:
                logger.error(f"任务失败: {e}")
                unfinished_task += 1
        logger.info(f"unfinished task num:{unfinished_task}")


if __name__ == "__main__":
    base_path = os.path.join(config.datadir, config.market_type, "kline")  # 保存路径

    # 按月并行获取并保存数据
    download_by_month(
        base_path=base_path,
        start_month=config.start_month,
        end_month=config.end_month,
        symbols=config.symbols,
        timeframe=config.frequency,
        data_format=config.data_format,
        force_download=config.force_download,
    )
    # 下载完成后，输出本轮下载的所有参数信息
    logger.info(
        f"k线下载完成 base_path:{base_path} start_month:{config.start_month}, end_month:{config.end_month},symbols:{config.symbols}, frequency:{config.frequency}"
    )
