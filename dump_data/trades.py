import os
import pandas as pd
import time
import requests
import zipfile
import io
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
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
        logging.FileHandler(f"{config.logdir}/dump_trades.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def download_and_convert_trades_for_month(
    base_path: str,
    month: str,
    symbol: str,
    force_download: bool = False,
):
    """下载某一个月的trades数据并转换为parquet格式"""
    # 解析月份字符串(格式: YYYYMM)
    year = int(month[:4])
    month_num = int(month[4:6])

    # 创建目录结构
    trades_path = os.path.join(base_path, month)
    os.makedirs(trades_path, exist_ok=True)

    # 检查文件是否存在
    file_path = os.path.join(trades_path, f"{symbol}.parquet")
    not_finish_flag_file = file_path + ".not_finish"

    if (
        (not force_download)
        and (not os.path.exists(not_finish_flag_file))
        and os.path.exists(file_path)
    ):
        logger.info(f"Trades文件已存在: {file_path}")
        return

    # 创建标记文件，表示正在下载
    with open(not_finish_flag_file, "w") as f:
        f.write("正在下载trades数据...")

    try:
        # 构建下载URL
        url = f"https://data.binance.vision/data/futures/um/monthly/trades/{symbol}/{symbol}-trades-{year}-{month_num:02d}.zip"

        logger.info(f"开始下载 {symbol} {month} 的trades数据: {url}")

        # 设置代理
        proxies = {}
        if config.proxy_url:
            proxies = {
                "http": config.proxy_url,
                "https": config.proxy_url,
            }

        # 下载文件
        response = requests.get(url, proxies=proxies, timeout=300)
        # 状态码非200时抛出异常
        response.raise_for_status()

        # 解压并读取CSV数据
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_file:
            # 获取ZIP文件中的CSV文件名
            csv_filename = f"{symbol}-trades-{year}-{month_num:02d}.csv"
            if csv_filename not in zip_file.namelist():
                raise FileNotFoundError(f"CSV文件 {csv_filename} 不存在于ZIP文件中")
            # 读取CSV数据
            with zip_file.open(csv_filename) as csv_file:
                # Binance trades数据格式: id,price,qty,quoteQty,time,isBuyerMaker
                df = pd.read_csv(csv_file)

        # 转换时间戳格式
        df["timestamp"] = pd.to_datetime(df["time"], unit="ms", utc=True)

        # 删除原始时间列，重新排序列
        df = df.drop("time", axis=1)
        df = df[["timestamp", "id", "price", "qty", "quote_qty", "is_buyer_maker"]]

        # 按时间排序
        df = df.set_index("timestamp")

        if not df.index.is_monotonic_increasing:
            logger.warning(f"时间索引不连续，需重新排序")
            raise ValueError("时间索引不连续，需重新排序")

        logger.info(f"数据处理完成，数据量: {len(df)} 条")
        logger.info(f"时间范围: {df.index.min()} 到 {df.index.max()}")

        # 保存为parquet格式，使用ZSTD压缩
        df.to_parquet(file_path, compression="zstd", index=True)

        # 删除标记文件
        os.remove(not_finish_flag_file)
        logger.info(f"成功保存trades数据到 {file_path}")

    except requests.exceptions.RequestException as e:
        logger.error(f"下载 {symbol} {month} trades数据失败: {e}")
        raise
    except Exception as e:
        logger.error(f"处理 {symbol} {month} trades数据失败: {e}")
        raise

    # time.sleep(config.limit_download_speed)  # 避免请求过快导致IP被封禁


def download_trades_by_month(
    base_path: str,
    start_month: str,
    end_month: str,
    symbols: list,
    force_download: bool = False,
):
    """
    按月并行下载多个symbols的trades数据。

    Args:
        base_path: 保存数据的基础路径
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols: 交易对列表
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

    logger.info(f"准备下载 {len(symbols)} 个交易对，{len(months)} 个月的trades数据")
    logger.info(f"月份范围: {months}")
    logger.info(f"交易对: {symbols}")

    with ThreadPoolExecutor(max_workers=1) as executor:  # 降低并发数避免被限制
        futures = []
        for month in months:
            for symbol in symbols:
                futures.append(
                    executor.submit(
                        download_and_convert_trades_for_month,
                        base_path,
                        month,
                        symbol,
                        force_download,
                    )
                )

        failed_tasks = 0
        completed_tasks = 0

        # 等待所有任务完成
        for future in tqdm(as_completed(futures), total=len(futures), desc="下载进度"):
            try:
                future.result()
                completed_tasks += 1
            except Exception as e:
                logger.error(f"任务失败: {e}")
                failed_tasks += 1

        logger.info(f"下载完成: 成功 {completed_tasks} 个，失败 {failed_tasks} 个")


if __name__ == "__main__":
    # 构建保存路径
    base_path = os.path.join(config.datadir, config.market_type, "trades")

    logger.info(f"开始下载trades数据")
    logger.info(f"保存路径: {base_path}")
    logger.info(f"时间范围: {config.start_month} 到 {config.end_month}")
    logger.info(f"交易对数量: {len(config.symbols)}")

    # 按月下载trades数据
    download_trades_by_month(
        base_path=base_path,
        start_month=config.start_month,
        end_month=config.end_month,
        symbols=config.symbols,
        force_download=config.force_download,
    )

    logger.info(
        f"trades数据下载完成，base_path:{base_path} start_month:{config.start_month}, "
        f"end_month:{config.end_month}, symbols数量:{len(config.symbols)}"
    )
