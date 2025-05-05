import os
import pandas as pd
import sys
import logging
from datetime import datetime, timedelta
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/check_klines.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def check_file_records(file_path, timeframe, date_str=None):
    """检查单个文件的记录数是否符合要求"""
    expected_count = 1440 if timeframe == "1m" else 288 if timeframe == "5m" else None

    if not expected_count:
        logger.error(f"不支持的时间周期: {timeframe}")
        return False

    try:
        # 根据文件扩展名决定加载方式
        if file_path.endswith(".parquet"):
            df = pd.read_parquet(file_path, columns=["timestamp"])
        elif file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            logger.error(f"不支持的文件格式: {file_path}")
            return False

        actual_count = len(df)

        if actual_count != expected_count:
            symbol = os.path.basename(file_path).split(".")[0]
            logger.error(
                f"文件 {symbol} 在 {date_str if date_str else '未知日期'} 的记录数不符: 实际 {actual_count}, 预期 {expected_count}"
            )
            return False
        return True

    except Exception as e:
        logger.error(f"检查文件 {file_path} 时出错: {e}")
        return False


def check_date_directory(args):
    """检查单个日期目录下的所有K线文件"""
    date_str, base_path, timeframes, data_format = args
    file_ext = "parquet" if data_format == "parquet" else "csv"
    total_files = 0
    error_files = 0

    for timeframe in timeframes:
        tf_path = os.path.join(base_path, date_str, timeframe)
        if not os.path.exists(tf_path):
            logger.warning(f"目录不存在: {tf_path}")
            continue

        for file in os.listdir(tf_path):
            if file.endswith(file_ext):
                total_files += 1
                file_path = os.path.join(tf_path, file)
                if not check_file_records(file_path, timeframe, date_str):
                    error_files += 1

    logger.info(
        f"日期 {date_str} 检查完成, 共检查 {total_files} 个文件, 错误文件数: {error_files}"
    )
    return date_str, error_files > 0


def check_directory(
    base_path, start_date=None, end_date=None, data_format="parquet", timeframes=None
):
    """并行检查目录下所有K线文件的记录数"""
    if timeframes is None:
        timeframes = ["1m", "5m"]

    max_workers = min(32, multiprocessing.cpu_count() * 2)  # 限制并发数，避免过度并发
    error_dates = set()

    # 如果提供了日期范围，则遍历日期范围内的所有日期目录
    if start_date and end_date:
        start = datetime.strptime(start_date, "%Y%m%d")
        end = datetime.strptime(end_date, "%Y%m%d")
        date_range = []

        current = start
        while current <= end:
            date_range.append(current.strftime("%Y%m%d"))
            current += timedelta(days=1)

        logger.info(
            f"将并行检查 {len(date_range)} 个日期目录，使用 {max_workers} 个工作线程"
        )

        # 准备并行任务参数
        check_args = [
            (date_str, base_path, timeframes, data_format) for date_str in date_range
        ]

        # 并行执行检查任务
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(check_date_directory, arg) for arg in check_args]

            for future in as_completed(futures):
                try:
                    date_str, has_error = future.result()
                    if has_error:
                        error_dates.add(date_str)
                except Exception as exc:
                    logger.error(f"任务执行时发生错误: {exc}")
    else:
        logger.warning("未提供日期范围，将检查所有文件（不推荐此方式）")
        # 采用老方法检查所有文件
        for root, _, files in os.walk(base_path):
            # 从路径推断时间周期
            current_timeframe = None
            for tf in timeframes:
                if tf in root:
                    current_timeframe = tf
                    break

            if not current_timeframe:
                continue  # 跳过不包含时间周期的目录

            # 从路径中提取日期（假设目录结构是 base_path/YYYYMMDD/timeframe/）
            path_parts = root.split(os.path.sep)
            date_str = None
            for part in path_parts:
                if len(part) == 8 and part.isdigit():  # 简单检查是否是日期格式
                    date_str = part
                    break

            file_ext = "parquet" if data_format == "parquet" else "csv"
            for file in files:
                if file.endswith(file_ext):
                    file_path = os.path.join(root, file)
                    if not check_file_records(file_path, current_timeframe, date_str):
                        if date_str:
                            error_dates.add(date_str)

    # 汇总结果
    if error_dates:
        logger.info(f"有问题的日期: {sorted(list(error_dates))}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="检查K线文件的记录数是否符合预期")
    parser.add_argument(
        "--base_path",
        default=os.path.join(config.datadir, config.market_type, "kline"),
        help="数据根目录路径",
    )
    parser.add_argument(
        "--start_date", default=config.start_date, help="开始日期 (YYYYMMDD格式)"
    )
    parser.add_argument(
        "--end_date", default=config.end_date, help="结束日期 (YYYYMMDD格式)"
    )
    parser.add_argument(
        "--data_format",
        default=config.data_format,
        choices=["parquet", "csv"],
        help="数据文件格式",
    )
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["1m"],  # 默认只检查1m数据
        choices=["1m", "5m"],
        help="要检查的时间周期",
    )

    args = parser.parse_args()

    logger.info(f"开始检查K线文件, 基础路径: {args.base_path}")
    if args.start_date and args.end_date:
        logger.info(f"日期范围: {args.start_date} 到 {args.end_date}")
    logger.info(f"检查时间周期: {args.timeframes}")

    result = check_directory(
        args.base_path,
        args.start_date,
        args.end_date,
        args.data_format,
        args.timeframes,
    )

    if result:
        logger.info("所有文件记录数符合预期!")
    else:
        logger.warning("存在文件记录数不符合预期!")
        sys.exit(1)  # 如有错误，返回非零退出码


if __name__ == "__main__":
    main()
