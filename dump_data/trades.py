import os
import pandas as pd
import requests
import zipfile
import io
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import logging
from tqdm import tqdm
import datetime as dt
from datetime import datetime


# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from util.helper import trades_loss_ratio

logger = logging.getLogger(__name__)


def download_and_convert_trades_for_day(
    base_path: str,
    date: str,
    symbol: str,
    force_download: bool = False,
) -> bool:
    """
    下载某一天的trades数据并转换为parquet格式

    Args:
        base_path: 保存数据的基础路径
        date: 日期字符串 (格式: YYYY-MM-DD)
        symbol: 交易对名称
        force_download: 是否强制重新下载

    Returns:
        bool: 下载是否成功
    """
    # 解析日期
    date_obj = dt.datetime.strptime(date, "%Y%m%d")
    year = date_obj.year
    month = date_obj.month
    day = date_obj.day

    # 创建目录结构 (按月组织)
    month_str = f"{year}{month:02d}"
    trades_path = os.path.join(base_path, month_str)
    os.makedirs(trades_path, exist_ok=True)

    # 日频文件临时保存路径
    temp_file_path = os.path.join(trades_path, f"{symbol}_{date}.parquet")
    not_finish_flag_file = temp_file_path + ".not_finish"

    if (
        (not force_download)
        and (not os.path.exists(not_finish_flag_file))
        and os.path.exists(temp_file_path)
    ):
        logger.info(f"日频trades文件已存在: {temp_file_path}")
        return True

    # 创建标记文件
    with open(not_finish_flag_file, "w") as f:
        f.write(f"正在下载{date}的trades数据...")

    try:
        # 构建下载URL
        url = f"https://data.binance.vision/data/futures/um/daily/trades/{symbol}/{symbol}-trades-{year}-{month:02d}-{day:02d}.zip"

        logger.info(f"开始下载 {symbol} {date} 的trades数据: {url}")

        # 设置代理
        proxies = {}
        if config.proxy_url:
            proxies = {
                "http": config.proxy_url,
                "https": config.proxy_url,
            }
        # TODO:加入重试机制
        # 下载文件
        response = requests.get(url, proxies=proxies, timeout=600)
        response.raise_for_status()

        # 解压并读取CSV数据
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_file:
            csv_filename = f"{symbol}-trades-{year}-{month:02d}-{day:02d}.csv"
            if csv_filename not in zip_file.namelist():
                raise FileNotFoundError(f"CSV文件 {csv_filename} 不存在于ZIP文件中")

            with zip_file.open(csv_filename) as csv_file:
                df = pd.read_csv(csv_file)

        # 数据预处理
        df["timestamp"] = pd.to_datetime(df["time"], unit="ms", utc=True)
        df = df.drop("time", axis=1)

        df = df[["timestamp", "id", "price", "qty", "quote_qty", "is_buyer_maker"]]
        df = df.set_index("timestamp")

        if not df.index.is_monotonic_increasing:
            raise ValueError("时间戳列不是递增的，可能存在数据问题。")

        # 计算数据丢失率
        loss_ratio = trades_loss_ratio(df)

        # 保存为parquet格式
        df.to_parquet(temp_file_path, compression="zstd", index=True)

        # 删除标记文件
        os.remove(not_finish_flag_file)

        logger.info(
            f"成功保存日频trades数据到 {temp_file_path}, "
            f"数据量: {len(df)} 条, 数据丢失比例: {loss_ratio:.8f}"
        )
        return True

    except requests.exceptions.HTTPError as e:
        logger.error(f"网络下载 {symbol} {date} trades数据失败: {e}")
        raise
    except Exception as e:
        logger.error(f"处理 {symbol} {date} trades数据失败: {e}")
        raise


def merge_daily_trades_to_month(
    base_path: str,
    month: str,
    symbol: str,
    force_download: bool = False,
    remove_daily_files: bool = False,
) -> None:
    """
    将某月的所有日频trades文件合并为月频文件

    Args:
        base_path: 数据基础路径
        month: 月份 (格式: YYYYMM)
        symbol: 交易对名称
        force_download: 是否强制重新下载
        remove_daily_files: 是否删除日频临时文件
    """
    # 月频文件路径
    month_dir = os.path.join(base_path, month)
    monthly_file = os.path.join(month_dir, f"{symbol}.parquet")

    monthly_file_not_finish = monthly_file + ".not_finish"
    if (
        (not force_download)
        and os.path.exists(monthly_file)
        and (not os.path.exists(monthly_file_not_finish))
    ):
        logger.info(f"月频文件已存在: {monthly_file}")
        return

    # 创建标记文件
    with open(monthly_file_not_finish, "w") as f:
        f.write(f"正在合并 {symbol} {month} 的日频trades数据...")

    # 查找所有日频文件
    daily_files = []
    if os.path.exists(month_dir):
        for filename in os.listdir(month_dir):
            if filename.startswith(f"{symbol}") and filename.endswith(".parquet"):
                daily_files.append(os.path.join(month_dir, filename))

    if not daily_files:
        raise FileNotFoundError(
            f"没有找到 {symbol} {month} 的日频trades文件，请先运行 download_trades_by_day 下载数据。"
        )

    logger.info(f"开始合并 {symbol} {month} 的 {len(daily_files)} 个日频文件")

    # 读取并合并所有日频文件
    dfs = []
    for file_path in sorted(daily_files):
        df = pd.read_parquet(file_path)
        dfs.append(df)

    # 合并数据
    merged_df = pd.concat(dfs, axis=0)

    if not merged_df.index.is_monotonic_increasing:
        raise ValueError("合并后的时间戳列不是递增的，可能存在数据问题。")

    # 计算最终数据质量
    loss_ratio = trades_loss_ratio(merged_df)

    # 保存月频文件
    merged_df.to_parquet(monthly_file, compression="zstd", index=True)

    logger.info(
        f"成功合并月频文件: {monthly_file}, "
        f"数据量: {len(merged_df)} 条, 数据丢失比例: {loss_ratio:.8f}"
    )

    # 删除标记文件
    os.remove(monthly_file_not_finish)
    # 清理日频临时文件
    if remove_daily_files:
        for file_path in daily_files:
            try:
                os.remove(file_path)
            except Exception as e:
                logger.warning(f"删除日频临时文件失败 {file_path}: {e}")


def download_trades_by_day(
    base_path: str,
    start_date: str,
    end_date: str,
    symbols: list[str],
    force_download: bool = False,
    merge_to_monthly: bool = False,
):
    """
    按日并行下载多个symbols的trades数据，可选择合并为月频文件

    Args:
        base_path: 保存数据的基础路径
        start_date: 起始日期 (格式: YYYYMMDD)
        end_date: 结束日期 (格式: YYYYMMDD)
        symbols: 交易对列表
        force_download: 是否强制重新下载
        merge_to_monthly: 是否合并为月频文件
    """
    # 生成日期范围
    start_dt = dt.datetime.strptime(start_date, "%Y%m%d")
    end_dt = dt.datetime.strptime(end_date, "%Y%m%d")

    dates = []
    current_dt = start_dt
    while current_dt <= end_dt:
        dates.append(current_dt.strftime("%Y%m%d"))
        current_dt += dt.timedelta(days=1)

    logger.info(f"准备下载 {len(symbols)} 个交易对，{len(dates)} 天的trades数据")
    logger.info(f"日期范围: {start_date} 到 {end_date}")
    logger.info(f"交易对: {symbols}")

    # 并行下载日频数据
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        for symbol in symbols:
            for date in dates:
                futures.append(
                    executor.submit(
                        download_and_convert_trades_for_day,
                        base_path,
                        date,
                        symbol,
                        force_download,
                    )
                )

        failed_tasks = 0
        completed_tasks = 0

        for future in tqdm(as_completed(futures), total=len(futures), desc="下载进度"):
            try:
                success = future.result()
                if success:
                    completed_tasks += 1
                else:
                    failed_tasks += 1
            except Exception as e:
                logger.error(f"日频下载任务失败: {e}")
                failed_tasks += 1

        logger.info(f"日频下载完成: 成功 {completed_tasks} 个，失败 {failed_tasks} 个")

    # 合并为月频文件
    if merge_to_monthly:
        logger.info("开始合并日频文件为月频文件...")

        # 获取涉及的月份
        months = set()
        for date in dates:
            date = dt.datetime.strptime(date, "%Y%m%d")
            months.add(f"{date.year}{date.month:02d}")
        for symbol in symbols:
            for month in sorted(months):
                merge_daily_trades_to_month(base_path, month, symbol)

        logger.info("月频文件合并完成")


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

        loss_ratio = trades_loss_ratio(df)

        # 保存为parquet格式，使用ZSTD压缩
        df.to_parquet(file_path, compression="zstd", index=True)

        # 删除标记文件
        os.remove(not_finish_flag_file)
        logger.info(
            f"成功保存trades数据到 {file_path},数据量: {len(df)} 条,数据丢失比例: {loss_ratio:.8f}"
        )

    except requests.exceptions.RequestException as e:
        logger.error(f"网络下载 {symbol} {month} trades数据失败: {e}")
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

    with ProcessPoolExecutor(max_workers=1) as executor:  # 降低并发数避免被限制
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


def load_symbols_with_listing_date(symbols_file_path: str) -> pd.DataFrame:
    """
    从CSV文件加载symbols及其上市日期

    Args:
        symbols_file_path: symbols.csv文件路径

    Returns:
        包含symbol和listing_date列的DataFrame
    """
    df = pd.read_csv(symbols_file_path)

    # 确保必要的列存在
    if "symbol" not in df.columns or "listing_date" not in df.columns:
        raise ValueError("symbols.csv文件必须包含'symbol'和'listing_date'列")

    # 转换listing_date为datetime类型
    df["listing_date"] = pd.to_datetime(df["listing_date"])

    return df[["symbol", "listing_date"]]


def get_symbols_listed_before_month(
    symbols_df: pd.DataFrame, target_month: str
) -> list:
    """
    获取在指定月份1号之前上市的所有symbol

    Args:
        symbols_df: 包含symbol和listing_date的DataFrame
        target_month: 目标月份 (格式: YYYYMM)

    Returns:
        符合条件的symbol列表
    """
    # 解析目标月份，构建该月1号的日期
    year = int(target_month[:4])
    month = int(target_month[4:6])
    month_first_day = datetime(year, month, 1)

    # 过滤出在该月1号之前上市的symbols
    filtered_symbols = symbols_df[symbols_df["listing_date"] < month_first_day][
        "symbol"
    ].tolist()

    return filtered_symbols


def download_trades_by_month_with_listing_filter(
    base_path: str,
    start_month: str,
    end_month: str,
    symbols_file_path: str,
    force_download: bool = False,
):
    """
    按月下载trades数据，每个月只下载在该月1号之前上市的币的数据

    Args:
        base_path: 保存数据的基础路径
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols_file_path: symbols.csv文件路径
        force_download: 是否强制重新下载
    """
    # 加载symbols及其上市日期
    logger.info(f"正在从 {symbols_file_path} 加载symbols及上市日期信息...")
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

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

    logger.info(f"准备处理 {len(months)} 个月的数据")
    logger.info(f"月份范围: {months}")

    # 对每个月份，获取符合条件的symbols并下载
    for month in months:
        # 获取在该月1号之前上市的symbols
        month_symbols = get_symbols_listed_before_month(symbols_df, month)

        logger.info(f"\n处理月份 {month}:")
        logger.info(f"  符合条件的交易对数量: {len(month_symbols)}")
        logger.info(f"  交易对列表: {month_symbols}")

        if not month_symbols:
            logger.warning(f"月份 {month} 没有符合条件的交易对，跳过")
            continue

        # 使用原有的download_trades_by_month函数下载单个月的数据
        with ProcessPoolExecutor(max_workers=2) as executor:
            futures = []
            for symbol in month_symbols:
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
            for future in tqdm(
                as_completed(futures), total=len(futures), desc=f"下载 {month} 进度"
            ):
                try:
                    future.result()
                    completed_tasks += 1
                except Exception as e:
                    logger.error(f"任务失败: {e}")
                    failed_tasks += 1

            logger.info(
                f"月份 {month} 下载完成: 成功 {completed_tasks} 个，失败 {failed_tasks} 个"
            )

    logger.info(f"\n所有月份下载完成！")


if __name__ == "__main__":
    # 构建保存路径
    base_path = os.path.join(config.datadir, config.market_type, "trades", "origin")

    # 获取symbols.csv文件路径
    symbols_file_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "symbols.csv"
    )

    # 方法一：使用新函数，根据上市日期过滤下载（推荐）
    download_trades_by_month_with_listing_filter(
        base_path=base_path,
        start_month=config.start_month,
        end_month=config.end_month,
        symbols_file_path=symbols_file_path,
        force_download=config.force_download,
    )

    # 方法二：传统方式，固定symbols列表下载（已注释）
    # download_trades_by_month(
    #     base_path=base_path,
    #     start_month=config.start_month,
    #     end_month=config.end_month,
    #     symbols=config.cs_symbols_240501_full,
    #     force_download=config.force_download,
    # )

    # 方法三：按日下载（已注释）
    # download_trades_by_day(
    #     base_path=base_path,
    #     start_date=config.start_month + "01",
    #     end_date=config.end_month + "31",
    #     symbols=config.symbols,
    #     force_download=False,
    # )
