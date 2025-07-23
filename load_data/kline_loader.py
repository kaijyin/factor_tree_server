import os
import sys
import pandas as pd
from typing import List
from datetime import datetime, timedelta
from tqdm import tqdm
import calendar
import logging


logger = logging.getLogger(__name__)

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_kline_by_day(
    symbol: str,
    start_date: str,
    end_date: str,
    frequency: str,
    columns: List[str] = ["open", "high", "low", "close", "volume"],
) -> pd.DataFrame:
    """
    从本地文件中读取指定时间范围的 K 线数据

    参数:
        symbol: 交易对（如 "BTC/USDT"）
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率（如 "5m", "1m"）

    返回:
        包含指定时间范围的 K 线数据的 Pandas DataFrame
    """
    # 数据存储的基础路径
    kline_base_path = os.path.join(config.datadir, config.market_type, "kline")

    # 将日期字符串转换为 datetime 对象
    start_time = datetime.strptime(start_date, "%Y%m%d")
    # 处理结束日期，确保包含结束日期
    end_time = datetime.strptime(end_date, "%Y%m%d") + timedelta(days=1)

    # 初始化空的 DataFrame
    all_data = []

    # 遍历日期范围
    current_date = start_time
    while current_date < end_time:
        # 构造文件路径
        date_str = current_date.strftime("%Y%m%d")

        if config.data_format == "csv":
            # 读取文件数据
            file_path = os.path.join(
                kline_base_path,
                date_str,
                frequency,
                f"{symbol.replace('/', '_').lower()}.csv",
            )
            df = pd.read_csv(
                file_path, parse_dates=["timestamp"], index_col="timestamp"
            )
            all_data.append(df)
        elif config.data_format == "parquet":
            file_path = os.path.join(
                kline_base_path,
                date_str,
                frequency,
                f"{symbol.replace('/', '_').lower()}.parquet",
            )
            df = pd.read_parquet(file_path, columns=columns)
            all_data.append(df)
        if all_data[-1].empty:
            logger.warning(
                f"No data found for {symbol} on {date_str} with frequency {frequency}, skipping this date."
            )
            all_data.pop()

        # 更新日期为下一天
        current_date += pd.Timedelta(days=1)

    # 合并所有数据
    if all_data:
        result = pd.concat(all_data)
        # 按时间排序
        result.sort_index(inplace=True)
        return result
    else:
        logger.error(f"No data found for {symbol} from {start_date} to {end_date}.")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


def get_target_price_by_day(
    symbols: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
) -> pd.DataFrame:
    """
    加载指定交易对的时间序列价格

    Args:
        symbols: 交易对列表
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: K线频率，如"5m", "1m"

    Returns:
        对数收益率数据框
    """
    import numpy as np  # 添加numpy导入

    kline_base_path = os.path.join(config.datadir, config.market_type, "kline")
    # 存储所有K线数据，以便按时间排序处理
    all_klines = []
    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    for symbol in tqdm(symbols, desc="加载收益率数据"):
        for day in date_range:
            try:
                # 构建K线文件路径
                kline_path = os.path.join(
                    kline_base_path,
                    day,
                    frequency,
                    f"{symbol.lower().replace('/', '_')}.parquet",
                )

                if not os.path.exists(kline_path):
                    continue

                # 读取K线数据
                df = pd.read_parquet(kline_path, columns=["timestamp", "close"])

                # 保留原始索引中的时间戳信息
                if df.index.name == "timestamp":
                    df = df.reset_index()

                # 确保时间戳是datetime类型，但保留其原始日期时间信息
                if "timestamp" in df.columns:
                    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                        df["timestamp"] = pd.to_datetime(df["timestamp"])

                    df["symbol"] = symbol

                    # 只保留需要的列
                    all_klines.append(df[["timestamp", "symbol", "close"]])

            except Exception as e:
                logger.warning(f"读取{symbol} {day}的K线数据失败: {e}")

    if not all_klines:
        raise ValueError("没有加载到任何K线数据")

    # 合并所有K线数据
    combined_df = pd.concat(all_klines, ignore_index=True)

    # 按时间戳和品种排序，确保时间序列正确
    combined_df = combined_df.sort_values(["timestamp", "symbol"]).reset_index(
        drop=True
    )

    returns_df = pd.DataFrame()
    returns_df["timestamp"] = combined_df["timestamp"].unique()
    returns_df = returns_df.sort_values("timestamp").reset_index()

    for symbol in symbols:
        symbol_data = combined_df[combined_df["symbol"] == symbol].copy()

        # 使用正确排序的时间戳作为基准进行合并
        symbol_returns = symbol_data[["timestamp", "close"]].rename(
            columns={"close": f"{symbol.lower().replace('/', '_')}_close"}
        )
        returns_df = pd.merge(returns_df, symbol_returns, on="timestamp", how="left")

    logger.info(f"成功加载 {len(symbols)} 个品种的收盘价数据, {len(returns_df)} 行")

    return returns_df


def get_kline_by_month(
    symbol: str,
    start_month: str,
    end_month: str,
    frequency: str,
    columns: List[str] = ["open", "high", "low", "close", "volume"],
) -> pd.DataFrame:
    """
    从本地文件中读取指定月份范围的 K 线数据

    参数:
        symbol: 交易对（如 "BTC/USDT"）
        start_month: 起始月份（格式：YYYYMM）
        end_month: 截止月份（格式：YYYYMM）
        frequency: 时间频率（如 "5m", "1m"）

    返回:
        包含指定月份范围的 K 线数据的 Pandas DataFrame
    """
    # 数据存储的基础路径
    kline_base_path = os.path.join(config.datadir, config.market_type, "kline")

    # 将月份字符串转换为 datetime 对象
    start_time = datetime.strptime(start_month, "%Y%m")
    end_time = datetime.strptime(end_month, "%Y%m")

    # 计算下个月的第一天
    _, last_day = calendar.monthrange(
        end_time.year, end_time.month
    )  # 获取该月的最后一天
    end_time = end_time.replace(day=last_day) + timedelta(days=1)  # 下个月的第一天

    # 初始化空的 DataFrame
    all_data = []

    # 遍历月份范围
    current_date = start_time
    while current_date < end_time:
        # 构造文件路径
        month_str = current_date.strftime("%Y%m")
        file_path = os.path.join(
            kline_base_path,
            month_str,
            frequency,
            f"{symbol.replace('/', '_').lower()}.parquet",
        )

        if os.path.exists(file_path):
            df = pd.read_parquet(file_path, columns=columns)
            all_data.append(df)
        else:
            logger.warning(
                f"No data found for {symbol} in {month_str} with frequency {frequency}"
            )

        # 更新日期为下一个月
        current_date += pd.Timedelta(days=31)
        current_date = current_date.replace(day=1)

    # 合并所有数据
    if all_data:
        result = pd.concat(all_data)
        # 按时间排序
        if not result.index.is_monotonic_increasing:
            logger.error(f"时间戳列不是递增的，可能存在数据问题。")
            result.sort_index(inplace=True)
        return result
    else:
        logger.error(f"No data found for {symbol} from {start_month} to {end_month}.")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


def get_target_price_by_month(
    symbols: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
) -> pd.DataFrame:
    """
    加载指定交易对的时间序列价格（按月读取）

    Args:
        symbols: 交易对列表
        start_month: 起始月份（格式：YYYYMM）
        end_month: 截止月份（格式：YYYYMM）
        frequency: K线频率，如"5m", "1m"

    Returns:
        价格数据框
    """
    kline_base_path = os.path.join(config.datadir, config.market_type, "kline")

    # 将月份字符串转换为 datetime 对象
    start_time = datetime.strptime(start_month, "%Y%m")
    end_time = datetime.strptime(end_month, "%Y%m")

    # 计算下个月的第一天
    _, last_day = calendar.monthrange(
        end_time.year, end_time.month
    )  # 获取该月的最后一天
    end_time = end_time.replace(day=last_day) + timedelta(days=1)  # 下个月的第一天

    # 按月份存储数据
    monthly_data = []

    # 遍历月份范围
    current_date = start_time
    while current_date < end_time:
        month_str = current_date.strftime("%Y%m")
        month_symbols_data = []

        for symbol in symbols:
            try:
                # 构建K线文件路径
                kline_path = os.path.join(
                    kline_base_path,
                    month_str,
                    frequency,
                    f"{symbol.lower().replace('/', '_')}.parquet",
                )

                if not os.path.exists(kline_path):
                    logger.warning(
                        f"No data found for {symbol} in {month_str} with frequency {frequency}"
                    )
                    continue

                # 读取K线数据
                df = pd.read_parquet(kline_path, columns=["timestamp", "close"])

                # 保留原始索引中的时间戳信息
                if df.index.name == "timestamp":
                    df = df.reset_index()

                # 确保时间戳是datetime类型
                if "timestamp" in df.columns:
                    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                        df["timestamp"] = pd.to_datetime(df["timestamp"])

                    # 直接重命名close列为symbol_close
                    df = df.rename(
                        columns={"close": f"{symbol.lower().replace('/', '_')}_close"}
                    )

                    month_symbols_data.append(
                        df[["timestamp", f"{symbol.lower().replace('/', '_')}_close"]]
                    )

            except Exception as e:
                logger.warning(f"读取{symbol} {month_str}的K线数据失败: {e}")

        # 如果该月有数据，按timestamp合并所有symbol的数据
        if month_symbols_data:
            month_df = month_symbols_data[0]
            for symbol_df in month_symbols_data[1:]:
                month_df = pd.merge(month_df, symbol_df, on="timestamp", how="outer")
            monthly_data.append(month_df)

        # 更新日期为下一个月
        current_date += pd.Timedelta(days=31)
        current_date = current_date.replace(day=1)

    if not monthly_data:
        raise ValueError("没有加载到任何K线数据")

    # 直接按月份concat所有数据
    result_df = pd.concat(monthly_data, ignore_index=True)

    # 检查timestamp列是递增的
    if not result_df["timestamp"].is_monotonic_increasing:
        logger.error("时间戳列不是递增的，可能存在数据问题。")

    logger.info(f"成功加载 {len(symbols)} 个品种的收盘价数据, {len(result_df)} 行")

    return result_df


# 示例调用
if __name__ == "__main__":
    symbol = "BTC/USDT"
    start_month = "202401"
    end_month = "202401"
    frequency = "1m"

    df = get_kline_by_month(
        symbol=symbol, start_month=start_month, end_month=end_month, frequency=frequency
    )
    print(df.head(), df.tail())
    start_date = "20240101"
    end_date = "20240101"

    df = get_kline_by_day(
        symbol=symbol, start_date=start_date, end_date=end_date, frequency=frequency
    )
    print(df.head(), df.tail())
