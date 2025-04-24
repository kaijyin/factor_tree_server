import os
import sys
import pandas as pd
from typing import List
from datetime import datetime, timedelta
from tqdm import tqdm
import logging


logger = logging.getLogger(__name__)

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_kline(
    symbol: str, start_date: str, end_date: str, frequency: str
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
    base_path = os.path.join(config.datadir, "future/kline")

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
                base_path,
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
                base_path,
                date_str,
                frequency,
                f"{symbol.replace('/', '_').lower()}.parquet",
            )
            df = pd.read_parquet(file_path)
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


def get_target_returns(
    symbols: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    ret_frequency: str,
    data_format: str,
) -> pd.DataFrame:
    """
    加载目标收益率数据，正确处理跨天K线

    Args:
        ret_frequency: 收益率频率，如"30m"
        symbols: 交易对列表
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: K线频率，如"5m", "1m"
        data_format: 数据格式 ("parquet" 或 "csv")


    Returns:
        收益率数据框
    """
    # 计算收益率的时间步长
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    datadir = config.datadir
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
                    datadir,
                    "future/kline",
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

    # 计算每个品种的未来收益率
    returns_df = pd.DataFrame()
    returns_df["timestamp"] = combined_df["timestamp"].unique()
    returns_df = returns_df.sort_values("timestamp").reset_index()

    # 为每个品种单独计算收益率
    for symbol in symbols:
        symbol_data = combined_df[combined_df["symbol"] == symbol].copy()
        symbol_data["next_return"] = (
            symbol_data["close"].pct_change(ret_step).shift(-ret_step)
        )

        # 使用正确排序的时间戳作为基准进行合并
        symbol_returns = symbol_data[["timestamp", "next_return"]].rename(
            columns={"next_return": f"{symbol}_next_return"}
        )
        returns_df = pd.merge(returns_df, symbol_returns, on="timestamp", how="left")

    logger.info(f"成功加载 {len(symbols)} 个品种的收益率数据, {len(returns_df)} 行")

    return returns_df


# 示例调用
if __name__ == "__main__":
    symbol = "BTC/USDT"
    start_date = "20250403"
    end_date = "20250403"
    frequency = "1m"

    df = get_kline(symbol, start_date, end_date, frequency)
    print(df.head(), df.tail())
