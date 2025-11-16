import os
import sys
import pandas as pd
from typing import List
from datetime import datetime, timedelta
from tqdm import tqdm
import logging
import calendar

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


logger = logging.getLogger(__name__)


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
            frequency,
            month_str,
            f"{symbol}.parquet",
        )

        if os.path.exists(file_path):
            # 如果指定了columns，确保timestamp列也被读取
            read_columns = columns
            if columns is not None and "timestamp" not in columns:
                read_columns = ["timestamp"] + list(columns)

            df = pd.read_parquet(file_path, columns=read_columns)

            # 兼容两种格式：timestamp作为列或索引
            if "timestamp" in df.columns:
                # 新格式：timestamp是列
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df = df.set_index("timestamp")
                df.index = df.index.as_unit("ms")
            elif df.index.name == "timestamp" or pd.api.types.is_datetime64_any_dtype(
                df.index
            ):
                # 旧格式：timestamp是索引
                df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
            else:
                raise ValueError(f"数据文件 {file_path} 中缺少 'timestamp' 列或索引")

            # 只保留用户需要的列
            df = df[[c for c in columns if c in df.columns]]

            all_data.append(df)
        else:
            raise FileNotFoundError(f"文件不存在: {file_path}. 请检查数据是否已下载。")

        # 更新日期为下一个月
        current_date += pd.Timedelta(days=31)
        current_date = current_date.replace(day=1)

    result = pd.concat(all_data, axis=0)

    # 按时间排序
    if not result.index.is_monotonic_increasing:
        logger.error(f"时间戳列不是递增的，可能存在数据问题。")
        raise ValueError("时间戳列不是递增的，可能存在数据问题。")
    logger.info(
        f"成功加载 {symbol} 的 K 线数据 {start_month}-{end_month}, 共 {len(result)} 行"
    )
    return result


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
                    frequency,
                    month_str,
                    f"{symbol}.parquet",
                )

                if not os.path.exists(kline_path):
                    raise FileNotFoundError(
                        f"文件不存在: {kline_path}. 请检查数据是否已下载。"
                    )
                # 读取K线数据（不指定columns参数以便读取timestamp）
                df = pd.read_parquet(kline_path)

                # 兼容两种格式：timestamp作为列或索引
                if "timestamp" in df.columns:
                    # 新格式：timestamp是列
                    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                    df = df.set_index("timestamp")
                    df.index = df.index.as_unit("ms")
                elif (
                    df.index.name == "timestamp"
                    or pd.api.types.is_datetime64_any_dtype(df.index)
                ):
                    # 旧格式：timestamp是索引
                    df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
                else:
                    raise ValueError(
                        f"数据文件 {kline_path} 中缺少 'timestamp' 列或索引"
                    )

                # 只保留close列（timestamp已经设为索引）
                if "close" not in df.columns:
                    raise ValueError(f"数据文件 {kline_path} 中缺少 'close' 列")

                # 直接重命名close列为symbol_close
                df = df.rename(columns={"close": f"{symbol}_close"})

                month_symbols_data.append(df[f"{symbol}_close"])

            except Exception as e:
                logger.warning(f"读取{symbol} {month_str}的K线数据失败: {e}")

        month_df = pd.concat(month_symbols_data, axis=1, join="outer")

        monthly_data.append(month_df)

        # 更新日期为下一个月
        current_date += pd.Timedelta(days=31)
        current_date = current_date.replace(day=1)

    # 直接按月份concat所有数据
    result_df = pd.concat(monthly_data, axis=0)

    # 检查timestamp列是递增的
    if not result_df.index.is_monotonic_increasing:
        raise ValueError("时间戳列不是递增的，可能存在数据问题。")

    logger.info(f"成功加载 {len(symbols)} 个品种的收盘价数据, {len(result_df)} 行")

    return result_df


# 示例调用
if __name__ == "__main__":
    symbol = "BTCUSDT"
    start_month = "202401"
    end_month = "202401"
    frequency = "1m"

    df = get_kline_by_month(
        symbol=symbol, start_month=start_month, end_month=end_month, frequency=frequency
    )
    print(df.head())
