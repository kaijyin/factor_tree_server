import pandas as pd
import numpy as np
import datetime as dt
import os


# 转化为可以dump为json字符串的格式
def serialize_for_json(obj, decimals=4):
    if isinstance(obj, pd.DataFrame):
        return obj.round(decimals).to_dict()
    elif isinstance(obj, pd.Series):
        return obj.round(decimals).to_list()
    elif isinstance(obj, np.ndarray):
        return np.round(obj, decimals).tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, (np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, float)):
        return round(float(obj), decimals)
    elif isinstance(obj, dict):
        return {k: serialize_for_json(v, decimals) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [serialize_for_json(v, decimals) for v in obj]
    else:
        return obj


def trades_loss_ratio(df: pd.DataFrame) -> float:
    df["id_diff"] = df["id"].diff().fillna(1).astype(int)
    trade_loss = 0
    not_equal_df = df[~df["id_diff"].eq(1)]
    trade_loss += not_equal_df["id_diff"].sum() - len(not_equal_df)
    loss_ratio = trade_loss / len(df) if len(df) > 0 else 0
    return loss_ratio


def filter_top_bottom_signals(
    signal_series, window=60 * 24 * 7, top_ratio=0.1, bottom_ratio=0.1
):
    """
    保留信号的前10%和后10%，中间80%设置为0

    Args:
        signal_series: 信号序列
        window: 滚动窗口大小
        top_ratio: 保留顶部信号的比例
        bottom_ratio: 保留底部信号的比例

    Returns:
        过滤后的信号序列
    """

    # 计算滚动的上下分位数
    rolling_top_threshold = signal_series.rolling(
        window=window, min_periods=window // 2
    ).quantile(1 - top_ratio)
    rolling_bottom_threshold = signal_series.rolling(
        window=window, min_periods=window // 2
    ).quantile(bottom_ratio)

    # 创建过滤后的信号
    filtered_signal = signal_series.copy()

    # 中间80%的信号设置为0
    mask = (signal_series <= rolling_top_threshold) & (
        signal_series >= rolling_bottom_threshold
    )
    filtered_signal[mask] = 0

    return filtered_signal


def create_complete_time_index(
    start_month: str, end_month: str, frequency: str
) -> pd.DatetimeIndex:
    """创建完整的时间索引，覆盖指定时间范围内的所有周期"""
    FREQUENCY_MAP = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "1h": "1H",
        "4h": "4H",
        "1d": "1D",
    }
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )
    start_time = pd.to_datetime(f"{start_month}01", format="%Y%m%d", utc=True)
    end_time = pd.to_datetime(
        f"{end_month}01", format="%Y%m%d", utc=True
    ) + pd.DateOffset(months=1)

    # 生成完整的时间索引
    complete_index = pd.date_range(
        start=start_time,
        end=end_time,
        freq=FREQUENCY_MAP[frequency],
        tz=start_time.tz,
        inclusive="left",
    )

    return complete_index


def get_month_range(start_month: str, end_month: str):
    """
    生成月份范围列表

    Args:
        start_month: 起始月份（格式：YYYYMM）
        end_month: 结束月份（格式：YYYYMM）

    Returns:
        list: 包含所有月份的列表
    """
    start = dt.datetime.strptime(start_month, "%Y%m")
    end = dt.datetime.strptime(end_month, "%Y%m")
    months = pd.date_range(start=start, end=end, freq="MS").strftime("%Y%m").tolist()
    return months


def get_previous_month(month: str) -> str:
    """
    获取给定月份的前一个月份

    Args:
        month: 当前月份（格式：YYYYMM）

    Returns:
        str: 前一个月份（格式：YYYYMM）
    """
    date = dt.datetime.strptime(month, "%Y%m")
    previous_date = date - pd.DateOffset(months=1)
    return previous_date.strftime("%Y%m")


def path_exists(path: str) -> bool:
    """
    检查路径是否存在

    Args:
        path: 要检查的路径

    Returns:
        bool: 如果路径存在则返回True，否则返回False
    """
    return os.path.exists(path)


def create_directory(path: str):
    """
    创建目录，如果目录已存在则不做任何操作

    Args:
        path: 要创建的目录路径
    """
    os.makedirs(path, exist_ok=True)


def paths(*args) -> str:
    """
    连接多个路径组件

    Args:
        *args: 路径组件

    Returns:
        str: 连接后的完整路径
    """
    return os.path.join(*args)


if __name__ == "__main__":
    import pandas as pd

    # 月初序列
    months = (
        pd.date_range(start="2024-01-01", end="2024-12-31", freq="MS")
        .strftime("%Y%m")
        .tolist()
    )

    # 月末序列
    month_ends = pd.date_range(start="2024-01-01", end="2024-12-31", freq="M")
    print("Months:", months)
    print("Month Ends:", month_ends)
    prev_month = get_previous_month("202401")
    print("Previous Month of 202401:", prev_month)
