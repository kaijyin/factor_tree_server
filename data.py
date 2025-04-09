import os
import pandas as pd
from datetime import datetime
from config import datadir  # 从 config.py 中导入 datadir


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
    base_path = os.path.join(datadir, "future/kline")

    # 将日期字符串转换为 datetime 对象
    start_time = datetime.strptime(start_date, "%Y%m%d")
    end_time = datetime.strptime(end_date, "%Y%m%d")

    # 初始化空的 DataFrame
    all_data = []

    # 遍历日期范围
    current_date = start_time
    while current_date <= end_time:
        # 构造文件路径
        date_str = current_date.strftime("%Y%m%d")
        file_path = os.path.join(
            base_path, date_str, frequency, f"{symbol.replace('/', '_').lower()}.csv"
        )

        # 检查文件是否存在
        if os.path.exists(file_path):
            # 读取文件数据
            df = pd.read_csv(
                file_path, parse_dates=["timestamp"], index_col="timestamp"
            )
            all_data.append(df)
        else:
            print(f"文件不存在: {file_path}")

        # 更新日期为下一天
        current_date += pd.Timedelta(days=1)

    # 合并所有数据
    if all_data:
        result = pd.concat(all_data)
        # 按时间排序
        result.sort_index(inplace=True)
        return result
    else:
        print("未找到任何数据")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


# 示例调用
if __name__ == "__main__":
    symbol = "BTC/USDT"
    start_date = "20230101"
    end_date = "20230105"
    frequency = "5m"

    df = get_kline(symbol, start_date, end_date, frequency)
    print(df.head(), df.tail())
