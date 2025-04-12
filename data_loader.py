import os
import pandas as pd
from datetime import datetime
import config
import logging


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/feature_bt.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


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
    end_time = datetime.strptime(end_date, "%Y%m%d")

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


# 示例调用
if __name__ == "__main__":
    symbol = "BTC/USDT"
    start_date = "20230101"
    end_date = "20230105"
    frequency = "5m"

    df = get_kline(symbol, start_date, end_date, frequency)
    print(df.head(), df.tail())
