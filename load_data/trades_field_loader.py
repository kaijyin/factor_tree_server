import os
import sys
import logging
import pandas as pd

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, create_complete_time_index

logger = logging.getLogger(__name__)

# 支持的频率
SUPPORTED_FREQUENCIES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]


def get_trade_field_by_month(
    symbol: str,
    start_month: str,
    end_month: str,
    frequency: str,
    columns: list[str] = None,
    print_info: bool = False,
) -> pd.DataFrame:
    """
    读取按月聚合的 trade fields 数据，并按时间拼接返回。

    参数:
        symbol: 交易对
        start_month: 起始月份 YYYYMM
        end_month: 截止月份 YYYYMM
        frequency: 数据频率，支持: 1m, 5m, 15m, 30m, 1h, 4h, 1d
        columns: 可选，需要读取的列名子集

    返回:
        DataFrame，索引为 datetime（由毫秒时间戳转换），列为聚合字段
    """
    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {SUPPORTED_FREQUENCIES}"
        )

    base_path = os.path.join(
        config.datadir, config.market, config.market_type, "trades", "field", frequency
    )

    # 生成月份范围
    months = get_month_range(start_month, end_month)

    parts = []
    for month in months:
        file_path = os.path.join(base_path, month, f"{symbol}.parquet")
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"文件不存在: {file_path}. 请先运行 dump_trades_field 生成。"
            )

        df = pd.read_parquet(file_path, columns=columns)

        if df.index.name != "timestamp":
            df.index.name = "timestamp"

        # 索引为毫秒整数 => 转为 datetime
        df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
        parts.append(df)

    result = pd.concat(parts, axis=0)

    full_index = create_complete_time_index(
        start_month=start_month, end_month=end_month, frequency=frequency
    )
    if not result.index.is_monotonic_increasing:
        raise ValueError("时间戳列不是递增的，可能存在数据问题。")

    if not result.index.equals(full_index):
        logger.warning(
            f"数据时间索引不完整: {len(result)}，期望: {len(full_index)}替换为完整索引"
        )
        result = result.reindex(full_index)

    if print_info:
        logger.info(
            f"成功加载 {symbol} 的 trade fields 数据 ({frequency}), 从 {start_month} 到 {end_month} 共 {len(result)} 行, 列: {list(result.columns)}"
        )
    return result


def get_multiple_symbols_trade_fields(
    symbols: list[str],
    start_month: str,
    end_month: str,
    frequency: str,
    columns: list[str] = None,
) -> pd.DataFrame:
    """
    读取多个交易对的trade fields数据，按列拼接

    参数:
        symbols: 交易对列表
        start_month: 起始月份 YYYYMM
        end_month: 截止月份 YYYYMM
        frequency: 数据频率
        columns: 可选，需要读取的列名子集

    返回:
        DataFrame，索引为时间戳，列为各交易对的字段（带symbol前缀）
    """
    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {SUPPORTED_FREQUENCIES}"
        )

    symbol_data = []
    for symbol in symbols:
        try:
            df = get_trade_field_by_month(
                symbol, start_month, end_month, frequency, columns
            )
            # 为列名添加symbol前缀
            df.columns = [f"{symbol}_{col}" for col in df.columns]
            symbol_data.append(df)
        except Exception as e:
            logger.warning(f"加载 {symbol} 数据失败: {e}")

    if not symbol_data:
        raise ValueError("没有成功加载任何交易对的数据")

    # 按时间轴拼接
    result = pd.concat(symbol_data, axis=1, join="outer")

    logger.info(
        f"成功加载 {len(symbols)} 个品种的 trade fields 数据 ({frequency}), 共 {len(result)} 行"
    )
    return result


if __name__ == "__main__":
    # 示例：加载5m频率的数据
    sym = "BTCUSDT"
    start_month = "202401"
    end_month = "202402"
    frequency = "1m"
    df = get_trade_field_by_month(
        symbol=sym,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,  # 支持多种频率
        columns=None,
    )
    print(f"加载的数据形状: {df.shape}")
    print(df.head())

    # 示例：加载多个交易对
    symbols = ["BTCUSDT", "ETHUSDT"]
    multi_df = get_multiple_symbols_trade_fields(
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        columns=["vwap", "twap"],
    )
    print(f"多品种数据形状: {multi_df.shape}")
    print(multi_df.head())
