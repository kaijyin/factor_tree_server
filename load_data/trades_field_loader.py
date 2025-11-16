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

        # 如果指定了columns，确保timestamp列也被读取
        read_columns = columns
        if columns is not None and "timestamp" not in columns:
            read_columns = ["timestamp"] + list(columns)

        df = pd.read_parquet(file_path, columns=read_columns)

        # 检查timestamp是否为列，如果是则设置为索引
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df = df.set_index("timestamp")
            df.index = df.index.as_unit("ms")
        elif df.index.name == "timestamp":
            # timestamp已经是索引，转换为datetime
            df.index = pd.to_datetime(df.index, unit="ms").as_unit("ms")
        else:
            raise ValueError(f"{file_path} 缺少 timestamp 列或索引")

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


def filter_symbols_by_amount(
    symbols: list[str],
    month: str,
    frequency: str,
    top_n: int,
) -> list[str]:
    """
    根据成交额筛选标的，返回成交额最大的前N个标的

    参数:
        symbols: 候选标的列表
        month: 月份，格式 YYYYMM
        frequency: 数据频率
        top_n: 需要筛选的标的数量

    返回:
        按成交额排序后的前N个标的列表
    """
    if top_n >= len(symbols):
        return symbols

    symbol_amounts = []
    for symbol in symbols:
        try:
            amount_df = get_trade_field_by_month(
                symbol=symbol,
                start_month=month,
                end_month=month,
                frequency=frequency,
                columns=["amount"],
                print_info=False,
            )
            total_amount = float(amount_df["amount"].fillna(0).sum())
        except Exception as e:
            logger.warning(f"加载 {symbol} 在 {month} 的成交额失败: {e}")
            total_amount = 0.0
        symbol_amounts.append((symbol, total_amount))

    # 按成交额降序排序
    symbol_amounts.sort(key=lambda x: x[1], reverse=True)

    # 返回前N个
    filtered_symbols = [s for s, _ in symbol_amounts[:top_n]]

    logger.info(
        f"月份 {month}: 从 {len(symbols)} 个标的中筛选出成交额前 {len(filtered_symbols)} 个"
    )

    return filtered_symbols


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
