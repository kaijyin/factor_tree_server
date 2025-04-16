from concurrent.futures import ThreadPoolExecutor, as_completed
import factor_tree_py as ft
import json
import os
import pandas as pd
import numpy as np
from typing import List, Dict
import logging
import sys

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from factor_tree_server.load_data.kline_loader import get_kline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/feature_bt.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def process_factor_for_day(
    day: str,
    symbols: List[str],
    expression: str,
    frequency: str,
    factor_idx: int,
    data_format: str = "parquet",
):
    """
    计算某一天的单个因子的值，并保存为指定格式的文件（csv 或 parquet）。

    参数:
        day: 日期（格式：YYYYMMDD）
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式
        frequency: 时间频率，例如 "5m"
        factor_idx: 因子编号
        data_format: 文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）
    """
    logger.info(f"Processing factor {factor_idx} for day {day}")

    # 构造输出文件路径
    output_dir = os.path.join(config.datadir, "future/kline", day, frequency)
    os.makedirs(output_dir, exist_ok=True)
    factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")

    # 检查文件是否已存在
    if os.path.exists(factor_file):
        logger.info(f"Factor file already exists: {factor_file}, skipping computation.")
        return

    # 获取当天的所有 symbols 的数据
    start_date = day
    end_date = (pd.to_datetime(day) + pd.Timedelta(days=1)).strftime(
        "%Y%m%d"
    )  # 左闭右开区间
    data_frames = []
    for symbol in symbols:
        df = get_kline(symbol, start_date, end_date, frequency)
        if df.empty:
            logger.warning(f"No K-line data available for symbol: {symbol} on {day}")
            continue
        df["symbol"] = symbol  # 添加品种标识
        data_frames.append(df)

    if not data_frames:
        logger.warning(f"No data available for any symbols on {day}")
        return

    # 合并所有 symbols 的数据
    combined_df = (
        pd.concat(data_frames).sort_values(by=["timestamp", "symbol"]).reset_index()
    )

    # 初始化因子树
    stock_count = len(symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    logger.info(f"Factor tree created for expression: {expression}")

    # 初始化因子值存储
    factor_values = []

    # 按时间戳分组计算因子值
    for timestamp, group in combined_df.groupby("timestamp"):
        # 创建批处理数据字典
        data = {
            "open": group["open"].values.astype(np.float64),
            "high": group["high"].values.astype(np.float64),
            "low": group["low"].values.astype(np.float64),
            "close": group["close"].values.astype(np.float64),
            "volume": group["volume"].values.astype(np.float64),
        }

        # 批量更新因子树
        factor_values.append(factor_tree.update(data))

    # 转换因子值为 DataFrame，每列是一个 symbol
    factor_df = pd.DataFrame(
        {
            symbol.replace("/", "_").lower(): [
                factor_values[i][j] for i in range(len(factor_values))
            ]
            for j, symbol in enumerate(symbols)
        },
        index=combined_df["timestamp"].unique(),
    )

    # 设置索引名称
    factor_df.index.name = "timestamp"

    # 保存因子值到指定格式的文件
    try:
        if data_format == "parquet":
            factor_df.to_parquet(factor_file, compression="snappy", index=True)
        elif data_format == "csv":
            factor_df.to_csv(factor_file, index=True)
        else:
            raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")
        logger.info(f"Factor {factor_idx} saved to: {factor_file}")
    except Exception as e:
        logger.error(f"Failed to save factor {factor_idx} for day {day}: {e}")


def dump_factors(
    symbols: List[str],
    expressions: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    data_format: str = "parquet",
):
    """
    并行计算一批因子的结果，并按天保存到 parquet 文件，同时更新表达式映射文件。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expressions: 因子表达式列表
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"
    """
    logger.info(f"Dumping factors for symbols: {symbols}")
    logger.info(f"Expressions: {expressions}")
    logger.info(
        f"Start date: {start_date}, end date: {end_date}, frequency: {frequency}"
    )

    # 生成日期范围
    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    # 加载或初始化表达式映射
    mapping_file = os.path.join(
        config.datadir, "future/kline", "expression_mapping.json"
    )
    if os.path.exists(mapping_file):
        with open(mapping_file, "r", encoding="utf-8") as f:
            expression_mapping = json.load(f)
    else:
        expression_mapping = {}

    # 为新表达式分配 idx
    max_idx = max(expression_mapping.values(), default=0)
    for expression in expressions:
        if expression not in expression_mapping:
            max_idx += 1
            expression_mapping[expression] = max_idx

    # 使用线程池并行处理
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = []
        for day in date_range:
            for expression in expressions:
                idx = expression_mapping[expression]
                futures.append(
                    executor.submit(
                        process_factor_for_day,
                        day,
                        symbols,
                        expression,
                        frequency,
                        idx,
                        data_format,
                    )
                )

        # 等待所有任务完成
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Error in processing: {e}")

    # 保存更新后的表达式映射文件
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(expression_mapping, f, ensure_ascii=False, indent=4)
    logger.info(f"Expression mapping updated and saved to: {mapping_file}")


if __name__ == "__main__":

    # 读取 filtered_features.csv 文件
    filtered_features_path = f"{config.logdir}/filtered_features.csv"
    df = pd.read_csv(filtered_features_path)
    expressions = df["expression"].dropna().unique().tolist()
    print(len(expressions), "个因子表达式")
    # 调用 dump_factors 函数
    dump_factors(
        symbols=config.symbols,  # 从配置中读取 symbols
        expressions=expressions,
        start_date=config.start_date,
        end_date=config.end_date,
        frequency=config.frequency,
        data_format=config.data_format,
    )
