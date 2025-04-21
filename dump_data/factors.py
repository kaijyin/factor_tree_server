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

from load_data.kline_loader import get_kline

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
    force_download: bool = False,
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

    # 构造输出文件路径
    output_dir = os.path.join(config.datadir, "future/kline", day, frequency)
    os.makedirs(output_dir, exist_ok=True)
    factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")

    # 检查文件是否已存在
    if (not force_download) and os.path.exists(factor_file):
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
    force_download: bool = False,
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
    logger.info(f"Dumping factors: {expressions}")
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

    # 从index.txt读取最大索引值，而不是从expression_mapping计算
    index_file = os.path.join(config.datadir, "future/kline", "index.txt")
    try:
        with open(index_file, "r") as f:
            max_idx = int(f.read().strip())
            print(max_idx)
    except (FileNotFoundError, ValueError):
        logger.warning(
            f"Index file not found or invalid, using max index in prev expression."
        )
        max_idx = max(expression_mapping.values(), default=0)

    # 为新表达式分配 idx
    for expression in expressions:
        if expression not in expression_mapping:
            max_idx += 1
            expression_mapping[expression] = max_idx

    # 保存更新后的索引到文件
    with open(index_file, "w") as f:
        f.write(str(max_idx))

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
                        force_download,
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


def remove_factors(
    expressions: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    data_format: str = "parquet",
):
    """
    删除不在表达式列表中的因子文件

    Args:
        expressions: 要保留的因子表达式列表
        start_date: 开始日期
        end_date: 结束日期
        frequency: 数据频率
        data_format: 数据格式，默认为parquet
    """
    logger.info(f"开始删除不在表达式列表中的因子文件...")

    # 构建映射文件路径，与dump_factors保持一致
    mapping_file = os.path.join(
        config.datadir, "future/kline", "expression_mapping.json"
    )

    # 读取现有的表达式映射
    try:
        with open(mapping_file, "r", encoding="utf-8") as f:
            expression_mapping = json.load(f)
    except FileNotFoundError:
        logger.warning(f"映射文件不存在: {mapping_file}")
        return

    # 将需要保留的表达式转换为集合，方便查找
    expressions_set = set(expressions)

    # 找出要删除的因子（在映射中但不在expressions列表中）
    factors_to_remove = [
        factor for factor in expression_mapping.keys() if factor not in expressions_set
    ]

    if not factors_to_remove:
        logger.info("没有需要删除的有效因子文件")

    else:
        logger.info(f"将删除 {len(factors_to_remove)} 个有效因子的数据")

    # 生成日期范围
    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    # 删除因子文件
    removed_count = 0
    for factor in factors_to_remove:
        factor_idx = expression_mapping[factor]

        # 遍历日期范围，删除每一天的因子文件
        for day in date_range:
            # 构造与dump_factors相同路径的文件
            output_dir = os.path.join(config.datadir, "future/kline", day, frequency)
            factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")

            if os.path.exists(factor_file):
                try:
                    os.remove(factor_file)
                    removed_count += 1
                except Exception as e:
                    logger.error(f"删除因子文件失败: {factor_file}, 错误: {e}")

        # 从映射中删除该表达式
        expression_mapping.pop(factor)

    # 防止因子文件在某个日期内被删除后，在其他日期内仍然存在
    logger.info("开始删除残留的因子文件...")
    # 获取保留表达式对应的索引集合
    indices_to_keep = set(expression_mapping.values())
    # 找出文件中可能存在的最大索引值
    try:
        index_file = os.path.join(config.datadir, "future/kline", "index.txt")
        with open(index_file, "r") as f:
            max_possible_idx = int(f.read().strip())
    except (FileNotFoundError, ValueError):
        # 如果索引文件不存在，使用映射中的最大索引
        max_possible_idx = max(indices_to_keep, default=0)

    # 遍历所有可能的索引
    unknown_removed_count = 0
    for idx in range(1, max_possible_idx + 1):
        if idx not in indices_to_keep:
            for day in date_range:
                output_dir = os.path.join(
                    config.datadir, "future/kline", day, frequency
                )
                factor_file = os.path.join(output_dir, f"factor_{idx}.{data_format}")
                if os.path.exists(factor_file):
                    try:
                        os.remove(factor_file)
                        unknown_removed_count += 1
                    except Exception as e:
                        logger.error(f"删除未知因子文件失败: {factor_file}, 错误: {e}")

    logger.info(f"已删除 {unknown_removed_count} 个未知表达式的残留因子文件")

    # 保存更新后的映射文件
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(expression_mapping, f, ensure_ascii=False, indent=4)

    logger.info(
        f"因子清理完成，共删除了 {len(factors_to_remove)} 个因子的 {removed_count} 个文件"
    )
    logger.info(f"表达式映射已更新并保存到: {mapping_file}")


def sync_factors(
    csv_file: str,
    symbols: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    data_format: str = "parquet",
    filter_deleted: bool = False,
    force_download: bool = False,
    remain_others: bool = False,
):
    """
    从CSV文件同步因子数据，生成CSV中的因子数据，并删除不在CSV中的因子数据

    Args:
        csv_file: 因子表达式CSV文件路径
        symbols: 股票代码列表
        start_date: 开始日期
        end_date: 结束日期
        frequency: 数据频率
        data_format: 数据格式，默认为parquet
        filter_deleted: 是否过滤掉标记为删除的因子
        force_download: 是否强制重新计算因子数据
    """
    logger.info(f"开始从CSV文件同步因子数据: {csv_file}")

    # 读取CSV文件
    try:
        df = pd.read_csv(csv_file)

        # 检查所需列是否存在
        if "expression" not in df.columns:
            logger.error(f"CSV文件中缺少必要的'expression'列: {csv_file}")
            return

        # 根据filter_deleted参数决定是否过滤掉标记为删除的因子
        if filter_deleted and "delete" in df.columns:
            expressions = (
                df[df["delete"] == False]["expression"].dropna().unique().tolist()
            )
            logger.info(
                f"从CSV中加载了{len(expressions)}个有效因子表达式（已过滤删除标记）"
            )
        else:
            expressions = df["expression"].dropna().unique().tolist()
            logger.info(f"从CSV中加载了{len(expressions)}个有效因子表达式")

        # 如果没有有效表达式则退出
        if not expressions:
            logger.warning("没有找到有效的因子表达式，操作取消")
            return

        # 1. 生成CSV中的因子数据
        logger.info("开始生成因子数据...")
        dump_factors(
            symbols=symbols,
            expressions=expressions,
            start_date=start_date,
            end_date=end_date,
            frequency=frequency,
            data_format=data_format,
            force_download=force_download,
        )

        # 2. 删除不在CSV中的因子数据
        logger.info("开始清理不需要的因子数据...")
        if not remain_others:
            # TODO: 增加的时候可以后面再增加,这样可能导致mapping里有的因子在有的日期有，有的日期没有
            # 但不影响，只要删除的时候是大日期范围的删除，这样就不会有残留的数据没删除，就不会有一致性问题
            # 删除的时候一定要保证大范围删除，不能只删一部分
            # 不过也可以通过强制下载参数来覆盖
            remove_factors(
                expressions=expressions,
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                data_format=data_format,
            )

        logger.info(f"因子数据同步完成，共处理{len(expressions)}个因子")

    except Exception as e:
        logger.error(f"同步因子数据时发生错误: {e}")
        raise


if __name__ == "__main__":

    filtered_features_path = config.filtered_features_file_path
    # 调用 dump_factors 函数
    sync_factors(
        csv_file=filtered_features_path,
        symbols=config.symbols,  # 从配置中读取 symbols
        start_date=config.factor_start_date,
        end_date=config.factor_end_date,
        frequency=config.frequency,
        data_format=config.data_format,
        filter_deleted=False,
        force_download=False,  # 强制下载最新数据
        remain_others=False,
    )
