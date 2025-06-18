from concurrent.futures import ThreadPoolExecutor, as_completed
import factor_tree_py as ft
import json
import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import logging
import sys

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from load_data.kline_loader import get_kline_by_day, get_kline_by_month
from load_data.factor_loader import load_factor_mapping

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
    base_dir: str,
    day: str,
    symbols: List[str],
    frequency: str,
    factor_idx: int,
    factor_tree: ft.FactorTree,
    columns: List[str] = ["open", "high", "low", "close", "volume"],
    data_format: str = "parquet",
    force_download: bool = False,
):
    """
    计算某一天的单个因子的值，并保存为指定格式的文件（csv 或 parquet）。

    参数:
        base_dir: 下载数据的基础目录
        day: 日期（格式：YYYYMMDD）
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        frequency: 时间频率，例如 "5m"
        factor_idx: 因子编号
        columns: 因子计算所需的列名列表
        factor_tree: 因子树对象
        data_format: 文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）
    """

    # 构造输出文件路径
    output_dir = os.path.join(base_dir, day, frequency)
    os.makedirs(output_dir, exist_ok=True)
    factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")

    # NOTE:如果有部分数据已经下载可以跳过，但前面窗口部分应该需要重新计算.
    # 即应该把enddate设置得长一点，而不是上一次下载的startdate,覆盖掉窗口的状态区域
    # 或者单独再设置强制重新计算的参数，再在开始哪几天重新计算一下

    # 获取当天的所有 symbols 的数据,左闭右闭区间
    start_date = day
    end_date = day

    data_frames = []
    for symbol in symbols:
        df = get_kline_by_day(symbol, start_date, end_date, frequency, columns=columns)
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

    # 初始化因子值存储
    factor_values = []

    # 按时间戳分组计算因子值
    for timestamp, group in combined_df.groupby("timestamp"):
        # 创建批处理数据字典
        data = {
            col: group[col].values.astype(np.float64)
            for col in columns
            if col in group.columns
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

    # 保存因子值和状态到指定格式的文件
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


def process_factor_across_dates(
    base_dir: str,
    expression: str,
    expression_mapping: Dict[str, int],
    date_range: List[str],
    symbols: List[str],
    frequency: str,
    data_format: str = "parquet",
    force_download: bool = False,
):
    """
    按日期顺序处理单个因子在所有时间段上的计算
    # 不支持中断，如果中断了就重新计算

    参数:
        base_dir: 基础目录
        expression: 因子表达式
        expression_mapping: 表达式到因子ID的映射字典
        date_range: 要处理的日期范围，按顺序排列
        symbols: 交易品种列表
        frequency: 数据频率，如"1m", "5m"
        data_format: 输出文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）
        force_download: 是否强制重新计算，即使文件已存在

    返回:
        None，计算结果直接写入文件
    """

    # 获取因子ID
    if expression not in expression_mapping:
        logger.error(f"表达式未在映射中找到: {expression}")
        return

    factor_idx = expression_mapping[expression]
    start_date = date_range[0]
    end_date = date_range[-1]

    end_factor_state_file = os.path.join(
        base_dir, end_date, frequency, f"factor_{factor_idx}.state"
    )
    not_finish_flag_file = end_factor_state_file + ".not_finish"
    # 如果文件存在且没有.not_finish标记，则跳过计算
    # 检查文件是否已存在
    if (
        (not force_download)
        and (not os.path.exists(not_finish_flag_file))
        and os.path.exists(end_factor_state_file)
    ):
        logger.info(
            f"Factor file already exists: {end_factor_state_file}, skipping computation."
        )
        return

    logger.info(f"开始处理因子 {factor_idx}: {expression}")

    # 创建标记文件，表示正在下载
    with open(not_finish_flag_file, "w") as f:
        f.write("正在下载因子数据...")

    # 初始化因子树
    stock_count = len(symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    columns = ft.FactorTree.get_input_names(expression)

    prev_date_str = (
        datetime.strptime(start_date, "%Y%m%d") - timedelta(days=1)
    ).strftime("%Y%m%d")
    # 前一天的状态文件路径
    factor_prev_state_file = os.path.join(
        base_dir, prev_date_str, frequency, f"factor_{factor_idx}.state"
    )

    # 从前一天的状态文件加载状态
    # NOTE:注意，同一个因子只能按照日期串行计算，因为是有状态的
    if os.path.exists(factor_prev_state_file):
        factor_tree.load_checkpoint(factor_prev_state_file)
    else:
        logger.warning(
            f"因子: {expression} 前一天的状态文件不存在: {factor_prev_state_file}"
        )

    # 追踪处理进度
    total_days = len(date_range)
    processed_days = 0
    # 按日期顺序处理
    for day in date_range:
        try:
            # 处理单日因子
            process_factor_for_day(
                base_dir=base_dir,
                day=day,
                symbols=symbols,
                expression=expression,
                frequency=frequency,
                factor_idx=factor_idx,
                factor_tree=factor_tree,
                data_format=data_format,
                force_download=force_download,
                columns=columns,
            )

            processed_days += 1

        except Exception as e:
            logger.error(f"处理因子 {factor_idx} 日期 {day} 时出错: {str(e)}")
            # 记录详细的错误堆栈
            logger.exception("详细错误信息:")
            raise

    factor_tree.save_checkpoint(end_factor_state_file)

    # 删除.not_finish标记文件
    os.remove(not_finish_flag_file)

    logger.info(f"因子 {factor_idx} 处理完成。总天数: {total_days}, ")


def dump_factors_by_day(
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
    base_dir = os.path.join(config.datadir, config.market_type, "factors")

    # 生成日期范围
    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    # 加载或初始化表达式映射
    # NOTE: 注意,mapping_file和index都只增加，不删除,防止反复删除下载导致的索引不一致
    mapping_file = os.path.join(base_dir, "expression_mapping.json")
    if os.path.exists(mapping_file):
        with open(mapping_file, "r", encoding="utf-8") as f:
            expression_mapping = json.load(f)
    else:
        expression_mapping = {}

    # 从index.txt读取最大索引值，而不是从expression_mapping计算
    index_file = os.path.join(base_dir, "index.txt")
    try:
        with open(index_file, "r") as f:
            max_idx = int(f.read().strip())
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

    # 保存更新后的表达式映射文件
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(expression_mapping, f, ensure_ascii=False, indent=4)
    logger.info(f"Expression mapping updated and saved to: {mapping_file}")

    # 使用线程池按因子并行处理
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []

        # 外层循环为表达式，每个表达式作为一个独立任务提交
        for expression in expressions:
            # 提交整个因子的处理任务
            futures.append(
                executor.submit(
                    process_factor_across_dates,
                    base_dir=base_dir,
                    expression=expression,
                    expression_mapping=expression_mapping,
                    date_range=date_range,
                    symbols=symbols,
                    frequency=frequency,
                    data_format=data_format,
                    force_download=force_download,
                )
            )

        # 等待所有因子处理完成
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Fatal error in factor processing: {e}")


logger.info(f"All factors dumped successfully.")


def remove_factors_by_day(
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
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    expressions_mapping = load_factor_mapping()

    # 将需要保留的表达式转换为集合，方便查找
    expressions_set = set(expressions)

    # 找出要删除的因子（在映射中但不在expressions列表中）
    factors_to_remove = [
        factor for factor in expressions_mapping.keys() if factor not in expressions_set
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
            output_dir = os.path.join(base_dir, day, frequency)
            factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")

            if os.path.exists(factor_file):
                os.remove(factor_file)
                removed_count += 1
            state_file = os.path.join(output_dir, f"factor_{factor_idx}.state")
            if os.path.exists(state_file):
                os.remove(state_file)
                removed_count += 1

    logger.info(
        f"因子清理完成，共删除了 {len(factors_to_remove)} 个因子的 {removed_count} 个文件"
    )


def sync_factors_by_day(
    csv_file: str,
    symbols: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    data_format: str = "parquet",
    filter_deleted: bool = False,
    force_download: bool = False,
    remove_others: bool = False,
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
        dump_factors_by_day(
            symbols=symbols,
            expressions=expressions,
            start_date=start_date,
            end_date=end_date,
            frequency=frequency,
            data_format=data_format,
            force_download=force_download,
        )

        # 2. 删除不在CSV中的因子数据
        if remove_others:
            logger.info("开始清理不需要的因子数据...")
            remove_factors_by_day(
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


def CheckStateForOneDay(
    base_dir: str,
    month: str,
    symbols: List[str],
    frequency: str,
    factor_idx: int,
    factor_tree: ft.FactorTree,
    data_format: str = "parquet",
) -> bool:
    """
    检查某一天的单个因子的状态文件是否存在
    参数:
        base_dir: 下载数据的基础目录
        month: 月份（格式：YYYYMM）
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        frequency: 时间频率，例如 "5m"
        factor_idx: 因子编号
        factor_tree: 因子树对象
        data_format: 文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）
    """
    # 构造输出文件路径
    output_dir = os.path.join(base_dir, month, frequency)
    os.makedirs(output_dir, exist_ok=True)
    factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")

    # 获取当月第一天的日期字符串
    first_day = f"{month}01"  # 例如 "20231201"

    # 获取当月第一天的K线数据，仅获取第一个symbol的数据
    first_symbol = symbols[0]
    df = get_kline_by_day(first_symbol, first_day, first_day, frequency)

    if df.empty:
        return False
    if df.index.name == "timestamp":
        df = df.reset_index()
    # 计算一天的因子值
    factor_values = []
    timestamps = []
    for _, row in df.iterrows():
        timestamps.append(row["timestamp"])
        data = {
            "open": np.array([row["open"]], dtype=np.float64),
            "high": np.array([row["high"]], dtype=np.float64),
            "low": np.array([row["low"]], dtype=np.float64),
            "close": np.array([row["close"]], dtype=np.float64),
            "volume": np.array([row["volume"]], dtype=np.float64),
        }
        # 获取计算结果（因为只传入一个symbol的数据，所以结果是一个只有一个元素的数组）
        value = factor_tree.update(data)[0]
        factor_values.append(value)

    if not factor_values:
        logger.warning(f"No factor values calculated for {first_symbol} on {first_day}")
        return True

    # 转换symbol格式以匹配保存的文件中的列名
    symbol_col = first_symbol.replace("/", "_").lower()
    # 读取已保存的因子文件中的值进行比较
    if data_format == "parquet":
        saved_df = pd.read_parquet(factor_file, columns=["timestamp", symbol_col])
        if "timestamp" in saved_df.columns:
            saved_df.set_index("timestamp", inplace=True)

    else:
        saved_df = pd.read_csv(factor_file, index_col="timestamp")

    # 验证所有时间点的因子值
    mismatched_count = 0
    num = 100
    for i, timestamp in enumerate(timestamps):
        num -= 1
        if num <= 0:
            break
        if timestamp in saved_df.index:
            saved_value = saved_df.loc[timestamp, symbol_col]
            calc_value = factor_values[i]

            # 使用相对误差进行比较
            if abs(calc_value - saved_value) / (abs(saved_value) + 1e-10) >= 1e-6:
                mismatched_count += 1
                if mismatched_count <= 3:  # 只记录前几个不匹配的值，避免日志过多
                    logger.warning(
                        f"Factor value mismatch at {timestamp}: calculated={calc_value}, saved={saved_value}"
                    )
        else:
            mismatched_count += 1
            if mismatched_count <= 3:
                logger.warning(f"Timestamp {timestamp} not found in saved factor file")

    # 总结验证结果
    total_points = len(timestamps)
    match_rate = (
        (total_points - mismatched_count) / total_points if total_points > 0 else 0
    )

    if mismatched_count == 0:
        logger.info(
            f"All {total_points} factor values match for {first_symbol} on {first_day}"
        )
        return True
    else:
        logger.warning(
            f"Factor validation failed: {mismatched_count}/{total_points} values mismatched ({match_rate*100:.2f}% match)"
        )
        return False


def check_factor_file_columns(factor_file, symbols, data_format="parquet"):
    """
    检查因子文件是否包含所有交易品种的列

    参数:
        factor_file: 因子文件路径
        symbols: 所有应包含的交易品种列表
        data_format: 文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）

    返回:
        bool: 如果所有品种都存在则返回True，否则返回False
    """
    try:
        # 读取文件获取列名
        if data_format == "parquet":
            # 只读取列名，不加载数据
            import pyarrow.parquet as pq

            file_columns = set(pq.read_schema(factor_file).names)
        elif data_format == "csv":
            import pandas as pd

            # 只读取第一行来获取列名
            file_columns = set(pd.read_csv(factor_file, nrows=0).columns)
        else:
            raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")

        # 去除'timestamp'，因为它通常是索引列
        if "timestamp" in file_columns:
            file_columns.remove("timestamp")

        # 构建所需的列集合（将symbol格式转换为与文件中相同的格式）
        expected_columns = set(symbol.replace("/", "_").lower() for symbol in symbols)

        # 检查是否所有预期的列都存在
        missing_columns = expected_columns - file_columns

        if missing_columns:
            logger.warning(
                f"因子文件 {factor_file} 缺少以下交易品种的数据列: {missing_columns}"
            )
            return False

        return True

    except Exception as e:
        logger.error(f"检查因子文件列时出错: {e}")
        # 出错时返回False，触发重新计算
        return False


def process_factor_for_month(
    base_dir: str,
    month: str,
    symbols: List[str],
    frequency: str,
    factor_idx: int,
    factor_tree: ft.FactorTree,
    columns: List[str] = ["open", "high", "low", "close", "volume"],
    data_format: str = "parquet",
    force_download: bool = False,
):
    """
    计算某一个月的单个因子的值，并保存为指定格式的文件（csv 或 parquet）。
    # 支持中断，如果中断了可以从中断的月份开始加载
    # 重新计算，注意，这里是按月份计算的，所以每个月的状态文件都要保存
    # 上面那个只保留整个下载周期的状态文件,即只在完全下载完成后保存一次
    参数:
        base_dir: 下载数据的基础目录
        month: 月份（格式：YYYYMM）
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        frequency: 时间频率，例如 "5m"
        factor_idx: 因子编号
        factor_tree: 因子树对象
        columns: 因子计算所需的列名列表
        data_format: 文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）
        force_download: 是否强制重新计算
    """
    # 构造输出文件路径
    output_dir = os.path.join(base_dir, month, frequency)
    os.makedirs(output_dir, exist_ok=True)
    factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")
    factor_state_file = os.path.join(output_dir, f"factor_{factor_idx}.state")
    not_finish_flag_file = factor_state_file + ".not_finish"

    # 检查文件是否已存在
    if (
        (not force_download)
        and (not os.path.exists(not_finish_flag_file))
        and os.path.exists(factor_state_file)
        and check_factor_file_columns(
            factor_file, symbols, data_format
        )  # 检查是否包含所有symbol的列
    ):
        # # 检查一天的结果是否匹配
        # if not CheckStateForOneDay(
        #     base_dir=base_dir,
        #     month=month,
        #     symbols=symbols,
        #     frequency=frequency,
        #     factor_idx=factor_idx,
        #     factor_tree=factor_tree,
        #     data_format=data_format,
        # ):
        #     logger.warning(
        #         f"因子 {factor_idx} 的数据文件{factor_file}不匹配，重新计算..."
        #     )
        #     # 重新计算
        #     os.remove(factor_state_file)
        # else:
        logger.info(f"因子 {factor_idx} 的状态文件匹配，跳过计算")
        # 加载状态文件
        factor_tree.load_checkpoint(factor_state_file)
        return

    # 创建标记文件，表示正在计算
    with open(not_finish_flag_file, "w") as f:
        f.write("正在计算因子数据...")

    # 获取整个月的所有 symbols 的数据
    start_month = month
    end_month = month

    data_frames = []
    for symbol in symbols:
        df = get_kline_by_month(
            symbol=symbol,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            columns=columns,
        )
        if df.empty:
            logger.warning(f"No K-line data available for symbol: {symbol} in {month}")
            raise ValueError(
                f"No K-line data available for symbol: {symbol} in {month}"
            )
        df["symbol"] = symbol  # 添加品种标识
        data_frames.append(df)

    if not data_frames:
        logger.warning(f"No data available for any symbols in {month}")
        os.remove(not_finish_flag_file)
        return

    # 合并所有 symbols 的数据,并按照时间戳和品种排序
    combined_df = (
        pd.concat(data_frames).sort_values(by=["timestamp", "symbol"]).reset_index()
    )

    # 初始化因子值存储
    factor_values = []

    # 按时间戳分组计算因子值
    for timestamp, group in combined_df.groupby("timestamp"):
        # 创建批处理数据字典
        data = {
            col: group[col].values.astype(np.float64)
            for col in columns
            if col in group.columns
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

    # 保存因子值和状态到指定格式的文件
    try:
        if data_format == "parquet":
            factor_df.to_parquet(factor_file, compression="snappy", index=True)
        elif data_format == "csv":
            factor_df.to_csv(factor_file, index=True)
        else:
            raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")

        # 保存因子树状态
        factor_tree.save_checkpoint(factor_state_file)

        logger.info(f"Factor {factor_idx} saved to: {factor_file}")
    except Exception as e:
        logger.error(f"Failed to save factor {factor_idx} for month {month}: {e}")

    # 删除标记文件
    os.remove(not_finish_flag_file)


def process_factor_across_months(
    base_dir: str,
    expression: str,
    factor_idx: int,
    months: List[str],
    symbols: List[str],
    frequency: str,
    data_format: str = "parquet",
    force_download: bool = False,
):
    """
    按月份顺序处理单个因子在所有月份上的计算

    参数:
        base_dir: 基础目录
        expression: 因子表达式
        factor_idx: 因子ID
        months: 要处理的月份列表，按顺序排列
        symbols: 交易品种列表
        frequency: 数据频率，如"1m", "5m"
        data_format: 输出文件格式，支持"csv"或"parquet"
        force_download: 是否强制重新计算

    返回:
        None，计算结果直接写入文件
    """
    logger.info(f"开始处理因子 {factor_idx}: {expression}")

    # 初始化因子树
    stock_count = len(symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    columns = ft.FactorTree.get_input_names(expression)

    # 处理前一个月的状态（如果有）
    if months:
        prev_month = None
        current_month = months[0]

        # 尝试查找前一个月
        year = int(current_month[:4])
        month_num = int(current_month[4:6])
        if month_num == 1:
            prev_month = f"{year-1}12"
        else:
            prev_month = f"{year}{month_num-1:02d}"

        # 尝试加载前一个月的状态
        prev_state_file = os.path.join(
            base_dir, prev_month, frequency, f"factor_{factor_idx}.state"
        )
        if not force_download and os.path.exists(prev_state_file):
            logger.info(f"Loading state from {prev_state_file}")
            factor_tree.load_checkpoint(prev_state_file)

    # 按月份顺序处理同一个因子
    for month in months:
        try:
            # 处理单月因子
            process_factor_for_month(
                base_dir=base_dir,
                month=month,
                symbols=symbols,
                frequency=frequency,
                factor_idx=factor_idx,
                factor_tree=factor_tree,
                data_format=data_format,
                force_download=force_download,
                columns=columns,
            )
        except Exception as e:
            logger.error(f"处理因子 {factor_idx} 月份 {month} 时出错: {str(e)}")
            logger.exception("详细错误信息:")
            raise

    logger.info(f"因子 {factor_idx} 处理完成, 共处理 {len(months)} 个月份")


def dump_factors_by_month(
    symbols: List[str],
    expressions: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
    force_download: bool = False,
):
    """
    并行计算一批因子的结果，并按月保存到文件，同时更新表达式映射文件。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expressions: 因子表达式列表
        start_month: 起始月份（格式：YYYYMM）
        end_month: 截止月份（格式：YYYYMM）
        frequency: 时间频率，例如 "5m"
        data_format: 文件格式，支持 "csv" 或 "parquet"（默认 "parquet"）
        force_download: 是否强制重新计算
    """
    logger.info(f"Dumping factors: {expressions}")
    logger.info(
        f"Start month: {start_month}, end month: {end_month}, frequency: {frequency}"
    )
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    os.makedirs(base_dir, exist_ok=True)

    # 生成月份范围
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:6])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:6])

    months = []
    current_year = start_year
    current_month = start_month_num

    while current_year < end_year or (
        current_year == end_year and current_month <= end_month_num
    ):
        months.append(f"{current_year}{current_month:02d}")

        # 更新到下一个月
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    # 加载或初始化表达式映射
    mapping_file = os.path.join(base_dir, "expression_mapping.json")
    if os.path.exists(mapping_file):
        expression_mapping = load_factor_mapping()
    else:
        expression_mapping = {}

    # 从index.txt读取最大索引值
    index_file = os.path.join(base_dir, "index.txt")
    try:
        with open(index_file, "r") as f:
            max_idx = int(f.read().strip())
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

    # 保存更新后的表达式映射文件
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(expression_mapping, f, ensure_ascii=False, indent=4)
    logger.info(f"Expression mapping updated and saved to: {mapping_file}")

    # 使用线程池按因子并行处理
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []

        # 为每个因子表达式创建一个任务
        for expression in expressions:
            factor_idx = expression_mapping[expression]
            futures.append(
                executor.submit(
                    process_factor_across_months,
                    base_dir=base_dir,
                    expression=expression,
                    factor_idx=factor_idx,
                    months=months,
                    symbols=symbols,
                    frequency=frequency,
                    data_format=data_format,
                    force_download=force_download,
                )
            )

        # 等待所有任务完成
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Fatal error in factor processing: {e}")
                # 继续处理其他因子，不终止程序

    logger.info(f"All factors dumped successfully.")


def remove_factors_by_month(
    expressions: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
):
    """
    删除不在表达式列表中的因子文件（按月组织的因子数据）

    Args:
        expressions: 要保留的因子表达式列表
        start_month: 开始月份（格式：YYYYMM）
        end_month: 结束月份（格式：YYYYMM）
        frequency: 数据频率
        data_format: 数据格式，默认为parquet
    """
    logger.info(f"开始删除不在表达式列表中的因子文件...")

    # 构建映射文件路径
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    mapping_file = os.path.join(base_dir, "expression_mapping.json")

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
        logger.info("没有需要删除的因子文件")
        return

    logger.info(f"将删除 {len(factors_to_remove)} 个因子的数据")

    # 生成月份范围
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:6])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:6])

    months = []
    current_year = start_year
    current_month = start_month_num

    while current_year < end_year or (
        current_year == end_year and current_month <= end_month_num
    ):
        months.append(f"{current_year}{current_month:02d}")

        # 更新到下一个月
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    # 删除因子文件
    removed_count = 0
    for factor in factors_to_remove:
        factor_idx = expression_mapping[factor]

        # 遍历月份范围，删除每一个月的因子文件
        for month in months:
            # 构造与dump_factors相同路径的文件
            output_dir = os.path.join(base_dir, month, frequency)
            factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")
            state_file = os.path.join(output_dir, f"factor_{factor_idx}.state")
            not_finish_flag_file = state_file + ".not_finish"

            # 删除因子数据文件
            if os.path.exists(factor_file):
                os.remove(factor_file)
                removed_count += 1

            # 删除状态文件
            if os.path.exists(state_file):
                os.remove(state_file)
                removed_count += 1

            # 删除未完成标记文件
            if os.path.exists(not_finish_flag_file):
                os.remove(not_finish_flag_file)
                removed_count += 1

    logger.info(
        f"因子清理完成，共删除了 {len(factors_to_remove)} 个因子的 {removed_count} 个文件"
    )


def sync_factors_by_month(
    csv_file: str,
    symbols: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
    filter_deleted: bool = False,
    force_download: bool = False,
    remove_others: bool = False,
):
    """
    从CSV文件同步因子数据，按月生成CSV中的因子数据

    Args:
        csv_file: 因子表达式CSV文件路径
        symbols: 股票代码列表
        start_month: 开始月份（格式：YYYYMM）
        end_month: 结束月份（格式：YYYYMM）
        frequency: 数据频率
        data_format: 数据格式，默认为parquet
        filter_deleted: 是否过滤掉标记为删除的因子
        force_download: 是否强制重新计算因子数据
        remove_others: 是否删除不在CSV中的因子数据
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
        logger.info("开始按月生成因子数据...")
        dump_factors_by_month(
            symbols=symbols,
            expressions=expressions,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            data_format=data_format,
            force_download=force_download,
        )

        # 2. 删除不在CSV中的因子数据（如果需要）
        if remove_others:
            logger.info("开始清理不需要的因子数据...")
            remove_factors_by_month(
                expressions=expressions,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                data_format=data_format,
            )

        logger.info(f"因子数据同步完成，共处理{len(expressions)}个因子")

    except Exception as e:
        logger.error(f"同步因子数据时发生错误: {e}")
        raise


if __name__ == "__main__":
    # 按月份调用 sync_factors
    sync_factors_by_month(
        csv_file=config.normalized_features_file_path,
        symbols=config.symbols,  # 从配置中读取 symbols
        start_month=config.factor_start_month,
        end_month=config.factor_end_month,
        frequency=config.frequency,
        data_format=config.data_format,
        filter_deleted=config.filter_deleted,
        force_download=config.force_download,
        remove_others=False,  # 默认不删除不在CSV中的因子数据
    )
