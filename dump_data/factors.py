from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import pandas as pd
import numpy as np
import logging
import sys


import factor_tree_py as ft

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from load_data.kline_loader import get_kline_by_month
from load_data.trades_field_loader import get_trade_field_by_month
from load_data.factor_loader import load_factor_mapping
from util.helper import get_previous_month, get_month_range
from util.helper import (
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
    get_symbols_listed_before_month_from_file,
)

logger = logging.getLogger(__name__)


def check_factor_file_schema(factor_file, symbol, data_format="parquet"):
    """
    检查因子文件是否包含所有交易品种的列

    参数:
        factor_file: 因子文件路径
        symbol: 交易品种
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
        expected_columns = set([symbol])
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


def process_factor_for_symbol(
    symbol: str,
    base_dir: str,
    expression: str,
    factor_idx: int,
    months: list[str],
    frequency: str,
    data_format: str = "parquet",
    force_download: bool = False,
):
    """
    按月份顺序处理单个因子在所有月份上的计算

    参数:
            symbol: 交易品种
        base_dir: 基础目录
        expression: 因子表达式
        factor_idx: 因子ID
        months: 要处理的月份列表，按顺序排列
        frequency: 数据频率，如"1m", "5m"
        data_format: 输出文件格式，支持"csv"或"parquet"
        force_download: 是否强制重新计算

    返回:
        None，计算结果直接写入文件
    """
    logger.info(f"开始处理因子 {factor_idx}: {expression}")

    factor_tree = ft.FactorTree(1)
    factor_tree.create_tree(expression)
    columns = ft.FactorTree.get_input_names(expression)
    prev_month = get_previous_month(months[0])
    prev_state_file = os.path.join(
        base_dir, frequency, prev_month, symbol, f"factor_{factor_idx}.state"
    )
    if os.path.exists(prev_state_file):
        logger.info(f"Loading state from {prev_state_file}")
        factor_tree.load_checkpoint(prev_state_file)
    # 构造输出文件路径
    for month in months:
        output_dir = os.path.join(base_dir, frequency, month, symbol)
        os.makedirs(output_dir, exist_ok=True)
        factor_file = os.path.join(output_dir, f"factor_{factor_idx}.{data_format}")
        factor_state_file = os.path.join(output_dir, f"factor_{factor_idx}.state")
        not_finish_flag_file = factor_state_file + ".not_finish"

        # 检查文件是否已存在
        if (
            (not force_download)
            and (not os.path.exists(not_finish_flag_file))
            and os.path.exists(factor_state_file)
            and check_factor_file_schema(
                factor_file, symbol, data_format
            )  # 检查是否包含所有symbol的列
        ):
            # # 检查一天的结果是否匹配
            logger.info(f"因子 {factor_idx} 的状态文件匹配，跳过计算")
            # 加载状态文件
            factor_tree.load_checkpoint(factor_state_file)
            continue

        # 创建标记文件，表示正在计算
        with open(not_finish_flag_file, "w") as f:
            f.write("正在计算因子数据...")

        # 获取整个月的所有 symbols 的数据
        start_month = month
        end_month = month

        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            columns=columns,
        )
        if df.empty:
            raise ValueError(
                f"No K-line data available for symbol: {symbol} in {month}"
            )

        factors = []
        # 计算因子值
        for timestamp, row in df.iterrows():
            data = {col: np.array([row[col]], dtype=np.float64) for col in columns}
            factor_value = factor_tree.update(data)
            factors.append(factor_value[0])

        # 创建 DataFrame
        factor_df = pd.DataFrame(
            {symbol: factors},
            index=df.index,
        )

        # 将timestamp从索引转换为普通列，保持与系统一致
        factor_df.index.name = "timestamp"
        factor_df = factor_df.reset_index()

        # 保存因子值和状态到指定格式的文件
        try:
            if data_format == "parquet":
                # timestamp作为普通列保存，不作为索引
                factor_df.to_parquet(factor_file, compression="zstd", index=False)
            else:
                raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")

            # 保存因子树状态
            factor_tree.save_checkpoint(factor_state_file)

            logger.info(f"Factor {factor_idx} saved to: {factor_file}")
        except Exception as e:
            logger.error(f"Failed to save factor {factor_idx} for month {month}: {e}")
            raise RuntimeError(
                f"Failed to save factor {factor_idx} for month {month}: {e}"
            )

        # 删除标记文件
        os.remove(not_finish_flag_file)

    logger.info(
        f"标的 {symbol} 的因子 {factor_idx} 处理完成, 共处理 {len(months)} 个月份"
    )


def dump_factors_by_month(
    symbols: list[str],
    expressions: list[str],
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
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
    os.makedirs(base_dir, exist_ok=True)

    months = get_month_range(start_month, end_month)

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

    # 使用进程池按因子并行处理
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        # 为每个因子表达式创建一个任务
        for symbol in symbols:
            for expression in expressions:
                factor_idx = expression_mapping[expression]
                # 提交任务到线程池
                futures.append(
                    executor.submit(
                        process_factor_for_symbol,
                        symbol=symbol,
                        base_dir=base_dir,
                        expression=expression,
                        factor_idx=factor_idx,
                        months=months,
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
                logger.error(f"Factor processing failed: {e}")
                # raise RuntimeError(
                #     f"Failed to process factor {expression} for symbol {symbol}: {e}"
                # )

    logger.info(f"All factors dumped successfully.")


def remove_factors_by_month(
    expressions: list[str],
    symbols: list[str],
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
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )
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

    # 找出要删除的因子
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
        for symbol in symbols:
            # 遍历月份范围，删除每一个月的因子文件
            for month in months:
                # 构造与dump_factors相同路径的文件
                output_dir = os.path.join(base_dir, frequency, month, symbol)
                factor_file = os.path.join(
                    output_dir, f"factor_{factor_idx}.{data_format}"
                )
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
    symbols: list[str],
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
                symbols=symbols,
            )

        logger.info(f"因子数据同步完成，共处理{len(expressions)}个因子")

    except Exception as e:
        logger.error(f"同步因子数据时发生错误: {e}")
        raise


def sync_factors_by_month_with_listing_filter(
    csv_file: str,
    symbols_file_path: str,
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
    filter_deleted: bool = False,
    force_download: bool = False,
    remove_others: bool = False,
    delay_month: int = 0,
):
    """
    从CSV文件同步因子数据，按月生成CSV中的因子数据，每个月只处理在该月1号之前上市的币的数据

    Args:
        csv_file: 因子表达式CSV文件路径
        symbols_file_path: symbols.csv文件路径（包含上市日期信息）
        start_month: 开始月份（格式：YYYYMM）
        end_month: 结束月份（格式：YYYYMM）
        frequency: 数据频率
        data_format: 数据格式，默认为parquet
        filter_deleted: 是否过滤掉标记为删除的因子
        force_download: 是否强制重新计算因子数据
        remove_others: 是否删除不在CSV中的因子数据
        delay_month: 上市延迟月数，只计算上市超过delay_month之后的数据（默认：0）
    """

    logger.info(f"开始从CSV文件同步因子数据（带上市日期过滤）: {csv_file}")

    # 读取CSV文件获取因子表达式
    try:
        df = pd.read_csv(csv_file)
        # 检查所需列是否存在
        if "expression" not in df.columns:
            logger.error(f"CSV文件中缺少必要的'expression'列: {csv_file}")
            return

        # 根据filter_deleted参数决定是否过滤掉标记为删除的因子
        if filter_deleted and "delete" in df.columns:
            # 处理delete列可能是字符串的情况
            df["delete"] = (
                df["delete"].astype(str).str.lower().isin(["true", "1", "yes"])
            )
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

    except Exception as e:
        logger.error(f"读取CSV文件失败: {e}")
        raise

    # 加载symbols及其上市日期
    logger.info(f"正在从 {symbols_file_path} 加载symbols及上市日期信息...")
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

    # 生成所有需要处理的月份
    months = get_month_range(start_month, end_month)
    logger.info(f"准备处理 {len(months)} 个月的数据")
    logger.info(f"月份范围: {months}")
    if delay_month > 0:
        logger.info(
            f"上市延迟: {delay_month} 个月 (跳过新上市币种的前 {delay_month} 个月数据)"
        )

    # 对每个月份，获取符合条件的symbols并处理
    for month in months:
        # 获取在该月1号之前上市的symbols (考虑delay_month)
        month_symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

        logger.info(f"\n{'='*80}")
        logger.info(f"处理月份 {month}:")
        logger.info(f"  符合条件的交易对数量: {len(month_symbols)}")
        logger.info(f"  交易对列表: {month_symbols}")
        logger.info(f"{'='*80}")

        if not month_symbols:
            logger.warning(f"月份 {month} 没有符合条件的交易对，跳过")
            continue

        # 处理该月的所有符合条件的symbols
        try:
            dump_factors_by_month(
                symbols=month_symbols,
                expressions=expressions,
                start_month=month,
                end_month=month,  # 每次只处理单个月
                frequency=frequency,
                data_format=data_format,
                force_download=force_download,
            )
            logger.info(f"月份 {month} 的因子计算完成")
        except Exception as e:
            logger.error(f"月份 {month} 的因子计算失败: {e}")
            # 继续处理下一个月
            continue

    # 删除不在CSV中的因子数据（如果需要）
    if remove_others:
        logger.info("\n开始清理不需要的因子数据...")
        # 获取所有可能的symbols（整个时间范围内）
        all_symbols = get_symbols_listed_before_month(
            symbols_df, end_month, delay_month
        )
        remove_factors_by_month(
            expressions=expressions,
            symbols=all_symbols,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            data_format=data_format,
        )

    logger.info(f"\n所有月份的因子数据同步完成！共处理 {len(expressions)} 个因子")


if __name__ == "__main__":
    # ===== 配置参数 =====
    symbols_file_path = config.binance_symbols_file_path
    csv_file = config.repositorydir + "/features/llm_10m_step_small.csv"
    start_month = "202501"
    end_month = "202512"
    frequency = "1m"
    data_format = "parquet"
    filter_deleted = False
    force_download = False
    remove_others = False

    # delay_month = 0  # 上市延迟月数，0表示不延迟
    # sync_factors_by_month_with_listing_filter(
    #     csv_file=csv_file,
    #     symbols_file_path=symbols_file_path,
    #     start_month=start_month,
    #     end_month=end_month,
    #     frequency=frequency,
    #     data_format=data_format,
    #     filter_deleted=filter_deleted,
    #     force_download=force_download,
    #     remove_others=remove_others,
    #     delay_month=delay_month,
    # )

    symbols = get_symbols_listed_before_month_from_file(symbols_file_path, "202405", 0)
    symbols = symbols[:150]  # 只处理前10个币种作为示例
    sync_factors_by_month(
        csv_file=csv_file,
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        data_format=data_format,
        filter_deleted=filter_deleted,
        force_download=force_download,
        remove_others=remove_others,
    )
