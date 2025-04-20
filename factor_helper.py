import json
import os
import pandas as pd
import numpy as np
from typing import List, Dict
import logging
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/feature_bt.log"),  # 输出到日志文件
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def calculate_factors_corr(
    symbols: List[str],
    expressions: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    base_path: str,
    min_valid_ratio: float = 0.3,  # 最小有效数据比例
    min_valid_pairs: int = 10,  # 计算相关系数的最小有效数据对
) -> Dict[str, pd.DataFrame]:
    """
    读取因子文件并计算每个 symbol 的因子之间的相关性。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expressions: 因子表达式列表
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"
        base_path: 因子文件的基础路径

    返回:
        每个 symbol 的因子相关性矩阵的字典，键为 symbol，值为 Pandas DataFrame。
    """
    # logger.info(f"Calculating factor correlations for symbols: {symbols}")
    # logger.info(f"Expressions: {expressions}")
    # logger.info(
    #     f"Start date: {start_date}, end date: {end_date}, frequency: {frequency}"
    # )

    # 加载映射文件
    mapping_file = os.path.join(base_path, "expression_mapping.json")
    if not os.path.exists(mapping_file):
        logger.error(f"Mapping file not found: {mapping_file}")
        return {}

    with open(mapping_file, "r", encoding="utf-8") as f:
        expression_mapping = json.load(f)

    # 检查表达式是否在映射文件中
    missing_expressions = [
        expr for expr in expressions if expr not in expression_mapping
    ]
    if missing_expressions:
        logger.error(f"Expressions not found in mapping file: {missing_expressions}")
        return {}

    # 生成日期范围
    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    # 初始化存储因子值的字典
    symbol_factor_values = {
        symbol: {expression: [] for expression in expressions} for symbol in symbols
    }

    # 遍历日期范围和因子编号，读取因子文件
    for day in date_range:
        for expression in expressions:
            idx = expression_mapping[expression]
            factor_file = os.path.join(
                base_path, day, frequency, f"factor_{idx}.parquet"
            )
            if not os.path.exists(factor_file):
                logger.warning(f"Factor file not found: {factor_file}")
                continue

            # 读取因子文件
            try:
                factor_df = pd.read_parquet(factor_file)
                for symbol in symbols:
                    column_name = symbol.replace("/", "_").lower()
                    if column_name in factor_df.columns:
                        symbol_factor_values[symbol][expression].append(
                            factor_df[column_name].values
                        )
                    else:
                        logger.warning(
                            f"Column {column_name} not found in {factor_file}"
                        )
            except Exception as e:
                logger.error(f"Failed to read factor file {factor_file}: {e}")
                continue

    # 合并所有日期的因子值
    symbol_combined_factors = {}
    for symbol, factors in symbol_factor_values.items():
        combined_factors = {}
        for expression, values in factors.items():
            if values:
                combined_factors[expression] = np.concatenate(values)
            else:
                logger.warning(
                    f"No data available for expression: {expression} and symbol: {symbol}"
                )
        symbol_combined_factors[symbol] = pd.DataFrame(combined_factors)

    # 检查是否有足够的数据
    for symbol, factor_df in symbol_combined_factors.items():
        if factor_df.empty:
            logger.warning(f"No factor data available for symbol: {symbol}")

    # 计算每个 symbol 的相关性矩阵
    symbol_corr_matrices = {}
    for symbol, factor_df in symbol_combined_factors.items():
        if factor_df.empty:
            logger.warning(f"No factor data available for symbol: {symbol}")
            continue

        # 计算每个因子的有效数据点比例
        valid_ratio = factor_df.count() / len(factor_df)
        logger.info(f"Valid data ratio for {symbol}:\n{valid_ratio}")

        # 过滤掉有效数据点比例过低的因子
        valid_factors = factor_df.loc[:, valid_ratio >= min_valid_ratio]
        if valid_factors.shape[1] < factor_df.shape[1]:
            logger.warning(
                f"Removed {factor_df.shape[1] - valid_factors.shape[1]} factors with insufficient data for {symbol}"
            )

        if valid_factors.empty:
            logger.warning(f"No valid factors left after filtering for {symbol}")
            continue

        # 使用带有最小配对数据点要求的相关系数计算
        corr_matrix = valid_factors.corr(min_periods=min_valid_pairs)

        # 保存相关矩阵
        symbol_corr_matrices[symbol] = corr_matrix
        logger.info(f"Correlation matrix for {symbol}:\n{corr_matrix}")

        # 检查计算后的相关矩阵中是否存在NaN值
        nan_count = corr_matrix.isna().sum().sum()
        if nan_count > 0:
            logger.warning(
                f"Correlation matrix for {symbol} contains {nan_count} NaN values"
            )

    return symbol_corr_matrices


def calculate_new_factor_corr(
    new_expression: str,
    symbols: List[str],
    expressions: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    base_path: str,
) -> Dict[str, float]:
    """
    计算新表达式与其他表达式的相关性。

    参数:
        new_expression: 新表达式的名称。
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]。
        expressions: 其他表达式的名称列表。
        start_date: 起始日期（格式：YYYYMMDD）。
        end_date: 截止日期（格式：YYYYMMDD）。
        frequency: 时间频率，例如 "5m"。
        base_path: 因子文件的基础路径。

    返回:
        新表达式与其他表达式的相关性字典，键为表达式名称，值为相关性系数。
    """
    logger.info(f"Calculating correlation for new expression: {new_expression}")
    logger.info(
        f"Start date: {start_date}, End date: {end_date}, Frequency: {frequency}"
    )

    # 加载表达式映射文件
    mapping_file = os.path.join(base_path, "expression_mapping.json")
    if not os.path.exists(mapping_file):
        logger.error(f"Mapping file not found: {mapping_file}")
        return {}

    with open(mapping_file, "r", encoding="utf-8") as f:
        expression_mapping = json.load(f)

    # 检查新表达式和其他表达式是否在映射文件中
    if new_expression not in expression_mapping:
        logger.error(f"New expression not found in mapping file: {new_expression}")
        return {}

    missing_expressions = [
        expr for expr in expressions if expr not in expression_mapping
    ]
    if missing_expressions:
        logger.error(f"Expressions not found in mapping file: {missing_expressions}")
        return {}

    # 获取新表达式的编号
    new_expression_idx = expression_mapping[new_expression]

    # 生成日期范围
    date_range = (
        pd.date_range(start=start_date, end=end_date, freq="D")
        .strftime("%Y%m%d")
        .tolist()
    )

    # 初始化存储因子值的字典
    new_expression_values = {symbol: [] for symbol in symbols}
    other_expression_values = {
        symbol: {expr: [] for expr in expressions} for symbol in symbols
    }

    # 遍历日期范围，读取因子文件
    for day in date_range:
        # 读取新表达式的因子文件
        new_factor_file = os.path.join(
            base_path, day, frequency, f"factor_{new_expression_idx}.parquet"
        )
        if not os.path.exists(new_factor_file):
            logger.warning(f"New factor file not found: {new_factor_file}")
        else:
            try:
                new_factor_df = pd.read_parquet(new_factor_file)
                for symbol in symbols:
                    column_name = symbol.replace("/", "_").lower()
                    if column_name in new_factor_df.columns:
                        new_expression_values[symbol].append(
                            new_factor_df[column_name].values
                        )
                    else:
                        logger.warning(
                            f"Column {column_name} not found in {new_factor_file}"
                        )
            except Exception as e:
                logger.error(f"Failed to read new factor file {new_factor_file}: {e}")

        # 读取其他表达式的因子文件
        for expression in expressions:
            expression_idx = expression_mapping[expression]
            factor_file = os.path.join(
                base_path, day, frequency, f"factor_{expression_idx}.parquet"
            )
            if not os.path.exists(factor_file):
                logger.warning(f"Factor file not found: {factor_file}")
                continue

            try:
                factor_df = pd.read_parquet(factor_file)
                for symbol in symbols:
                    column_name = symbol.replace("/", "_").lower()
                    if column_name in factor_df.columns:
                        other_expression_values[symbol][expression].append(
                            factor_df[column_name].values
                        )
                    else:
                        logger.warning(
                            f"Column {column_name} not found in {factor_file}"
                        )
            except Exception as e:
                logger.error(f"Failed to read factor file {factor_file}: {e}")

    # 合并所有日期的因子值
    new_combined_values = {}
    other_combined_values = {}
    for symbol in symbols:
        if new_expression_values[symbol]:
            new_combined_values[symbol] = np.concatenate(new_expression_values[symbol])
        else:
            logger.warning(f"No data available for new expression and symbol: {symbol}")

        other_combined_values[symbol] = {}
        for expression in expressions:
            if other_expression_values[symbol][expression]:
                other_combined_values[symbol][expression] = np.concatenate(
                    other_expression_values[symbol][expression]
                )
            else:
                logger.warning(
                    f"No data available for expression: {expression} and symbol: {symbol}"
                )

    # 计算相关性
    correlation_results = {}
    for expression in expressions:
        correlations = []
        for symbol in symbols:
            if (
                symbol in new_combined_values
                and symbol in other_combined_values
                and expression in other_combined_values[symbol]
            ):
                new_values = new_combined_values[symbol]
                other_values = other_combined_values[symbol][expression]

                if len(new_values) > 0 and len(other_values) > 0:
                    # 过滤掉两个数组中对应位置都有NaN的情况
                    mask = ~(np.isnan(new_values) | np.isnan(other_values))
                    # TODO： 如果是relu转positive，二者相关性仍然为1
                    # 不过后面也可以通过ic等信息来比较，筛选更垃圾的
                    if np.sum(mask) > 1:  # 至少需要两个有效点才能计算相关系数
                        correlation = np.corrcoef(
                            np.array(new_values)[mask], np.array(other_values)[mask]
                        )[0, 1]
                        correlations.append(correlation)
                    else:
                        logger.warning(
                            f"有效数据点不足，无法计算相关系数 ({np.sum(mask)} 个有效点)"
                        )
        if len(correlations) > 0 and np.sum(np.isnan(correlations)) < len(correlations):
            correlation_results[expression] = np.nanmean(correlations)

    return correlation_results
