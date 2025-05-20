import json
import os
import pandas as pd
import numpy as np
from typing import List, Dict
import logging
from tqdm import tqdm
from load_data.factor_loader import (
    load_factor_mapping,
    get_factor_data_by_month,
    get_factor_data_by_day,
)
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


def calculate_factors_corr_by_month(
    symbols: List[str],
    expressions: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
    min_valid_ratio: float = 0.3,  # 最小有效数据比例
    min_valid_pairs: int = 10,  # 计算相关系数的最小有效数据对
) -> Dict[str, pd.DataFrame]:
    """
    按月获取因子数据并计算各因子之间的相关性矩阵

    Args:
        symbols: 交易标的列表
        expressions: 因子表达式列表
        start_month: 开始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        frequency: 数据频率 (如 "1m")
        base_path: 文件保存基础路径
        data_format: 数据格式 ("parquet" 或 "csv")
        min_valid_ratio: 最小有效数据比例，低于此比例的因子会被过滤
        min_valid_pairs: 计算相关系数的最小有效数据对数量

    Returns:
        按月份组织的因子相关性矩阵字典
    """
    logger.info(f"开始加载因子数据，因子表达式数量: {len(expressions)}")

    # 直接调用加载函数获取数据
    df = get_factor_data_by_month(
        expressions, symbols, start_month, end_month, frequency, data_format
    )

    if df.empty:
        raise ValueError("没有加载到任何因子数据")

    # 添加月份列以便分组
    df["month"] = df["timestamp"].dt.strftime("%Y%m")

    # 按月份分组
    monthly_corr = {}
    months = sorted(df["month"].unique())

    # 获取所有因子ID
    factor_ids = set()
    for col in df.columns:
        if col != "timestamp" and col != "month":
            factor_id = col.split("_")[0]
            factor_ids.add(factor_id)

    logger.info(f"成功加载 {len(factor_ids)} 个因子数据，开始计算相关性")

    for month in tqdm(months, desc="计算月度因子相关性"):
        month_df = df[df["month"] == month].copy()

        if month_df.empty:
            logger.warning(f"月份 {month} 没有数据，跳过")
            continue

        # 为每个交易对提取因子数据
        factor_data = []
        for symbol in symbols:
            symbol_col = symbol.lower().replace("/", "_")

            # 查找此交易对的所有因子列
            symbol_cols = [
                col
                for col in month_df.columns
                if col != "timestamp" and col != "month" and col.endswith(symbol_col)
            ]

            if not symbol_cols:
                continue

            # 提取数据并重命名列（只保留因子ID）
            symbol_data = month_df[["timestamp"] + symbol_cols].copy()
            rename_dict = {col: col.split("_")[0] for col in symbol_cols}
            symbol_data = symbol_data.rename(columns=rename_dict)
            symbol_data["symbol"] = symbol

            factor_data.append(symbol_data)

        if not factor_data:
            continue

        month_factor_df = pd.concat(factor_data, ignore_index=True)

        # 获取可用因子列表
        factors_available = [
            col
            for col in month_factor_df.columns
            if col != "timestamp" and col != "symbol"
        ]

        if len(factors_available) < 2:
            logger.warning(f"月份 {month} 可用因子少于2个，无法计算相关性")
            continue

        # 筛选有效因子
        total_rows = len(month_factor_df)
        valid_factors = []
        for factor in factors_available:
            valid_count = month_factor_df[factor].notna().sum()
            valid_ratio = valid_count / total_rows

            if valid_ratio >= min_valid_ratio:
                valid_factors.append(factor)

        if len(valid_factors) < 2:
            continue

        # 计算相关性矩阵
        corr_matrix = pd.DataFrame(index=valid_factors, columns=valid_factors)

        for i, factor1 in enumerate(valid_factors):
            for j, factor2 in enumerate(valid_factors):
                if i <= j:  # 只计算上三角矩阵
                    valid_pairs = month_factor_df[[factor1, factor2]].dropna()

                    if len(valid_pairs) >= min_valid_pairs:
                        corr = valid_pairs[factor1].corr(valid_pairs[factor2])
                        corr_matrix.loc[factor1, factor2] = corr
                        if i != j:
                            corr_matrix.loc[factor2, factor1] = corr
                    else:
                        corr_matrix.loc[factor1, factor2] = np.nan
                        if i != j:
                            corr_matrix.loc[factor2, factor1] = np.nan

        monthly_corr[month] = corr_matrix

    return monthly_corr


def calculate_factors_corr_by_day(
    symbols: List[str],
    expressions: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
    data_format: str = "parquet",
    min_valid_ratio: float = 0.3,
    min_valid_pairs: int = 10,
) -> Dict[str, pd.DataFrame]:
    """
    按日获取因子数据并计算各因子之间的相关性矩阵

    Args:
        symbols: 交易标的列表
        expressions: 因子表达式列表
        start_date: 开始日期 (格式: YYYYMMDD)
        end_date: 结束日期 (格式: YYYYMMDD)
        frequency: 数据频率 (如 "1m")
        data_format: 数据格式 ("parquet" 或 "csv")
        min_valid_ratio: 最小有效数据比例，低于此比例的因子会被过滤
        min_valid_pairs: 计算相关系数的最小有效数据对数量

    Returns:
        按日期组织的因子相关性矩阵字典
    """
    logger.info(f"开始加载因子数据，因子表达式数量: {len(expressions)}")

    # 直接调用加载函数获取数据
    df = get_factor_data_by_day(
        expressions, symbols, start_date, end_date, frequency, data_format
    )

    if df.empty:
        raise ValueError("没有加载到任何因子数据")

    # 添加日期列以便分组
    df["date"] = df["timestamp"].dt.strftime("%Y%m%d")

    # 按日期分组
    daily_corr = {}
    dates = sorted(df["date"].unique())

    # 获取所有因子ID
    factor_ids = set()
    for col in df.columns:
        if col != "timestamp" and col != "date":
            factor_id = col.split("_")[0]
            factor_ids.add(factor_id)

    logger.info(f"成功加载 {len(factor_ids)} 个因子数据，开始计算相关性")

    for date in tqdm(dates, desc="计算每日因子相关性"):
        date_df = df[df["date"] == date].copy()

        if date_df.empty:
            logger.warning(f"日期 {date} 没有数据，跳过")
            continue

        # 为每个交易对提取因子数据
        factor_data = []
        for symbol in symbols:
            symbol_col = symbol.lower().replace("/", "_")

            # 查找此交易对的所有因子列
            symbol_cols = [
                col
                for col in date_df.columns
                if col != "timestamp" and col != "date" and col.endswith(symbol_col)
            ]

            if not symbol_cols:
                continue

            # 提取数据并重命名列（只保留因子ID）
            symbol_data = date_df[["timestamp"] + symbol_cols].copy()
            rename_dict = {col: col.split("_")[0] for col in symbol_cols}
            symbol_data = symbol_data.rename(columns=rename_dict)
            symbol_data["symbol"] = symbol

            factor_data.append(symbol_data)

        if not factor_data:
            continue

        date_factor_df = pd.concat(factor_data, ignore_index=True)

        # 获取可用因子列表
        factors_available = [
            col
            for col in date_factor_df.columns
            if col != "timestamp" and col != "symbol"
        ]

        if len(factors_available) < 2:
            logger.warning(f"日期 {date} 可用因子少于2个，无法计算相关性")
            continue

        # 筛选有效因子
        total_rows = len(date_factor_df)
        valid_factors = []
        for factor in factors_available:
            valid_count = date_factor_df[factor].notna().sum()
            valid_ratio = valid_count / total_rows

            if valid_ratio >= min_valid_ratio:
                valid_factors.append(factor)

        if len(valid_factors) < 2:
            continue

        # 计算相关性矩阵
        corr_matrix = pd.DataFrame(index=valid_factors, columns=valid_factors)

        for i, factor1 in enumerate(valid_factors):
            for j, factor2 in enumerate(valid_factors):
                if i <= j:  # 只计算上三角矩阵
                    valid_pairs = date_factor_df[[factor1, factor2]].dropna()

                    if len(valid_pairs) >= min_valid_pairs:
                        corr = valid_pairs[factor1].corr(valid_pairs[factor2])
                        corr_matrix.loc[factor1, factor2] = corr
                        if i != j:
                            corr_matrix.loc[factor2, factor1] = corr
                    else:
                        corr_matrix.loc[factor1, factor2] = np.nan
                        if i != j:
                            corr_matrix.loc[factor2, factor1] = np.nan

        daily_corr[date] = corr_matrix

    return daily_corr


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

    expression_mapping = load_factor_mapping()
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
