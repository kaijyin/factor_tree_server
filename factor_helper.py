from concurrent.futures import ThreadPoolExecutor, as_completed
from feature_bt import ft
import json
import os
import pandas as pd
import numpy as np
from typing import List, Dict
import logging
import config
from data_loader import get_kline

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
) -> pd.DataFrame:
    """
    读取因子文件并计算因子之间的相关性。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expressions: 因子表达式列表
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"
        base_path: 因子文件的基础路径

    返回:
        因子相关性矩阵的 Pandas DataFrame
    """
    logger.info(f"Calculating factor correlations for symbols: {symbols}")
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

    # 初始化存储因子值的字典
    factor_values = {expression: [] for expression in expressions}

    # 遍历日期范围和因子编号，读取因子文件
    for day in date_range:
        for idx, expression in enumerate(expressions, start=1):
            factor_file = os.path.join(
                base_path, day, frequency, f"factor_{idx}.parquet"
            )
            if not os.path.exists(factor_file):
                logger.warning(f"Factor file not found: {factor_file}")
                continue

            # 读取因子文件
            try:
                factor_df = pd.read_parquet(factor_file)
                # 将因子值按列展开并存储
                factor_values[expression].append(factor_df.values.flatten())
            except Exception as e:
                logger.error(f"Failed to read factor file {factor_file}: {e}")
                continue

    # 合并所有日期的因子值
    combined_factors = {}
    for expression, values in factor_values.items():
        if values:
            combined_factors[expression] = np.concatenate(values)
        else:
            logger.warning(f"No data available for expression: {expression}")

    # 转换为 DataFrame
    factor_df = pd.DataFrame(combined_factors)

    # 检查是否有足够的数据
    if factor_df.empty:
        logger.error("No factor data available for correlation calculation.")
        return pd.DataFrame()

    # 计算相关性矩阵
    corr_matrix = factor_df.corr()
    logger.info(f"Correlation matrix:\n{corr_matrix}")

    return corr_matrix


if __name__ == "__main__":

    # 读取 filtered_features.csv 文件
    filtered_features_path = "logs/filtered_features.csv"
