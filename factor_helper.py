from data_loader import get_kline
from typing import Tuple, List
import factor_tree_py as ft
import numpy as np
import pandas as pd
import config
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/feature_corr.log"),  # 输出到日志文件
    ],
)
logger = logging.getLogger(__name__)


def calculate_factors_corr(
    symbols: List[str],
    expressions: List[str],
    start_date: str,
    end_date: str,
    frequency: str,
) -> List[dict]:
    """
    计算多个因子在指定时间段内的相关性。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expressions: 因子表达式列表，例如 ["ts_mean(@close, 5)", "ts_std(@close, 10)"]
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"

    返回:
        因子相关性结果的列表，每个元素是一个字典，包含因子表达式和相关性矩阵。
    """
    logger.info(f"Calculating factor correlations for symbols: {symbols}")
    logger.info(f"Expressions: {expressions}")
    logger.info(
        f"Start date: {start_date}, End date: {end_date}, frequency: {frequency}"
    )

    # 初始化因子树
    stock_count = len(symbols)
    init_args = ft.InitArgs(stock_count)
    factor_trees = [ft.FactorTree(init_args) for _ in expressions]

    # 创建因子树
    for tree, expression in zip(factor_trees, expressions):
        tree.create_tree(expression)
        logger.info(f"Factor tree created for expression: {expression}")

    # 按时间段获取数据
    start_date = pd.to_datetime(start_date, format="%Y%m%d")
    end_date = pd.to_datetime(end_date, format="%Y%m%d")
    data_frames = []

    for symbol in symbols:
        df = get_kline(
            symbol,
            start_date.strftime("%Y%m%d"),
            end_date.strftime("%Y%m%d"),
            frequency,
        )
        if df.empty:
            logger.warning(f"No data available for symbol: {symbol}")
            continue
        df["symbol"] = symbol  # 添加品种标识
        data_frames.append(df)

    if not data_frames:
        logger.error("No data available for any symbols.")
        return []

    # 合并所有 symbols 的数据
    combined_df = (
        pd.concat(data_frames)
        .sort_values(by=["timestamp", "symbol"])
        .reset_index(drop=True)
    )

    # 计算因子值
    factor_values = {expression: [] for expression in expressions}
    for timestamp, group in combined_df.groupby("timestamp"):
        data = {
            "open": group["open"].values.astype(np.float64),
            "high": group["high"].values.astype(np.float64),
            "low": group["low"].values.astype(np.float64),
            "close": group["close"].values.astype(np.float64),
            "volume": group["volume"].values.astype(np.float64),
        }
        for tree, expression in zip(factor_trees, expressions):
            factor_values[expression].append(tree.update(data))

    # 转换为 DataFrame
    factor_df = pd.DataFrame(
        {expr: np.concatenate(values) for expr, values in factor_values.items()}
    )

    # 计算相关性矩阵
    corr_matrix = factor_df.corr()
    logger.info(f"Correlation matrix:\n{corr_matrix}")

    # 构造结果
    results = []
    for i, expression in enumerate(expressions):
        results.append(
            {
                "expression": expression,
                "correlation": corr_matrix.iloc[i].to_dict(),
            }
        )

    return results
