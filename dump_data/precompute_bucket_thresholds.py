"""预计算分桶阈值脚本"""

import os
import sys
import json
import logging
import argparse
from typing import List, Dict

import pandas as pd
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


def load_trades_for_symbol(
    symbol: str, month: str, data_dir: str = "data/trades"
) -> pd.DataFrame:
    """
    加载某个symbol某个月的trades数据

    Args:
        symbol: 交易对
        month: 月份（格式：YYYYMM）
        data_dir: 数据目录

    Returns:
        DataFrame with columns: [timestamp, price, qty, amount, is_buyer_maker]
    """
    # 这里需要根据实际的数据存储格式来实现
    # 示例：假设数据存储为 data/trades/{symbol}/{month}.parquet
    file_path = os.path.join(data_dir, symbol, f"{month}.parquet")

    if not os.path.exists(file_path):
        logger.warning(f"数据文件不存在: {file_path}")
        return pd.DataFrame()

    try:
        df = pd.read_parquet(file_path)
        return df
    except Exception as e:
        logger.error(f"加载数据失败 {symbol} {month}: {e}")
        return pd.DataFrame()


def calculate_thresholds(
    symbols: List[str], month: str, data_dir: str = "data/trades"
) -> Dict[str, list]:
    """
    计算分桶阈值

    Args:
        symbols: 交易对列表
        month: 月份
        data_dir: 数据目录

    Returns:
        {symbol: [q10, q30, q80, q95]} 字典
    """
    thresholds = {}

    for symbol in symbols:
        logger.info(f"处理 {symbol}...")

        # 加载数据
        df = load_trades_for_symbol(symbol, month, data_dir)

        if df.empty:
            logger.warning(f"{symbol} 没有数据，使用默认阈值")
            thresholds[symbol] = [100.0, 500.0, 5000.0, 50000.0]
            continue

        # 计算amount的分位数
        try:
            amounts = df["amount"].values
            q10 = float(np.quantile(amounts, 0.10))
            q30 = float(np.quantile(amounts, 0.30))
            q80 = float(np.quantile(amounts, 0.80))
            q95 = float(np.quantile(amounts, 0.95))

            thresholds[symbol] = [q10, q30, q80, q95]

            logger.info(
                f"{symbol} 阈值: "
                f"q10={q10:.2f}, q30={q30:.2f}, q80={q80:.2f}, q95={q95:.2f}"
            )

        except Exception as e:
            logger.error(f"计算阈值失败 {symbol}: {e}")
            thresholds[symbol] = [100.0, 500.0, 5000.0, 50000.0]

    return thresholds


def main():
    """主函数"""
    # 配置日志
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    symbols = ["DOGEUSDT"]
    output = "config/bucket_thresholds.json"
    month = "202401"
    data_dir = "data/trades"

    logger.info(f"开始计算分桶阈值: {len(symbols)} 个symbol, 月份={month}")

    # 计算阈值
    thresholds = calculate_thresholds(symbols, month, data_dir)

    # 保存结果
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        json.dump(thresholds, f, indent=2)

    logger.info(f"阈值已保存到: {output}")
    logger.info(f"共计算 {len(thresholds)} 个symbol的阈值")


if __name__ == "__main__":
    main()
