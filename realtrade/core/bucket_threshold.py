"""分桶阈值加载器"""

import os
import json
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class BucketThresholdLoader:
    """
    分桶阈值加载器

    从预计算的JSON文件加载分桶阈值，用于字段聚合时的分桶操作。
    """

    def __init__(self, threshold_file: str = "config/bucket_thresholds.json"):
        """
        初始化阈值加载器

        Args:
            threshold_file: 阈值文件路径

        Raises:
            FileNotFoundError: 如果阈值文件不存在
        """
        self.threshold_file = threshold_file
        self.thresholds: Dict[str, list] = {}

        if not os.path.exists(threshold_file):
            raise FileNotFoundError(
                f"分桶阈值文件不存在: {threshold_file}\n"
                f"请先运行预计算脚本生成该文件:\n"
                f"python scripts/precompute_bucket_thresholds.py"
            )

        # 加载阈值
        with open(threshold_file, "r") as f:
            self.thresholds = json.load(f)

        logger.info(f"加载分桶阈值: {len(self.thresholds)} 个symbol")

        # 验证数据格式
        for symbol, thresholds in list(self.thresholds.items())[:3]:  # 只检查前3个
            if not isinstance(thresholds, list) or len(thresholds) != 4:
                raise ValueError(
                    f"阈值格式错误: {symbol}的阈值应该是4个浮点数的列表，"
                    f"当前值: {thresholds}"
                )

    def get_thresholds(self, symbol: str) -> Tuple[float, float, float, float]:
        """
        获取指定symbol的分桶阈值

        Args:
            symbol: 交易对

        Returns:
            (q10, q30, q80, q95): 四个分位数阈值
        """
        if symbol not in self.thresholds:
            logger.warning(
                f"{symbol} 没有预计算的阈值，使用默认值 " f"(100, 500, 5000, 50000)"
            )
            return (100.0, 500.0, 5000.0, 50000.0)

        thresholds = self.thresholds[symbol]
        return tuple(thresholds)

    def has_symbol(self, symbol: str) -> bool:
        """检查是否有指定symbol的阈值"""
        return symbol in self.thresholds

    def get_all_symbols(self) -> list:
        """获取所有有阈值的symbol列表"""
        return list(self.thresholds.keys())

    def get_summary(self) -> Dict[str, any]:
        """获取阈值统计摘要"""
        if not self.thresholds:
            return {"count": 0}

        # 统计阈值分布
        all_thresholds = [
            t for thresholds in self.thresholds.values() for t in thresholds
        ]

        return {
            "count": len(self.thresholds),
            "min_threshold": min(all_thresholds),
            "max_threshold": max(all_thresholds),
            "avg_q10": sum(t[0] for t in self.thresholds.values())
            / len(self.thresholds),
            "avg_q95": sum(t[3] for t in self.thresholds.values())
            / len(self.thresholds),
        }
