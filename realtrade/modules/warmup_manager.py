"""Warmup管理器"""

import re
import logging
from typing import List

logger = logging.getLogger(__name__)


def analyze_warmup_requirements(factor_expressions: List[str]) -> int:
    """
    分析warmup所需的周期数

    通过解析因子表达式，找出最大的时间窗口，作为warmup周期数。

    Args:
        factor_expressions: 因子表达式列表

    Returns:
        warmup_periods: 所需的warmup周期数
    """
    max_window = 0

    for expr in factor_expressions:
        # 匹配 ts_xxx(..., N) 形式的时间序列算子
        pattern = r"ts_\w+\([^,]+,\s*(\d+)\)"
        matches = re.findall(pattern, expr)

        for window_str in matches:
            window = int(window_str)
            max_window = max(max_window, window)

    logger.info(f"因子所需的最大窗口: {max_window} 个周期")

    # TODO:Update here
    return min(30, max_window)


class WarmupManager:
    """
    Warmup管理器

    管理系统启动后的预热期，确保因子计算稳定后才开始交易。
    """

    def __init__(self, warmup_periods: int):
        """
        初始化

        Args:
            warmup_periods: warmup周期数
        """
        self.warmup_periods = warmup_periods
        self.periods_completed = 0
        self.is_warmed_up = False

        logger.info(f"Warmup管理器初始化: 需要 {warmup_periods} 个周期")

    def on_period_completed(self):
        """每完成一个周期调用"""
        if not self.is_warmed_up:
            self.periods_completed += 1

            if self.periods_completed >= self.warmup_periods:
                self.is_warmed_up = True
                logger.info(
                    f"✅ Warmup完成! 已完成 {self.periods_completed} 个周期，开始正式交易"
                )
            else:
                remaining = self.warmup_periods - self.periods_completed
                progress = self.periods_completed / self.warmup_periods * 100
                logger.info(
                    f"⏳ Warmup中... 进度: {self.periods_completed}/{self.warmup_periods} ({progress:.1f}%), "
                    f"剩余 {remaining} 个周期"
                )

    def can_trade(self) -> bool:
        """
        是否可以开始交易

        Returns:
            True if warmup完成
        """
        return self.is_warmed_up

    def get_progress(self) -> dict:
        """获取warmup进度"""
        return {
            "total_periods": self.warmup_periods,
            "completed_periods": self.periods_completed,
            "is_warmed_up": self.is_warmed_up,
            "progress_pct": (
                self.periods_completed / self.warmup_periods
                if self.warmup_periods > 0
                else 0
            ),
        }

    def reset(self):
        """重置warmup状态（用于重启系统）"""
        self.periods_completed = 0
        self.is_warmed_up = False
        logger.info("Warmup状态已重置")
