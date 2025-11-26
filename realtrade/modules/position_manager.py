"""仓位管理器"""

import logging
from typing import List, Dict
import numpy as np

logger = logging.getLogger(__name__)


class PositionManager:
    """
    仓位管理器

    根据预测排名计算目标仓位，支持多空策略。
    """

    def __init__(
        self,
        seg_num: int = 20,
        long_segments: List[int] = None,
        short_segments: List[int] = None,
    ):
        """
        初始化

        Args:
            seg_num: 分组数量
            long_segments: 做多的分组ID列表（默认最后一组）
            short_segments: 做空的分组ID列表（默认第一组）
        """
        self.seg_num = seg_num
        self.long_segments = long_segments or [seg_num - 1]
        self.short_segments = short_segments or [0]

        logger.info(
            f"仓位管理器初始化: {seg_num}个分组, "
            f"做多分组={self.long_segments}, 做空分组={self.short_segments}"
        )

    def calculate_target_positions(
        self,
        predictions: np.ndarray,
        symbols: List[str],
        current_positions: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """
        计算目标仓位

        Args:
            predictions: 预测收益率，shape (n_symbols,)
            symbols: symbol列表
            current_positions: 当前持仓 {symbol: quantity}，用于确保历史持仓会被平仓

        Returns:
            target_positions: {symbol: position}，正数表示做多，负数表示做空，0表示平仓
        """
        n_symbols = len(predictions)
        valid_mask = ~np.isnan(predictions)

        if valid_mask.sum() < self.seg_num:
            logger.warning(
                f"有效预测值太少: {valid_mask.sum()}, 需要至少 {self.seg_num} 个"
            )
            return {}

        # 排序分组
        sorted_indices = np.argsort(predictions)
        seg_size = max(1, n_symbols // self.seg_num)

        symbol_to_segment = {}
        for seg_id in range(self.seg_num):
            start_idx = seg_id * seg_size
            end_idx = start_idx + seg_size if seg_id < self.seg_num - 1 else n_symbols

            for idx in sorted_indices[start_idx:end_idx]:
                if valid_mask[idx]:
                    symbol_to_segment[symbols[idx]] = seg_id

        # 计算仓位
        target_positions = {}

        long_symbols = [
            symbols[idx]
            for idx in sorted_indices
            if symbol_to_segment.get(symbols[idx]) in self.long_segments
        ]

        short_symbols = [
            symbols[idx]
            for idx in sorted_indices
            if symbol_to_segment.get(symbols[idx]) in self.short_segments
        ]

        if long_symbols:
            pos_per_long = 0.1
            for symbol in long_symbols:
                target_positions[symbol] = pos_per_long

        if short_symbols:
            pos_per_short = 0.1
            for symbol in short_symbols:
                target_positions[symbol] = -pos_per_short

        # 显式地为所有历史持仓的symbol设置目标仓位（如果不在新的持仓中，设为0表示平仓）
        close_symbols = []
        if current_positions:
            for symbol in current_positions.keys():
                if symbol not in target_positions:
                    target_positions[symbol] = 0.0
                    close_symbols.append(symbol)

        if close_symbols:
            logger.info(
                f"需要平仓的symbol ({len(close_symbols)}个): {', '.join(close_symbols)}"
            )

        logger.info(
            f"仓位计算完成: 做多{len(long_symbols)}个, 做空{len(short_symbols)}个, "
            f"平仓{len(close_symbols)}个, "
            f"总仓位={sum(abs(p) for p in target_positions.values()):.2%}"
        )

        return target_positions

    def get_position_summary(self, positions: Dict[str, float]) -> dict:
        """获取仓位摘要"""
        if not positions:
            return {"count": 0, "long_count": 0, "short_count": 0, "total_exposure": 0}

        long_count = sum(1 for p in positions.values() if p > 0)
        short_count = sum(1 for p in positions.values() if p < 0)
        total_exposure = sum(abs(p) for p in positions.values())

        return {
            "count": len(positions),
            "long_count": long_count,
            "short_count": short_count,
            "total_exposure": total_exposure,
        }
