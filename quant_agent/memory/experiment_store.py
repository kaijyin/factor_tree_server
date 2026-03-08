"""实验记录存储：持久化管理所有因子实验。"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class Experiment:
    """一次因子实验的完整记录。"""

    expression: str
    reason: str
    ret_frequency: str
    category: str
    metrics: dict
    status: str  # "success" | "failed" | "error"
    conclusion: str = ""
    parent_expression: str = ""
    idea_source: str = ""  # "search" | "自主生成" | "优化"

    # 自动生成
    # 研究链路：搜索过的内容 + 关键启发，记录「为什么做这个实验」的完整上下文
    search_insights: str = (
        ""  # 例如 "搜索了 momentum factor 论文，发现 Jegadeesh 1993 短期反转..."
    )

    # 自动生成
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    timestamp: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )


class ExperimentStore:
    """
    实验存储，支持持久化到 JSON 和检索。

    功能：
    - 添加、查询实验
    - 按状态/类别筛选
    - 相似表达式检测（防重复）
    - 统计摘要
    - 持久化 load/save
    """

    def __init__(self, store_path: str) -> None:
        self.store_path = store_path
        self.experiments: List[Experiment] = []
        self._load()

    # ── 增 ──────────────────────────────────────────
    def add(self, experiment: Experiment) -> None:
        """添加一条实验记录。"""
        self.experiments.append(experiment)
        self._save()
        logger.info(
            f"Experiment recorded: id={experiment.id}, "
            f"status={experiment.status}, "
            f"sharpe={experiment.metrics.get('sharpe_ratio', 'N/A')}"
        )

    # ── 查 ──────────────────────────────────────────
    def get_successes(self, min_sharpe: float = 2.0) -> List[Experiment]:
        return [
            e
            for e in self.experiments
            if e.status == "success"
            and abs(e.metrics.get("sharpe_ratio", 0)) >= min_sharpe
        ]

    def get_failures(self) -> List[Experiment]:
        return [e for e in self.experiments if e.status == "failed"]

    def get_errors(self) -> List[Experiment]:
        return [e for e in self.experiments if e.status == "error"]

    def get_by_category(self, category: str) -> List[Experiment]:
        return [e for e in self.experiments if e.category == category]

    def find_similar(
        self, expression: str, threshold: float = 0.65
    ) -> List[Tuple[Experiment, float]]:
        """查找与给定表达式相似的已有实验。

        Returns:
            [(experiment, similarity_score), ...] 按相似度降序
        """
        results = []
        expr_clean = expression.strip()
        for exp in self.experiments:
            sim = SequenceMatcher(None, expr_clean, exp.expression.strip()).ratio()
            if sim >= threshold:
                results.append((exp, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # ── 统计 ──────────────────────────────────────────
    def get_statistics(self) -> dict:
        """返回实验统计摘要。"""
        total = len(self.experiments)
        successes = len(self.get_successes())
        failures = len(self.get_failures())
        errors = len(self.get_errors())

        # 类别分布
        category_dist = {}
        for e in self.experiments:
            cat = e.category or "未分类"
            category_dist[cat] = category_dist.get(cat, 0) + 1

        # 各类别成功率
        category_success = {}
        for cat in category_dist:
            cat_exps = [e for e in self.experiments if e.category == cat]
            cat_succ = [e for e in cat_exps if e.status == "success"]
            category_success[cat] = f"{len(cat_succ)}/{len(cat_exps)}"

        return {
            "total_experiments": total,
            "successes": successes,
            "failures": failures,
            "errors": errors,
            "success_rate": f"{successes / total:.1%}" if total > 0 else "N/A",
            "category_distribution": category_dist,
            "category_success_rate": category_success,
        }

    # ── 上下文构建 ──────────────────────────────────────
    def build_context(self, max_items: int = 30) -> str:
        """构建实验上下文字符串（供 LLM 使用）。

        策略：
        1. 所有成功因子（完整信息）
        2. 最近的失败因子（表达式 + sharpe）
        3. 统计摘要
        """
        lines = []

        # 1. 统计摘要
        stats = self.get_statistics()
        lines.append(f"## 实验进展")
        lines.append(
            f"总实验: {stats['total_experiments']}, "
            f"成功: {stats['successes']}, "
            f"失败: {stats['failures']}, "
            f"错误: {stats['errors']}"
        )
        if stats["category_distribution"]:
            lines.append(
                f"类别分布: {json.dumps(stats['category_distribution'], ensure_ascii=False)}"
            )

        # 2. 成功因子
        successes = self.get_successes()
        if successes:
            lines.append(f"\n## 已发现的优质因子（{len(successes)} 个）")
            for e in successes:
                sharpe = e.metrics.get("sharpe_ratio", 0)
                bps = e.metrics.get("bps_return", 0)
                lines.append(
                    f"- [{e.category}] {e.expression} "
                    f"| sharpe={sharpe:.2f}, bps={bps:.2f}, ret={e.ret_frequency}"
                )
                if e.reason:
                    lines.append(f"  设计思路: {e.reason}")
                if e.search_insights:
                    lines.append(f"  研究来源: {e.search_insights}")
                if e.conclusion:
                    lines.append(f"  结论: {e.conclusion}")

        # 3. 最近失败因子（避免重复）
        failures = self.get_failures()
        if failures:
            recent_failures = failures[-min(max_items, len(failures)) :]
            lines.append(
                f"\n## 已失败的因子（最近 {len(recent_failures)} 个，请避免类似思路）"
            )
            for e in recent_failures:
                sharpe = e.metrics.get("sharpe_ratio", 0)
                lines.append(
                    f"- [{e.category}] {e.expression} | sharpe={sharpe:.2f}, ret={e.ret_frequency}"
                )
                if e.search_insights:
                    lines.append(f"  研究来源: {e.search_insights}")
                if e.conclusion:
                    lines.append(f"  结论: {e.conclusion}")

        return "\n".join(lines)

    # ── 持久化 ──────────────────────────────────────────
    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
            data = [asdict(e) for e in self.experiments]
            with open(self.store_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save experiment store: {e}")

    def _load(self) -> None:
        if not os.path.exists(self.store_path):
            return
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                # 兼容旧版本没有 search_insights 字段的记录
                item.setdefault("search_insights", "")
                self.experiments.append(Experiment(**item))
            logger.info(
                f"Loaded {len(self.experiments)} experiments from {self.store_path}"
            )
        except Exception as e:
            logger.error(f"Failed to load experiment store: {e}")
