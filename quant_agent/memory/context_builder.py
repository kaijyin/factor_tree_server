"""上下文构建器：智能构建 LLM 上下文，控制 token 预算。"""

from __future__ import annotations

import logging
from typing import Optional

from quant_agent import config as agent_config
from quant_agent.memory.experiment_store import ExperimentStore

logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    智能上下文构建器。

    职责：
    - 整合实验历史、研究目标、当前状态为结构化上下文
    - 控制 token 预算，避免 context 膨胀
    - 优先展示高价值信息（成功因子、最近失败、当前方向）
    """

    def __init__(self, max_chars: int = 12000) -> None:
        self.max_chars = max_chars

    def build(
        self,
        experiment_store: ExperimentStore,
        research_goal: str = "",
        iteration: int = 0,
        max_iterations: int = 0,
        consecutive_failures: int = 0,
    ) -> str:
        """构建上下文字符串。"""
        from quant_agent.prompts.system import get_factor_mode

        factor_mode = get_factor_mode()
        mode_label = "截面因子" if factor_mode == "crosssection" else "CTA 时序因子"
        sections = []

        # 1. 研究模式 + 目标
        sections.append(f"## 当前模式\n{mode_label}")
        if research_goal:
            sections.append(f"## 当前研究目标\n{research_goal}")

        # 2. 进度信息
        if max_iterations > 0:
            sections.append(
                f"## 进度\n"
                f"当前迭代: {iteration}/{max_iterations}, "
                f"连续失败: {consecutive_failures}"
            )

        # 3. 实验历史上下文
        experiment_context = experiment_store.build_context()
        if experiment_context:
            sections.append(experiment_context)

        # 4. 自适应提示
        adaptive_hints = self._generate_adaptive_hints(
            experiment_store, consecutive_failures, iteration
        )
        if adaptive_hints:
            sections.append(f"## 自适应建议\n{adaptive_hints}")

        full_context = "\n\n".join(sections)

        # 截断控制
        if len(full_context) > self.max_chars:
            full_context = full_context[: self.max_chars] + "\n\n... (上下文已截断)"

        return full_context

    def _generate_adaptive_hints(
        self,
        store: ExperimentStore,
        consecutive_failures: int,
        iteration: int = 0,
    ) -> str:
        """根据实验历史生成自适应提示。"""
        hints = []

        # 首次迭代或无实验历史时，强制建议先搜索
        stats_pre = store.get_statistics()
        if iteration <= 2 and stats_pre.get("total_experiments", 0) == 0:
            hints.append(
                "🔎 【首次启动】当前无任何实验记录。\n"
                "强烈建议第一步先调用 web_search 或 search_arxiv 搜索最新研究灵感，\n"
                "再根据搜索结果设计因子表达式，避免闭门造车。"
            )

        if consecutive_failures >= agent_config.FAILURE_WARN_THRESHOLD:
            hints.append(
                "⚠️ 连续失败多次，强烈建议：\n"
                "1. 搜索新的学术资料或策略思路\n"
                "2. 尝试完全不同的因子类别\n"
                "3. 回顾成功因子，从其变体出发"
            )
        elif consecutive_failures >= agent_config.FAILURE_HINT_THRESHOLD:
            hints.append(
                "💡 连续失败，建议：\n"
                "1. 切换到不同的因子类别或预测周期\n"
                "2. 简化表达式，回到基础字段组合\n"
                "3. 使用 check_similar_experiments 确认没有重复"
            )

        # 类别探索建议
        stats = store.get_statistics()
        cat_dist = stats.get("category_distribution", {})
        if cat_dist:
            from quant_agent.prompts.system import get_factor_mode

            if get_factor_mode() == "crosssection":
                all_categories = [
                    "趋势",
                    "反转",
                    "量价",
                    "订单流",
                    "波动率",
                    "截面动量",
                    "截面反转",
                    "多因子融合",
                    "基本面",
                    "其他",
                ]
            else:
                all_categories = [
                    "趋势",
                    "反转",
                    "量价",
                    "订单流",
                    "波动率",
                    "微观结构",
                    "突破",
                    "加速度",
                    "多因子融合",
                ]
            explored = set(cat_dist.keys())
            unexplored = [c for c in all_categories if c not in explored]
            if unexplored:
                hints.append(f"🔍 尚未探索的因子类别: {', '.join(unexplored)}")

            # 找出成功率高的类别
            cat_success = stats.get("category_success_rate", {})
            for cat, rate_str in cat_success.items():
                parts = rate_str.split("/")
                if len(parts) == 2:
                    succ, total = int(parts[0]), int(parts[1])
                    if succ > 0 and total >= 2:
                        hints.append(
                            f"✅ 类别 '{cat}' 成功率较高 ({rate_str})，可以深入探索变体"
                        )

        return "\n".join(hints) if hints else ""
