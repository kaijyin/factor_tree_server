"""记忆管理工具：让 Agent 主动管理实验记录和研究想法。"""

from __future__ import annotations

import json
import logging
from difflib import SequenceMatcher

from quant_agent.tools import registry
from quant_agent import config as agent_config
from quant_agent.memory.experiment_store import ExperimentStore, Experiment

logger = logging.getLogger(__name__)

# 模块级实验存储实例（延迟初始化）
_store: ExperimentStore | None = None


def _get_store() -> ExperimentStore:
    global _store
    if _store is None:
        from quant_agent import config as agent_config

        _store = ExperimentStore(agent_config.EXPERIMENT_STORE_PATH)
    return _store


def set_store(store: ExperimentStore) -> None:
    """外部注入实验存储实例（供 Agent 使用统一实例）。"""
    global _store
    _store = store


def _expression_similarity(a: str, b: str) -> float:
    """计算两个表达式的文本相似度。"""
    return SequenceMatcher(None, a.strip(), b.strip()).ratio()


# ─── 注册工具 ─────────────────────────────────────────


@registry.tool(
    name="record_experiment",
    description=(
        "记录一次因子回测实验的结果和结论。\n"
        "每次 evaluate_factor 后必须调用本工具，以维护实验上下文，避免重复实验。\n"
        "结论应包含：效果如何、为什么有效/无效、后续优化方向。"
    ),
    parameters={
        "expression": {
            "type": "string",
            "description": "因子表达式",
        },
        "reason": {
            "type": "string",
            "description": "因子逻辑说明",
        },
        "ret_frequency": {
            "type": "string",
            "description": "预测周期",
        },
        "category": {
            "type": "string",
            "enum": [
                "趋势",
                "反转",
                "量价",
                "订单流",
                "波动率",
                "微观结构",
                "多因子融合",
                "突破",
                "加速度",
                "其他",
            ],
            "description": "因子类别",
        },
        "metrics": {
            "type": "object",
            "description": "回测返回的指标字典，包含 sharpe_ratio, bps_return 等",
        },
        "conclusion": {
            "type": "string",
            "description": "实验结论和后续思考方向",
        },
        "parent_expression": {
            "type": "string",
            "description": "（可选）如果本因子是从某个已有因子优化而来，填写父因子表达式",
        },
        "search_insights": {
            "type": "string",
            "description": "（强烈建议填写）本次实验前做了哪些搜索、读到了什么论文或资料、获得了什么启发，以及为什么基于这些启发设计了这个因子。例如：'搜索了 order flow imbalance 相关论文，Cont 2014 发现大单不平衡对短期价格有预测力，因此设计基于 large_amt_imb 的动量因子'",
        },
    },
    required=[
        "expression",
        "reason",
        "ret_frequency",
        "category",
        "metrics",
        "conclusion",
    ],
)
def record_experiment(
    expression: str,
    reason: str,
    ret_frequency: str,
    category: str,
    metrics: dict,
    conclusion: str,
    parent_expression: str = "",
    search_insights: str = "",
) -> dict:
    """记录实验。"""
    store = _get_store()

    from quant_agent.prompts.system import get_factor_mode
    from quant_agent import config as agent_config

    if "error" in metrics:
        status = "error"
    elif get_factor_mode() == "crosssection":
        ic = abs(metrics.get("ic_mean", 0.0))
        ls_sharpe = metrics.get("long_short_sharpe", 0.0)
        status = (
            "success"
            if (
                ic > agent_config.TARGET_CS_IC
                and ls_sharpe > agent_config.TARGET_CS_LS_SHARPE
            )
            else "failed"
        )
    else:
        sharpe = metrics.get("sharpe_ratio", 0.0)
        bps = metrics.get("bps_return", 0.0)
        status = (
            "success"
            if (
                abs(sharpe) >= agent_config.TARGET_SHARPE
                and bps >= agent_config.TARGET_BPS_RETURN
            )
            else "failed"
        )

    exp = Experiment(
        expression=expression,
        reason=reason,
        ret_frequency=ret_frequency,
        category=category,
        metrics=metrics,
        status=status,
        conclusion=conclusion,
        parent_expression=parent_expression,
        search_insights=search_insights,
    )
    store.add(exp)

    return {
        "message": f"实验已记录 (id={exp.id}, status={status})",
        "total_experiments": len(store.experiments),
        "success_count": len(store.get_successes()),
    }


@registry.tool(
    name="check_similar_experiments",
    description=(
        "检查是否有相似的已做过实验，避免重复劳动。\n"
        "在生成新因子表达式之前调用，相似度 > 0.7 的会被标记。\n"
        "返回相似实验列表。"
    ),
    parameters={
        "expression": {
            "type": "string",
            "description": "待检查的因子表达式",
        },
    },
    required=["expression"],
)
def check_similar_experiments(expression: str) -> dict:
    """检查相似实验。"""
    store = _get_store()
    similar = store.find_similar(
        expression, threshold=agent_config.EXPRESSION_SIMILARITY_THRESHOLD
    )

    if not similar:
        return {"has_similar": False, "message": "未发现相似实验，可以继续"}

    results = []
    for exp, sim in similar:
        results.append(
            {
                "similarity": round(sim, 3),
                "expression": exp.expression,
                "status": exp.status,
                "sharpe": exp.metrics.get("sharpe_ratio", 0.0),
                "conclusion": exp.conclusion if exp.conclusion else "",
            }
        )

    return {
        "has_similar": True,
        "count": len(results),
        "similar_experiments": results,
        "warning": "存在相似实验，请避免重复或换一个思路",
    }


@registry.tool(
    name="get_experiment_summary",
    description=(
        "获取实验历史的统计摘要。\n"
        "包含：总实验数、成功/失败数、各类别分布、最佳因子、最近实验等。\n"
        "用于了解当前研究进展和方向。"
    ),
    parameters={
        "category_filter": {
            "type": "string",
            "description": "（可选）按类别筛选，如'趋势'、'订单流'等。不填则返回全局摘要。",
        },
    },
    required=[],
)
def get_experiment_summary(category_filter: str = "") -> dict:
    """获取实验摘要。"""
    from quant_agent.prompts.system import get_factor_mode

    store = _get_store()
    stats = store.get_statistics()

    if category_filter:
        filtered = [e for e in store.experiments if e.category == category_filter]
        stats["filtered_category"] = category_filter
        stats["filtered_count"] = len(filtered)
        stats["filtered_successes"] = len(
            [e for e in filtered if e.status == "success"]
        )
        stats["filtered_failures"] = len([e for e in filtered if e.status == "failed"])

    # 添加最佳因子信息
    successes = store.get_successes()
    if successes:
        if get_factor_mode() == "crosssection":
            best = max(successes, key=lambda e: e.metrics.get("long_short_sharpe", 0))
            stats["best_factor"] = {
                "expression": best.expression,
                "ic_mean": best.metrics.get("ic_mean", 0),
                "long_short_sharpe": best.metrics.get("long_short_sharpe", 0),
                "category": best.category,
            }
        else:
            best = max(successes, key=lambda e: e.metrics.get("sharpe_ratio", 0))
            stats["best_factor"] = {
                "expression": best.expression,
                "sharpe": best.metrics.get("sharpe_ratio", 0),
                "bps_return": best.metrics.get("bps_return", 0),
                "category": best.category,
            }

    # 最近 5 个实验
    recent = store.experiments[-5:] if store.experiments else []
    if get_factor_mode() == "crosssection":
        stats["recent_experiments"] = [
            {
                "expression": e.expression,
                "category": e.category,
                "status": e.status,
                "ic_mean": e.metrics.get("ic_mean", 0),
                "long_short_sharpe": e.metrics.get("long_short_sharpe", 0),
                "reason": e.reason,
                "search_insights": e.search_insights,
                "conclusion": e.conclusion,
            }
            for e in reversed(recent)
        ]
    else:
        stats["recent_experiments"] = [
            {
                "expression": e.expression,
                "category": e.category,
                "status": e.status,
                "sharpe": e.metrics.get("sharpe_ratio", 0),
                "reason": e.reason,
                "search_insights": e.search_insights,
                "conclusion": e.conclusion,
            }
            for e in reversed(recent)
        ]

    return stats


@registry.tool(
    name="get_failed_experiments",
    description=(
        "获取失败实验的详细信息，帮助分析失败原因和避免重复。\n"
        "返回最近的失败实验列表。"
    ),
    parameters={
        "limit": {
            "type": "integer",
            "description": "返回的最大数量，默认 15。",
        },
    },
    required=[],
)
def get_failed_experiments(limit: int = 15) -> dict:
    """获取失败实验。"""
    store = _get_store()
    failures = store.get_failures()[-limit:]

    from quant_agent.prompts.system import get_factor_mode

    if get_factor_mode() == "crosssection":
        results = [
            {
                "expression": e.expression,
                "category": e.category,
                "ret_frequency": e.ret_frequency,
                "ic_mean": e.metrics.get("ic_mean", 0),
                "long_short_sharpe": e.metrics.get("long_short_sharpe", 0),
                "reason": e.reason,
                "search_insights": e.search_insights,
                "conclusion": e.conclusion,
            }
            for e in reversed(failures)
        ]
    else:
        results = [
            {
                "expression": e.expression,
                "category": e.category,
                "ret_frequency": e.ret_frequency,
                "sharpe": e.metrics.get("sharpe_ratio", 0),
                "bps_return": e.metrics.get("bps_return", 0),
                "reason": e.reason,
                "search_insights": e.search_insights,
                "conclusion": e.conclusion,
            }
            for e in reversed(failures)
        ]

    return {"count": len(results), "failed_experiments": results}
