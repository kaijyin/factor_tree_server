"""分析工具：对回测结果进行深度分析。"""

from __future__ import annotations

import logging

from quant_agent.tools import registry

logger = logging.getLogger(__name__)


@registry.tool(
    name="analyze_result",
    description=(
        "深度分析因子回测结果，给出结构化的分析和优化建议。\n"
        "输入回测返回的指标字典，输出分析报告。"
    ),
    parameters={
        "expression": {
            "type": "string",
            "description": "因子表达式",
        },
        "metrics": {
            "type": "object",
            "description": "回测指标字典，包含 sharpe_ratio, bps_return, max_drawdown 等",
        },
    },
    required=["expression", "metrics"],
)
def analyze_result(expression: str, metrics: dict) -> dict:
    """分析回测结果。"""
    sharpe = metrics.get("sharpe_ratio", 0.0)
    bps = metrics.get("bps_return", 0.0)
    mdd = metrics.get("max_drawdown", 0.0)
    turnover = metrics.get("daily_turnover", 0.0)
    calmar = metrics.get("calmar_ratio", 0.0)
    sortino = metrics.get("sortino_ratio", 0.0)
    ic = metrics.get("ic", 0.0)

    analysis = {
        "expression": expression,
        "overall_quality": (
            "优秀"
            if abs(sharpe) >= 2.0 and bps >= 1.0
            else "一般" if abs(sharpe) >= 1.0 else "较差"
        ),
    }

    issues = []
    suggestions = []

    # Sharpe 分析
    if sharpe < -2.0:
        issues.append(f"sharpe 强负值 ({sharpe:.2f})，信号方向可能反了")
        suggestions.append("尝试对表达式取反: minus(expression)")
    elif abs(sharpe) < 1.0:
        issues.append(f"sharpe 偏低 ({sharpe:.2f})，信号不够稳定")
        suggestions.append(
            "考虑增加平滑（ts_mean/ts_ema 更长窗口）或标准化（ts_zscore）"
        )
    elif abs(sharpe) >= 2.0:
        analysis["sharpe_comment"] = f"sharpe {sharpe:.2f}，信号稳定性良好"

    # BPS 分析
    if bps < 1.0 and abs(sharpe) >= 1.5:
        issues.append(f"bps_return 偏低 ({bps:.2f})，可能被交易成本侵蚀")
        suggestions.append("考虑使用更长预测周期或降低换手率")

    # 回撤分析
    if abs(mdd) > 0.1:
        issues.append(f"最大回撤较大 ({mdd:.2%})，尾部风险需关注")
        suggestions.append("考虑加入波动率过滤或限制极端仓位")

    # 换手率分析
    if turnover > 2.0:
        issues.append(f"日换手率较高 ({turnover:.2f})，交易成本大")
        suggestions.append("使用更长窗口的平滑算子，或用 ts_ema 代替 ts_mean")

    # IC 分析
    if abs(ic) > 0.03:
        analysis["ic_comment"] = f"IC = {ic:.4f}，预测能力较强"
    elif abs(ic) < 0.01:
        issues.append(f"IC 偏低 ({ic:.4f})，预测信号可能噪音较大")
        suggestions.append("考虑融合更多信息维度（如订单流、大单数据）")

    analysis["issues"] = issues
    analysis["suggestions"] = suggestions
    analysis["next_steps"] = []

    if abs(sharpe) >= 2.0 and bps >= 1.0:
        analysis["next_steps"].append("已达质量目标！可以尝试：")
        analysis["next_steps"].append("1. 改变预测周期测试鲁棒性")
        analysis["next_steps"].append("2. 在此基础上探索变体")
        analysis["next_steps"].append("3. 转向新的研究方向")
    elif sharpe < -2.0:
        analysis["next_steps"].append("取反后重新回测")
    else:
        analysis["next_steps"].append("根据上述建议调整因子结构")

    return analysis
