"""分析工具：对回测结果进行深度分析（支持时序和截面两种模式）。"""

from __future__ import annotations

import logging

from quant_agent.tools import registry
from quant_agent import config as agent_config

logger = logging.getLogger(__name__)


def _analyze_ts_result(expression: str, metrics: dict) -> dict:
    """分析时序因子回测结果。"""
    sharpe = metrics.get("sharpe_ratio", 0.0)
    bps = metrics.get("bps_return", 0.0)
    mdd = metrics.get("max_drawdown", 0.0)
    turnover = metrics.get("daily_turnover", 0.0)
    ic = metrics.get("ic", 0.0)

    analysis = {
        "expression": expression,
        "factor_mode": "timeseries",
        "overall_quality": (
            "优秀"
            if abs(sharpe) >= agent_config.TARGET_SHARPE
            and bps >= agent_config.TARGET_BPS_RETURN
            else "一般" if abs(sharpe) >= agent_config.MIN_ACCEPTABLE_SHARPE else "较差"
        ),
    }

    issues = []
    suggestions = []

    if sharpe < -agent_config.TARGET_SHARPE:
        issues.append(f"sharpe 强负值 ({sharpe:.2f})，信号方向可能反了")
        suggestions.append("尝试对表达式取反: minus(expression)")
    elif abs(sharpe) < agent_config.MIN_ACCEPTABLE_SHARPE:
        issues.append(f"sharpe 偏低 ({sharpe:.2f})，信号不够稳定")
        suggestions.append(
            "考虑增加平滑（ts_mean/ts_ema 更长窗口）或标准化（ts_zscore）"
        )
    elif abs(sharpe) >= agent_config.TARGET_SHARPE:
        analysis["sharpe_comment"] = f"sharpe {sharpe:.2f}，信号稳定性良好"

    if (
        bps < agent_config.TARGET_BPS_RETURN
        and abs(sharpe) >= agent_config.INTERMEDIATE_SHARPE
    ):
        issues.append(f"bps_return 偏低 ({bps:.2f})，可能被交易成本侵蚀")
        suggestions.append("考虑使用更长预测周期或降低换手率")

    if abs(mdd) > agent_config.MAX_DRAWDOWN_THRESHOLD:
        issues.append(f"最大回撤较大 ({mdd:.2%})，尾部风险需关注")
        suggestions.append("考虑加入波动率过滤或限制极端仓位")

    if turnover > agent_config.TS_MAX_TURNOVER:
        issues.append(f"日换手率较高 ({turnover:.2f})，交易成本大")
        suggestions.append("使用更长窗口的平滑算子，或用 ts_ema 代替 ts_mean")

    if abs(ic) > agent_config.TARGET_CS_IC:
        analysis["ic_comment"] = f"IC = {ic:.4f}，预测能力较强"
    elif abs(ic) < agent_config.TS_MIN_IC:
        issues.append(f"IC 偏低 ({ic:.4f})，预测信号可能噪音较大")
        suggestions.append("考虑融合更多信息维度（如订单流、大单数据）")

    analysis["issues"] = issues
    analysis["suggestions"] = suggestions
    analysis["next_steps"] = []

    if (
        abs(sharpe) >= agent_config.TARGET_SHARPE
        and bps >= agent_config.TARGET_BPS_RETURN
    ):
        analysis["next_steps"].append("已达质量目标！可以尝试：")
        analysis["next_steps"].append("1. 改变预测周期测试鲁棒性")
        analysis["next_steps"].append("2. 在此基础上探索变体")
        analysis["next_steps"].append("3. 转向新的研究方向")
    elif sharpe < -agent_config.TARGET_SHARPE:
        analysis["next_steps"].append("取反后重新回测")
    else:
        analysis["next_steps"].append("根据上述建议调整因子结构")

    return analysis


def _analyze_cs_result(expression: str, metrics: dict) -> dict:
    """分析截面因子回测结果。"""
    ic_mean = metrics.get("ic_mean", 0.0)
    ic_ir = metrics.get("ic_ir", 0.0)
    rankic_mean = metrics.get("rankic_mean", 0.0)
    ls_sharpe = metrics.get("long_short_sharpe", 0.0)
    ls_return = metrics.get("long_short_return", 0.0)
    top_ret = metrics.get("top_return", 0.0)
    bot_ret = metrics.get("bottom_return", 0.0)
    monotonicity = metrics.get("monotonicity", 0.0)
    turnover = metrics.get("daily_turnover", 0.0)

    ic_abs = abs(ic_mean)
    analysis = {
        "expression": expression,
        "factor_mode": "crosssection",
        "overall_quality": (
            "优秀"
            if ic_abs > agent_config.TARGET_CS_IC
            and ls_sharpe > agent_config.TARGET_CS_LS_SHARPE
            else "一般" if ic_abs > agent_config.TARGET_CS_IC * 0.7 else "较差"
        ),
    }

    issues = []
    suggestions = []

    # IC 分析
    if ic_abs > agent_config.CS_STRONG_IC:
        analysis["ic_comment"] = f"IC = {ic_mean:.4f}，预测能力很强"
    elif ic_abs > agent_config.TARGET_CS_IC:
        analysis["ic_comment"] = f"IC = {ic_mean:.4f}，预测能力较好"
    elif ic_abs < agent_config.CS_WEAK_IC:
        issues.append(f"IC 偏低 ({ic_mean:.4f})，截面区分度不足")
        suggestions.append(
            "换用更具截面差异的字段，或用 ts_zscore/ts_rank 标准化增强区分度"
        )

    # RankIC 分析
    if abs(rankic_mean) > agent_config.CS_STRONG_RANKIC:
        analysis["rankic_comment"] = f"RankIC = {rankic_mean:.4f}，排名预测稳定"

    # IR 分析
    if ic_ir > agent_config.CS_GOOD_IC_IR:
        analysis["ir_comment"] = f"IC IR = {ic_ir:.2f}，因子稳定性好"
    elif ic_ir < agent_config.CS_WEAK_IC_IR and ic_abs > agent_config.CS_WEAK_IC:
        issues.append(f"IC IR 偏低 ({ic_ir:.2f})，因子不够稳定")
        suggestions.append("增加时序平滑窗口或使用 ts_ema 提升稳定性")

    # 多空收益分析
    if (
        ls_sharpe < -agent_config.TARGET_CS_LS_SHARPE
        and ic_abs > agent_config.CS_WEAK_IC
    ):
        issues.append(f"IC 正但多空 sharpe 为负 ({ls_sharpe:.2f})，方向可能反了")
        suggestions.append(f"尝试对表达式取反: minus({expression})")

    # 单调性分析
    if abs(monotonicity) > agent_config.CS_GOOD_MONOTONICITY:
        analysis["monotonicity_comment"] = (
            f"分组单调性 {monotonicity:.2f}，因子区分效果好"
        )
    elif abs(monotonicity) < agent_config.CS_WEAK_MONOTONICITY:
        issues.append(f"分组单调性差 ({monotonicity:.2f})，头尾组区分不够")
        suggestions.append("尝试非线性变换如 symlog1p 去极值，或用 ts_minmax 标准化")

    # 换手率
    if turnover > agent_config.CS_MAX_TURNOVER:
        issues.append(f"换手率较高 ({turnover:.2f})，交易成本需关注")
        suggestions.append("使用更长窗口平滑或增大 ret_frequency")

    analysis["issues"] = issues
    analysis["suggestions"] = suggestions
    analysis["next_steps"] = []

    if (
        ic_abs > agent_config.TARGET_CS_IC
        and ls_sharpe > agent_config.TARGET_CS_LS_SHARPE
    ):
        analysis["next_steps"].append("已达质量目标！可以尝试：")
        analysis["next_steps"].append("1. 改变预测周期 / 分组数测试鲁棒性")
        analysis["next_steps"].append("2. 在此基础上探索变体")
        analysis["next_steps"].append(
            "3. 尝试 ts_zscore/ts_rank 等标准化增强截面区分度"
        )
    elif (
        ls_sharpe < -agent_config.TARGET_CS_LS_SHARPE
        and ic_abs > agent_config.CS_WEAK_IC
    ):
        analysis["next_steps"].append("取反后重新回测")
    else:
        analysis["next_steps"].append("根据上述建议调整因子结构")

    return analysis


@registry.tool(
    name="analyze_result",
    description=(
        "深度分析因子回测结果，给出结构化的分析和优化建议。\n"
        "自动根据当前因子模式（时序/截面）选择对应分析逻辑。\n"
        "输入回测返回的指标字典，输出分析报告。"
    ),
    parameters={
        "expression": {
            "type": "string",
            "description": "因子表达式",
        },
        "metrics": {
            "type": "object",
            "description": "回测指标字典",
        },
    },
    required=["expression", "metrics"],
)
def analyze_result(expression: str, metrics: dict) -> dict:
    """根据当前模式分派分析。"""
    from quant_agent.prompts.system import get_factor_mode

    mode = get_factor_mode()
    if mode == "crosssection":
        return _analyze_cs_result(expression, metrics)
    return _analyze_ts_result(expression, metrics)
