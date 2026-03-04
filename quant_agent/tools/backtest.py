"""回测工具：封装因子回测引擎，供 Agent 调用。"""

from __future__ import annotations

import sys
import os
import json
import logging
from typing import Optional

# 确保项目根目录在 path 中
_repo_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

from quant_agent.tools import registry
from quant_agent import config as agent_config

logger = logging.getLogger(__name__)


def _validate_expression(expression: str) -> dict:
    """验证因子表达式的语法正确性。

    Returns:
        {"valid": True, "parsed": ..., "columns": [...]}
        or {"valid": False, "error": "..."}
    """
    try:
        from util.factor_helper import parse_expression, is_stable

        result = parse_expression(expression)
        parsed = result["parse_expression"]
        if not parsed:
            return {"valid": False, "error": result.get("error", "解析失败")}

        input_columns = result["input_columns"]
        stable = is_stable(parsed, input_columns)
        if not stable:
            return {"valid": False, "error": "表达式不平稳（non-stationary）"}

        return {"valid": True, "parsed": parsed, "columns": input_columns}
    except Exception as e:
        return {"valid": False, "error": str(e)}


def _count_brackets(expression: str) -> int:
    return expression.count("(")


# ─── 注册工具 ─────────────────────────────────────────


@registry.tool(
    name="evaluate_factor",
    description=(
        "回测单个 CTA 时序因子表达式的性能。\n"
        "因子值即仓位：>0 做多，<0 做空，=0 不操作。\n"
        "返回 sharpe_ratio, bps_return, annualized_return, max_drawdown, calmar_ratio, "
        "sortino_ratio, daily_turnover, avg_ic 等指标。\n"
        "质量目标：sharpe > 2, bps_return > 1。\n"
        "注意：\n"
        "- 字段使用 @ 前缀，如 @close, @volume, @buy_amt\n"
        "- 窗口参数只能是 [5,10,20,30,60,240,1440,10000,40000]\n"
        "- 禁止使用 cs_* 截面算子\n"
        "- 表达式应简洁，括号数 ≤ 8\n"
        "- 如果 sharpe 为负但绝对值较高，可以对表达式取负（加 minus()）重新回测"
    ),
    parameters={
        "expression": {
            "type": "string",
            "description": "因子表达式。使用 @ 前缀引用基础字段，如 ts_mean(@close,30)。必须符合算子文档语法。",
        },
        "reason": {
            "type": "string",
            "description": "因子逻辑说明，解释因子的经济直觉和预测逻辑。",
        },
        "ret_frequency": {
            "type": "string",
            "description": "预测收益率周期。可选值：5m, 10m, 20m, 30m, 60m, 240m。推荐 30m 或 60m。",
        },
    },
    required=["expression", "reason", "ret_frequency"],
)
def evaluate_factor(
    expression: str,
    reason: str,
    ret_frequency: str,
) -> dict:
    """回测单个 CTA 时序因子。"""
    import config as project_config

    # 1. 参数校验
    if not ret_frequency.endswith("m"):
        ret_frequency += "m"

    if ret_frequency not in agent_config.ALLOWED_RET_FREQUENCIES:
        return {
            "error": f"ret_frequency '{ret_frequency}' 不在允许列表中: {agent_config.ALLOWED_RET_FREQUENCIES}"
        }

    # 2. 表达式复杂度检查
    bracket_count = _count_brackets(expression)
    if bracket_count > agent_config.MAX_EXPRESSION_BRACKETS:
        return {
            "error": f"表达式过于复杂（括号数={bracket_count} > {agent_config.MAX_EXPRESSION_BRACKETS}），请简化"
        }

    # 3. 截面算子检查
    if "cs_" in expression:
        return {"error": "禁止使用 cs_* 截面算子，仅支持 CTA 时序因子"}

    # 4. 调用回测引擎
    try:
        from feature_bt_ts import evaluate_timeseries_factor

        reason_tagged = f"[quant_agent] {reason}"
        result = evaluate_timeseries_factor(
            symbols=agent_config.BACKTEST_SYMBOLS,
            expression=expression,
            reason=reason_tagged,
            leverage=agent_config.BACKTEST_LEVERAGE,
            trade_mode=agent_config.BACKTEST_TRADE_MODE,
            start_month=agent_config.BACKTEST_START_MONTH,
            end_month=agent_config.BACKTEST_END_MONTH,
            frequency=agent_config.BACKTEST_FREQUENCY,
            reb_frequency=agent_config.BACKTEST_REB_FREQUENCY,
            ret_frequency=ret_frequency,
            parallel=True,
            if_draw=False,
        )

        if "error" in result:
            return {"error": result["error"]}

        # 提取关键指标
        metrics = {
            "expression": expression,
            "ret_frequency": ret_frequency,
            "sharpe_ratio": result.get("sharpe_ratio", 0.0),
            "bps_return": result.get("bps_return", 0.0),
            "annualized_return": result.get("annualized_return", 0.0),
            "max_drawdown": result.get("max_drawdown", 0.0),
            "calmar_ratio": result.get("calmar_ratio", 0.0),
            "sortino_ratio": result.get("sortino_ratio", 0.0),
            "daily_turnover": result.get("daily_turnover", 0.0),
            "exposure": result.get("exposure", 0.0),
        }

        # 添加 IC 指标
        avg_ic = result.get("avg_ic_metrics", {})
        if avg_ic:
            metrics["ic"] = avg_ic.get("ic", 0.0)
            metrics["rankic"] = avg_ic.get("rankic", 0.0)

        # 质量判断
        sharpe = metrics["sharpe_ratio"]
        bps = metrics["bps_return"]
        metrics["is_quality"] = (
            abs(sharpe) >= agent_config.TARGET_SHARPE
            and bps >= agent_config.TARGET_BPS_RETURN
        )
        metrics["suggestion"] = ""
        if (
            sharpe < -agent_config.TARGET_SHARPE
            and bps < -agent_config.TARGET_BPS_RETURN
        ):
            metrics["suggestion"] = (
                f"sharpe 为 {sharpe:.2f}（强负值），建议对表达式取反: minus({expression})"
            )

        return metrics

    except Exception as e:
        logger.error(f"Backtest failed: {e}", exc_info=True)
        return {"error": f"回测引擎异常: {e}"}


@registry.tool(
    name="validate_expression",
    description=(
        "验证因子表达式的语法正确性，不执行回测。\n"
        "用于在回测前快速检查表达式是否合法。\n"
        "返回 {valid: true/false, error: '...', parsed: '...', columns: [...]}"
    ),
    parameters={
        "expression": {
            "type": "string",
            "description": "待验证的因子表达式",
        },
    },
    required=["expression"],
)
def validate_expression(expression: str) -> dict:
    """验证表达式语法。"""
    return _validate_expression(expression)
