"""回测工具：封装因子回测引擎，供 Agent 调用。

根据 FACTOR_MODE 自动分发到时序(CTA)回测或截面回测。
"""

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
from quant_agent.prompts.system import get_factor_mode

logger = logging.getLogger(__name__)

_MODE = get_factor_mode()  # "timeseries" or "crosssection"


def _validate_expression(expression: str) -> dict:
    """验证因子表达式的语法正确性。"""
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


# ─── 时序回测 ─────────────────────────────────────────


def _evaluate_ts_factor(expression: str, reason: str, ret_frequency: str) -> dict:
    """回测 CTA 时序因子。"""
    try:
        from feature_bt_ts import evaluate_timeseries_factor

        reason_tagged = f"[quant_agent] {reason}"
        result = evaluate_timeseries_factor(
            symbols=agent_config.TS_BACKTEST_SYMBOLS,
            expression=expression,
            reason=reason_tagged,
            leverage=agent_config.TS_BACKTEST_LEVERAGE,
            trade_mode=agent_config.TS_BACKTEST_TRADE_MODE,
            start_month=agent_config.BACKTEST_START_MONTH,
            end_month=agent_config.BACKTEST_END_MONTH,
            frequency=agent_config.BACKTEST_FREQUENCY,
            reb_frequency=agent_config.TS_BACKTEST_REB_FREQUENCY,
            ret_frequency=ret_frequency,
            parallel=True,
            if_draw=False,
        )

        if "error" in result:
            return {"error": result["error"]}

        metrics = {
            "factor_mode": "timeseries",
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

        avg_ic = result.get("avg_ic_metrics", {})
        if avg_ic:
            metrics["ic"] = avg_ic.get("ic", 0.0)
            metrics["rankic"] = avg_ic.get("rankic", 0.0)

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
        logger.error(f"TS backtest failed: {e}", exc_info=True)
        return {"error": f"时序回测引擎异常: {e}"}


# ─── 截面回测 ─────────────────────────────────────────


def _evaluate_cs_factor(expression: str, reason: str, ret_frequency: str) -> dict:
    """回测截面因子。"""
    try:
        from feature_bt_cs import evaluate_cs_factor
        import config as project_config

        reason_tagged = f"[quant_agent] {reason}"
        symbols_file = (
            agent_config.CS_SYMBOLS_FILE or project_config.binance_symbols_file_path
        )

        result = evaluate_cs_factor(
            symbols_file_path=symbols_file,
            expression=expression,
            reason=reason_tagged,
            start_month=agent_config.BACKTEST_START_MONTH,
            end_month=agent_config.BACKTEST_END_MONTH,
            frequency=agent_config.BACKTEST_FREQUENCY,
            ret_frequency=ret_frequency,
            seg_num=agent_config.CS_SEG_NUM,
            fee_rate=agent_config.CS_FEE_RATE,
            delay_month=agent_config.CS_DELAY_MONTH,
            delay_step=agent_config.CS_DELAY_STEP,
            append_symbols=agent_config.CS_APPEND_SYMBOLS,
            top_symbols_by_amount=agent_config.CS_TOP_SYMBOLS_BY_AMOUNT,
            parallel=True,
            if_draw=False,
            force_bt=True,
        )

        if "error" in result:
            return {"error": result["error"]}

        # 提取截面因子关键指标
        metrics = {
            "factor_mode": "crosssection",
            "expression": expression,
            "ret_frequency": ret_frequency,
        }

        # IC 指标
        metrics["ic_mean"] = result.get("ic_mean", 0.0)
        metrics["ic_std"] = result.get("ic_std", 0.0)
        metrics["ic_ir"] = result.get("ic_ir", 0.0)
        metrics["rankic_mean"] = result.get("rankic_mean", 0.0)
        metrics["rankic_std"] = result.get("rankic_std", 0.0)
        metrics["rankic_ir"] = result.get("rankic_ir", 0.0)

        # 分组收益
        metrics["top_return"] = result.get("top_return", 0.0)
        metrics["bottom_return"] = result.get("bottom_return", 0.0)
        metrics["long_short_return"] = result.get("long_short_return", 0.0)
        metrics["long_short_sharpe"] = result.get("long_short_sharpe", 0.0)
        metrics["monotonicity"] = result.get("monotonicity", 0.0)

        # 其他可能有的指标
        for key in ("annualized_return", "max_drawdown", "daily_turnover"):
            if key in result:
                metrics[key] = result[key]

        # 质量判断
        ic_abs = abs(metrics.get("ic_mean", 0.0))
        ls_sharpe = metrics.get("long_short_sharpe", 0.0)
        metrics["is_quality"] = (
            ic_abs > agent_config.TARGET_CS_IC
            and ls_sharpe > agent_config.TARGET_CS_LS_SHARPE
        )
        metrics["suggestion"] = ""
        if (
            ic_abs > agent_config.TARGET_CS_IC
            and ls_sharpe < -agent_config.TARGET_CS_LS_SHARPE
        ):
            metrics["suggestion"] = (
                f"IC={metrics['ic_mean']:.4f} 但多空 sharpe 为负 ({ls_sharpe:.2f})，"
                f"建议对表达式取反: minus({expression})"
            )

        return metrics

    except Exception as e:
        logger.error(f"CS backtest failed: {e}", exc_info=True)
        return {"error": f"截面回测引擎异常: {e}"}


# ─── 注册工具 ─────────────────────────────────────────

_TS_DESCRIPTION = (
    "回测单个 CTA 时序因子表达式的性能。\n"
    "因子值即仓位：>0 做多，<0 做空，=0 不操作。\n"
    "返回 sharpe_ratio, bps_return, annualized_return 等指标。\n"
    f"质量目标：sharpe > {agent_config.TARGET_SHARPE}, bps_return > {agent_config.TARGET_BPS_RETURN}。\n"
    "注意：\n"
    "- 字段使用 @ 前缀，如 @close, @volume, @buy_amt\n"
    "- 窗口参数只能是 [5,10,20,30,60,240,1440,10000,40000]\n"
    f"- 表达式应简洁，括号数 ≤ {agent_config.MAX_EXPRESSION_BRACKETS}\n"
    "- 如果 sharpe 为负但绝对值较高，可以对表达式取负（加 minus()）重新回测"
)

_CS_DESCRIPTION = (
    "回测单个截面因子表达式的性能。\n"
    "因子值越大代表越看好该标的，系统自动按排名分组做多头/空头。\n"
    "返回 ic_mean, ic_ir, rankic_mean, long_short_return, long_short_sharpe 等指标。\n"
    f"质量目标：IC绝对值 > {agent_config.TARGET_CS_IC}, 多空组合 sharpe > {agent_config.TARGET_CS_LS_SHARPE}。\n"
    "注意：\n"
    "- 字段使用 @ 前缀，如 @close, @volume, @buy_amt\n"
    "- 窗口参数只能是 [5,10,20,30,60,240,1440,10000,40000]\n"
    f"- 表达式应简洁，括号数 ≤ {agent_config.MAX_EXPRESSION_BRACKETS}\n"
    "- 如果 IC 正但多空 sharpe 为负，可以对表达式取负重新回测"
)


@registry.tool(
    name="evaluate_factor",
    description=_CS_DESCRIPTION if _MODE == "crosssection" else _TS_DESCRIPTION,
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
            "description": (
                f"预测收益率周期。"
                f"时序模式可选: {', '.join(agent_config.ALLOWED_RET_FREQUENCIES)}，推荐 30m 或 60m。"
                f"截面模式只能选: {', '.join(agent_config.CS_ALLOWED_RET_FREQUENCIES)}"
                + (
                    f"（已固定为 {agent_config.FIXED_RET_FREQUENCY}，必须使用此值）"
                    if agent_config.FIXED_RET_FREQUENCY
                    else ""
                )
            ),
        },
    },
    required=["expression", "reason", "ret_frequency"],
)
def evaluate_factor(
    expression: str,
    reason: str,
    ret_frequency: str,
) -> dict:
    """回测因子（根据 FACTOR_MODE 自动分发到时序或截面回测）。"""
    # 1. 参数校验
    if not ret_frequency.endswith("m"):
        ret_frequency += "m"

    # 若配置了固定预测周期，则强制覆盖 Agent 的选择
    if agent_config.FIXED_RET_FREQUENCY:
        ret_frequency = agent_config.FIXED_RET_FREQUENCY
        if not ret_frequency.endswith("m"):
            ret_frequency += "m"

    # 根据模式选择合法的预测周期列表
    mode = get_factor_mode()
    allowed = (
        agent_config.CS_ALLOWED_RET_FREQUENCIES
        if mode == "crosssection"
        else agent_config.ALLOWED_RET_FREQUENCIES
    )
    if ret_frequency not in allowed:
        return {"error": f"ret_frequency '{ret_frequency}' 不在允许列表中: {allowed}"}

    # 2. 表达式复杂度检查
    bracket_count = _count_brackets(expression)
    if bracket_count > agent_config.MAX_EXPRESSION_BRACKETS:
        return {
            "error": f"表达式过于复杂（括号数={bracket_count} > {agent_config.MAX_EXPRESSION_BRACKETS}），请简化"
        }

    # 3. 根据模式分发
    if mode == "crosssection":
        return _evaluate_cs_factor(expression, reason, ret_frequency)
    else:
        return _evaluate_ts_factor(expression, reason, ret_frequency)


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
