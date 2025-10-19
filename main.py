from mcp.server.fastmcp import FastMCP
from feature_bt_ts import evaluate_timeseries_factor
from feature_bt_cs import evaluate_cs_factor
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import logging
import config


logger = logging.getLogger("factor_tree_server")

mcp = FastMCP("factor_tree_server")

NWS_API_BASE = "https://api.factortree.gov"
USER_AGENT = "factor_tree-app/1.0"


@mcp.tool(
    name="evaluate_crossection_factor",
    description="计算单个截面因子指标。\n"
    "Input：因子表达式(expression)、因子表达式背后的逻辑(reason)\n"
    "Output:因子的指标信息字典\n"
    "要求表达式必须满足算子文档要求.\n",
)
def evaluate_crossection_factor(expression: str, reason: str) -> dict:
    return evaluate_cs_factor(
        expression=expression,
        reason=reason,
        symbols=config.cs_symbols_240501_full,
        start_month=config.factor_start_month,
        end_month=config.factor_end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
        parallel=True,
        if_draw=True,
        force_bt=True,
    )


# @mcp.tool(
#     name="evaluate_timeserise_factor",
#     description="计算单个时序因子性能。\n"
#     "Input：因子表达式(expression)、因子表达式背后的逻辑(reason)和预测的周期(ret_frequency,单位m)\n"
#     "Output:evaluate_metricts的dict信息\n"
#     "要求表达式必须满足算子文档要求.\n",
# )
def evaluate_timeserise_factor(
    expression: str, reason: str, ret_frequency: str
) -> dict:
    if not ret_frequency.endswith("m"):
        ret_frequency += "m"  # Ensure ret_frequency ends with 'm'
    return evaluate_timeseries_factor(
        expression=expression,
        reason=reason,
        ret_frequency=ret_frequency,
        symbols=config.symbols,
        start_month=config.factor_start_month,
        end_month=config.factor_end_month,
        frequency=config.frequency,
    )


# @mcp.tool(
#     name="evaluate_timeserise_factors",
#     description="批量计算时序因子性能,一次回测多个因子。\n"
#     "Input：因子表达式列表(expressions)、因子表达式背后的逻辑列表(reasons)和预测的周期列表(ret_frequencys，单位m)\n"
#     "Output:evaluate_metricts的指标列表\n"
#     "要求表达式必须满足算子文档要求.\n",
# )
def evaluate_timeserise_factors(
    expressions: list[str], reasons: list[str], ret_frequencies: list[str]
) -> list[dict]:
    mp.set_start_method("spawn", force=True)
    results = []
    with ProcessPoolExecutor(
        max_workers=min(config.max_workers, len(expressions))
    ) as executor:
        futures = {
            executor.submit(evaluate_timeserise_factor, expr, reason, ret_freq): (
                expr,
                reason,
                ret_freq,
            )
            for expr, reason, ret_freq in zip(expressions, reasons, ret_frequencies)
        }

        for future in as_completed(futures):
            expr, reason, ret_freq = futures[future]
            try:
                result = future.result()
                logger.info(
                    f"Evaluating {expr} with reason {reason} and frequency {ret_freq}: {result}"
                )
                results.append(result)
            except Exception as e:
                logger.error(
                    f"Error evaluating {expr} with reason {reason} and frequency {ret_freq}: {e}"
                )
    return results


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
