from mcp.server.fastmcp import FastMCP
from feature_bt_ts import evaluate_factor
import config


mcp = FastMCP("factor_tree_server")

NWS_API_BASE = "https://api.factortree.gov"
USER_AGENT = "factor_tree-app/1.0"


@mcp.tool(
    name="evaluate_timeserise_factor",
    description="计算单个时序因子性能。\n"
    "输入：因子表达式和选择这个表达式的原因，返回:[bot_sharpe,top_sharpe,msg]\n"
    "bot_sharpe:取因子值的后20%(即尾部)求sharpe,top_sharpe:取因子值前20%(即头部)求sharpe\n"
    "msg:返回信息，如果一切正常返回'success',如果回测出问题，就返回错误信息或提示\n"
    "要求表达式需要满足算子文档要求.\n"
    "要求表达式都需要说明其背后的逻辑.",
)
def evaluate_timeserise_factor(expression: list[str], reason: list[str]):
    bot_sharpe, top_sharpe, msg = evaluate_factor(
        expression=expression,
        reason=reason,
        symbols=config.symbols,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
    )
    return {
        "bot_sharpe": bot_sharpe,
        "top_sharpe": top_sharpe,
        "msg": msg,
    }


@mcp.tool(
    name="factors_performance",
    description="批量计算因子性能，同时输入多个因子表达式和选择这个表达式的原因，返回每个因子的 [IC, IR, BotSharpe,TopSharpe]\n"
    "因子的sharpe是分组测试的，BotSharpe是取因子值的后20%(即尾部)求sharpe的结果,TopSharpe是取因子值前20%(即头部)求sharpe的结果\n"
    "要求表达式需要满足算子文档要求，而且对表达式的描述要详细，\n"
    "有金融理论，量价理论，金融行为学理论，或统计理论组成等其他可以有效描述这个因子的先验信息,要求表达式的每一个算子都需要说明。",
)
def factors_performance(
    expressions: list[str], reasons: list[str]
) -> list[tuple[float, float, float, float, str]]:
    """
    批量计算因子性能。

    参数:
        expressions: 因子表达式列表
        reasons: 因子选择原因列表

    返回:
        每个因子的 [表达式, 原因, IC, IR, Sharpe] 的列表
    """

    results = []

    for expression, reason in zip(expressions, reasons):
        try:
            ic, ir, bot_sharpe, top_sharpe, msg = caculate_ic_ir_sharpe(
                symbols=config.symbols,
                expression=expression,
                reason=reason,
                start_month=config.start_month,
                end_month=config.end_month,
                frequency=config.frequency,
                ret_frequency=config.ret_frequency,
                interval_months=config.bt_interval_months,
            )

            results.append(
                {
                    "ic": ic,
                    "ir": ir,
                    "bot_sharpe": bot_sharpe,
                    "top_sharpe": top_sharpe,
                    "message": msg,
                }
            )
        except Exception as e:
            results.append(
                {
                    "ic": 0,
                    "ir": 0,
                    "bot_sharpe": 0,
                    "top_sharpe": 0,
                    "message": str(e),
                }
            )

    return results


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
