from mcp.server.fastmcp import FastMCP
from typing import Tuple, List
from feature_bt import caculate_ic_ir_sharpe
import config
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/feature_bt.log"),  # 输出到日志文件
        # logging.StreamHandler(),  # 输出到终端
    ],
)

mcp = FastMCP("factor_tree_server")

NWS_API_BASE = "https://api.factortree.gov"
USER_AGENT = "factor_tree-app/1.0"


def read_operators_doc(filepath: str) -> str:
    """
    读取 operators.md 文件内容。
    :param filepath: operators.md 文件路径
    :return: 文件内容字符串
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


# todo 1.只读表达式需要的字段 2. ft解析表达式直接崩溃，应该throw异常才对
@mcp.tool(
    name="factor_performance",
    description="计算因子性能，输入因子表达式和选择这个表达式的原因，返回因子的[ic,ir,bot_sharpe,top_sharpe,err]\n"
    "因子的sharpe是分组测试的，BotSharpe是取因子值的后20%(即尾部)求sharpe的结果,TopSharpe是取因子值前20%(即头部)求sharpe的结果\n"
    "要求表达式需要满足算子文档要求，而且对表达式的描述要详细，\n"
    "有金融理论，量价理论，金融行为学理论，或统计理论组成等其他可以有效描述这个因子的先验信息,要求表达式的每一个算子都需要说明。",
)
def factor_performance(expression: str, reason: str):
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
    return {
        "ic": ic,
        "ir": ir,
        "bot_sharpe": bot_sharpe,
        "top_sharpe": top_sharpe,
        "message": msg,
    }


@mcp.tool(
    name="factors_performance",
    description="批量计算因子性能，同时输入多个因子表达式和选择这个表达式的原因，返回每个因子的 [IC, IR, BotSharpe,TopSharpe]\n"
    "因子的sharpe是分组测试的，BotSharpe是取因子值的后20%(即尾部)求sharpe的结果,TopSharpe是取因子值前20%(即头部)求sharpe的结果\n"
    "要求表达式需要满足算子文档要求，而且对表达式的描述要详细，\n"
    "有金融理论，量价理论，金融行为学理论，或统计理论组成等其他可以有效描述这个因子的先验信息,要求表达式的每一个算子都需要说明。",
)
def factors_performance(
    expressions: List[str], reasons: List[str]
) -> List[Tuple[float, float, float, float, str]]:
    """
    批量计算因子性能。

    参数:
        expressions: 因子表达式列表
        reasons: 因子选择原因列表

    返回:
        每个因子的 [表达式, 原因, IC, IR, Sharpe] 的列表
    """
    if len(expressions) != len(reasons):
        raise ValueError("表达式列表和原因列表的长度必须一致！")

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


# @mcp.tool(
#     name="read_operators",
#     description=(
#         "读取回测系统支持的算子文档，根据算子文档，查看算子的使用方法，用文档支持的算子编写因子表达式。\n"
#     ),
# )
# def read_operators() -> str:
#     """
#     读取 operators.md 文件内容。
#     """
#     return read_operators_doc("finiance_data/operators_cn.md")


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio", timeout_ms=30000)  # 设置30秒超时
