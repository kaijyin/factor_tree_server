from mcp.server.fastmcp import FastMCP
from typing import Tuple, List, Dict
from feature_bt import caculate_ic_ir_sharpe
import config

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


# todo 只读表达式需要的字段
@mcp.tool(
    name="factor_performance",
    description="计算因子性能，输入因子表达式和选择这个表达式的原因，返回因子的[ic,ir]\n"
    "要求表达式需要满足算子文档要求，而且对表达式的描述要详细，\n"
    "有金融理论，量价理论，金融行为学理论，或统计理论组成等其他可以有效描述这个因子的先验信息,要求表达式的每一个算子都需要说明。",
)
def factor_performance(expression: str, reason: str) -> Tuple[float, float]:
    return caculate_ic_ir_sharpe(
        config.symbols,
        expression,
        reason,
        config.start_date,
        config.end_date,
        config.frequency,
    )


@mcp.tool(
    name="read_operators",
    description=(
        "读取算子文档，返回 operators.md 文件内容。根据算子文档，查看算子的使用方法，用文档支持的算子编写因子表达式。\n"
        "目前的市场是加密货币合约k线数据,输入的基本字段有ohlcv\n"
        "回测数据频率为5分钟，预测ret为5分钟之后的收益率，数据较高频\n"
        "示例：\n"
        '# expression = "divide(subtract(@close,@open),@close)"\n'
        "# Combined IC: -0.0065, IR: -1.1323, Sharpe: -1.0541\n"
        '# expression = "@close"  # basic factor has no performance\n'
        "# Combined IC: -0.0042, IR: -4.2292, Sharpe: -2.8821\n"
        '# expression = "divide(subtract(@close, ts_ema(@close, 5)),@close)"\n'
        "# Combined IC: -0.0119, IR: -1.5558, Sharpe: -1.2019\n"
        '# expression = "divide(subtract(@close, ts_ema(@close, 10)),@close)"\n'
        "# Combined IC: -0.0125, IR: -1.7021, Sharpe: -1.2050\n"
        '# expression = "divide(subtract(@close, ts_ema(@close, 20)),@close)"  # Example factor expression\n'
        "# Combined IC: -0.0117, IR: -1.5938, Sharpe: -1.1529\n"
        '# expression = "subtract(@close, ts_mean(@close, 20))"  # Example factor expression'
    ),
)
def read_operators() -> str:
    """
    读取 operators.md 文件内容。
    """
    return read_operators_doc("operators.md")


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
