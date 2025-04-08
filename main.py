from mcp.server.fastmcp import FastMCP
from typing import Tuple, List, Dict
from factor_tree_server.feature_bt import caculate_ic_ir_sharpe as caculate

mcp = FastMCP("factor_tree_server")

NWS_API_BASE = "https://api.factortree.gov"
USER_AGENT = "factor_tree-app/1.0"


@mcp.tool(
    name="caculate_ic_ir_sharpe",
    description="对因子表达式求ic,ir,sharpe,输入因子表达式，返回ic,ir,sharpe的tuple",
)
def caculate_ic_ir_sharpe(expression: str) -> Tuple[float, float, float]:
    return caculate(expression)


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
