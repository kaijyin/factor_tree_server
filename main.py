from mcp.server.fastmcp import FastMCP
from typing import Tuple, List, Dict
from factor_tree_server.feature_bt import caculate_ic_ir_sharpe as caculate
import config

mcp = FastMCP("factor_tree_server")

NWS_API_BASE = "https://api.factortree.gov"
USER_AGENT = "factor_tree-app/1.0"

@mcp.tool(
    name="factor_performance",
    description="计算因子性能，输入因子表达式，返回因子的[ic,ir,sharpe]",
)
def factor_performance(expression: str) -> Tuple[float, float, float]:
    return caculate(config.symbols,expression,config.start_date,config.end_date,config.frequency)


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
