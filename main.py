from mcp.server.fastmcp import FastMCP
from typing import Tuple, List, Dict
from feature_bt import caculate_ic_ir_parallel
import config

mcp = FastMCP("factor_tree_server")

NWS_API_BASE = "https://api.factortree.gov"
USER_AGENT = "factor_tree-app/1.0"


# todo 只读表达式需要的字段
@mcp.tool(
    name="factor_performance",
    description="计算因子性能，输入因子表达式，返回因子的[ic,ir]",
)
def factor_performance(expression: str) -> Tuple[float, float]:
    return caculate_ic_ir_parallel(
        config.symbols, expression, config.start_date, config.end_date, config.frequency
    )


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
