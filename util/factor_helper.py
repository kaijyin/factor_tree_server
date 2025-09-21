import numpy as np

import factor_tree_py as ft
from load_data.trades_field_loader import get_trade_field_by_month
from util.math import adf_test


def parse_expression(expression: str) -> dict:
    """解析因子表达式"""
    result = {}
    try:
        parse_expression = ft.FactorTree.parse_expression(expression)
        result["parse_expression"] = parse_expression
        result["input_columns"] = ft.FactorTree.get_input_names(parse_expression)
    except Exception as e:
        result["parse_expression"] = ""
        result["input_columns"] = []
        result["error"] = str(e)
    return result


def is_stable(
    expression: str,
    input_columns: list[str],
    symbol: str = "BTCUSDT",
    start_month: str = "202501",
    end_month: str = "202501",
    frequency: str = "1m",
) -> bool:
    """检验表达式是否平稳"""

    df = get_trade_field_by_month(
        symbol=symbol,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        columns=input_columns,
    )
    df.ffill(inplace=True)
    # 截断为一周的数据
    df = df.iloc[-7 * 24 * 60 :]
    init_args = ft.InitArgs(1)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    factors = []
    for _, row in df.iterrows():
        data = {col: np.array([row[col]], dtype=np.float64) for col in input_columns}
        factor_value = factor_tree.update(data)
        factors.append(factor_value[0])
    factors_np = np.array(factors)
    factors_np = np.nan_to_num(factors_np)
    stable = adf_test(factors_np)
    return stable
