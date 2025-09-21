import numpy as np
import pandas as pd
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


import factor_tree_py as ft

from load_data.trades_field_loader import get_trade_field_by_month
from util.factor_helper import parse_expression, is_stable
from util.helper import get_month_range
from util.math import calculate_seg_return
import config

logger = logging.getLogger(__name__)


# def evaluate_cs_factor_for_interval(
#     symbols: list[str],
#     expression: str,
#     input_columns: list[str],
#     month: str,
#     ret_frequency: str,
#     frequency: str,
# ) -> dict:
#     """
#     按照 month 分段回测，计算截面因子IC 值。

#     参数:
#         symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
#         expression: 因子表达式，例如 "cs_mean(@close, 5)"
#         input_columns: 输入特征列，例如 ["close"]
#         month: 月份，例如 "202301"
#         ret_frequency: 回测频率，例如 "30m"
#         frequency: 时间频率，例如 "5m"

#     返回:
#         dict: 包含 IC 值的字典
#     """
#     logger.info(f"计算因子{expression}在{month}的IC值")
#     ret_step = int(
#         pd.Timedelta(ret_frequency).total_seconds()
#         / pd.Timedelta(frequency).total_seconds()
#     )
#     data_frames = {}
#     for symbol in symbols:
#         df = get_trade_field_by_month(
#             symbol=symbol,
#             start_month=month,
#             end_month=month,
#             frequency=frequency,
#             columns=(list(set(input_columns + ["close"]))),
#         )

#         df["return"] = df["close"].pct_change(ret_step).shift(-ret_step)
#         df.fillna(0, inplace=True)
#         data_frames[symbol] = df

#     # 将data_frames转化为每一个列单独一个numpy二维数组，每个数组的shape为 (行数, symbol数)
#     data = {}
#     symbols_list = list(data_frames.keys())
#     all_columns = input_columns + ["return"]
#     for column in all_columns:
#         # 以每个symbol的df[column]为一列，拼成二维数组，并设置为float64
#         col_arrays = [
#             data_frames[symbol][column].values.astype(np.float64)
#             for symbol in symbols_list
#         ]
#         # 转置，使得每一列为一个symbol
#         data[column] = np.stack(col_arrays, axis=1)

#     # 初始化因子树
#     stock_count = len(data_frames.keys())
#     factor_tree = ft.FactorTree(stock_count)
#     factor_tree.create_tree(expression)

#     ic_values = []
#     for i in range(len(data_frames[symbols_list[0]].index)):
#         current_data = {col: data[col][i : i + 1, :][0] for col in input_columns}
#         factor_values = factor_tree.update(current_data)
#         factor_values = np.nan_to_num(factor_values)
#         next_returns = data["return"][i : i + 1, :][0]
#         print(next_returns)
#         ic = np.corrcoef(factor_values, next_returns)[0, 1]
#         print(ic)
#         ic_values.append(ic)

#     return {"ic_values": ic_values}


def evaluate_cs_factor_for_interval(
    symbols: list[str],
    expression: str,
    input_columns: list[str],
    month: str,
    ret_frequency: str,
    frequency: str,
) -> dict:
    """
    对每个symbol单独计算其因子值，最后统一计算IC。
    """
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    data_frames = {}
    for symbol in symbols:
        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=month,
            end_month=month,
            frequency=frequency,
            columns=(list(set(input_columns + ["close"]))),
        )
        print(df)
        df["return"] = df["close"].pct_change(ret_step).shift(-ret_step)
        df.fillna(0, inplace=True)
        data_frames[symbol] = df

    # 为每个symbol单独创建factor_tree，stock=1
    factor_trees = {}
    factor_values_dict = {}
    for symbol in symbols:
        factor_tree = ft.FactorTree(1)
        factor_tree.create_tree(expression)
        factor_trees[symbol] = factor_tree
        factor_values_dict[symbol] = []

    # 统一对所有symbol的每个时刻计算因子值
    index = data_frames[symbols[0]].index
    for i in range(len(index)):
        for symbol in symbols:
            df = data_frames[symbol]
            # 构造当前时刻的输入数据，shape为(1,)
            current_data = {col: np.array([df[col].iloc[i]]) for col in input_columns}
            factor_value = factor_trees[symbol].update(current_data)
            # factor_value shape: (1,)
            factor_values_dict[symbol].append(factor_value[0])

    # 构造因子值和收益的二维数组，shape=(时刻数, symbol数)
    factor_matrix = np.array(
        [factor_values_dict[symbol] for symbol in symbols]
    ).T  # shape: (T, N)
    return_matrix = np.array(
        [data_frames[symbol]["return"].values for symbol in symbols]
    ).T  # shape: (T, N)

    ic_values = []
    for t in range(factor_matrix.shape[0]):
        factor_row = factor_matrix[t]
        return_row = return_matrix[t]
        if np.nanstd(return_row) == 0.0:
            ic = np.nan
        else:
            ic = np.corrcoef(factor_row, return_row)[0, 1]
            ic_values.append(ic)

    return {"ic_values": ic_values}


def evaluate_cs_factor(
    symbols: list[str],
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    force_bt: bool = False,
) -> dict:
    """
    按照 interval_days 分段回测，计算 IC、IR等指标。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_month: 回测开始日期，例如 "202301"
        end_month: 回测结束日期，例如 "202312"
        frequency: 时间频率，例如 "5m"

    返回:
        dict: 包含 IC、IR等指标的字典
    """

    start_ts = time.perf_counter()
    logger.info(f"Testing performance of expression: {expression} reason: {reason}")
    # 检查是否已经回测过
    if not force_bt:
        df = pd.read_csv(config.feature_file_path)
        if not df[df["expression"] == expression].empty:
            logger.info(f"Expression {expression} already backtested. Skipping.")
            return {"error": "Expression already backtested"}

    if config.auto_normalize:
        expression = f"cs_zscore({expression})"

    parse_result = parse_expression(expression)
    expression = parse_result["parse_expression"]
    if expression == "":
        logger.error(f"parse_expression failed. error:{parse_result['error']}")
        return {"error": parse_result["error"]}
    input_columns = parse_result["input_columns"]
    # stable = is_stable(expression, input_columns)
    # if not stable:
    #     logger.warning(f"Expression {expression} is not stable, skip.")
    #     return {"error": f"Expression {expression} is not stable"}

    ic_values = []

    months = get_month_range(start_month, end_month)

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        future_to_month = {}
        for month in months:
            future = executor.submit(
                evaluate_cs_factor_for_interval,
                symbols=symbols,
                expression=expression,
                input_columns=input_columns,
                ret_frequency=ret_frequency,
                frequency=frequency,
                month=month,
            )
            future_to_month[future] = month

        # 收集结果
        for future in as_completed(future_to_month):
            month = future_to_month[future]
            try:
                result = future.result()
                ic_vals = result["ic_values"]
                logger.info(
                    f"计算因子{expression}在{month}的IC值: {np.nanmean(ic_vals)}"
                )
                ic_values.extend(ic_vals)
            except Exception as e:
                msg = f"Error in calculating metrics for month {month}: {e}"
                logger.error(f"{msg}")
                # 继续处理其他月份，而不是直接返回错误
                continue
    ic_mean = np.nanmean(ic_values)
    ic_std = np.nanstd(ic_values)
    ir = ic_mean / ic_std

    elapse = time.perf_counter() - start_ts
    logger.info(
        f"Total time taken for backtest cs factor {expression}: {elapse:.2f} seconds"
    )
    return {"ic": ic_mean, "ir": ir}


if __name__ == "__main__":

    result = evaluate_cs_factor(
        symbols=config.symbols,
        expression=config.expression,
        reason=config.reason,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
        force_bt=True,
    )
    if "error" in result:
        logger.error(f"测试结果: {result['error']}")
        exit(1)
    logger.info(f"测试结果: IC={result['ic']}, IR={result['ir']}")
