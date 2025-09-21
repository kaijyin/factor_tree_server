import numpy as np
import pandas as pd
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


import factor_tree_py as ft

from load_data.trades_field_loader import get_trade_field_by_month
from util.factor_helper import parse_expression, is_stable
import config

logger = logging.getLogger(__name__)


def evaluate_cs_factor_for_interval(
    symbols: list[str],
    expression: str,
    input_columns: list[str],
    month: str,
    ret_frequency: str,
    frequency: str,
) -> dict:
    """
    按照 month 分段回测，计算截面因子IC 值。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "cs_mean(@close, 5)"
        input_columns: 输入特征列，例如 ["close"]
        month: 月份，例如 "202301"
        ret_frequency: 回测频率，例如 "30m"
        frequency: 时间频率，例如 "5m"

    返回:
        dict: 包含 IC 值的字典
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

        df["return"] = df["close"].pct_change(ret_step).shift(-ret_step)
        df.fillna(0, inplace=True)
        data_frames[symbol] = df

    # 将data_frames转化为每一个列单独一个numpy二维数组，每个数组的shape为 (行数, symbol数)
    data = {}
    symbols_list = list(data_frames.keys())
    for column in [input_columns + ["return"]]:
        # 以每个symbol的df[column]为一列，拼成二维数组，并设置为float64
        col_arrays = [
            data_frames[symbol][column].values.astype(np.float64)
            for symbol in symbols_list
        ]
        # 转置，使得每一列为一个symbol
        data[column] = np.stack(col_arrays, axis=1)

    # 初始化因子树
    stock_count = len(data_frames.keys())
    factor_tree = ft.FactorTree(stock_count)
    factor_tree.create_tree(expression)

    ic_values = []
    for i in range(len(data_frames[symbols_list[0]].index)):
        current_data = {col: data[col][i : i + 1, :] for col in input_columns}
        factor_values = factor_tree.update(current_data)
        factor_values = np.nan_to_num(factor_values)
        next_returns = data["return"][i : i + 1, :]
        ic = np.corrcoef(factor_values, next_returns)[0, 1]
        ic_values.append(ic)

    logger.info(f"因子{expression}的时序稳定性检验通过，开始计算IC和IR")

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

    months = pd.date_range(start_month, end_month, freq="M").strftime("%Y%m").tolist()

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        for month in months:
            futures.append(
                executor.submit(
                    evaluate_cs_factor_for_interval,
                    symbols=symbols,
                    expression=expression,
                    input_columns=input_columns,
                    ret_frequency=ret_frequency,
                    frequency=frequency,
                    month=month,
                )
            )

        # 收集结果
        for future in as_completed(futures):
            try:
                result = future.result()
                ic_vals = result["ic_values"]
                ic_values.extend(ic_vals)
            except Exception as e:
                msg = f"Error in calculating metrics for month {month}: {e}"  # type: ignore
                logger.error(f"{msg}")
                return {"error": msg}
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
    logger.info(
        f"重新测试结果: IC={result[0]}, IR={result[1]}, bot_sharpe={result[2]}, top_sharpe={result[3]},nan_ratio={result[4]} "
    )
