import numpy as np
import pandas as pd
import logging
import os
import json
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

import factor_tree_py as ft

from util.evaluate import draw_curve, PortfolioMetrics, draw_seg_curve
from util.math import ols
from util.helper import serialize_for_json

from load_data.trades_field_loader import get_trade_field_by_month

import config

# 配置日志
logger = logging.getLogger(__name__)


def filter_top_bottom_signals(signal_series, top_ratio=0.1, bottom_ratio=0.1):
    """
    保留信号的前10%和后10%，中间80%设置为0

    Args:
        signal_series: 信号序列
        top_ratio: 保留顶部信号的比例
        bottom_ratio: 保留底部信号的比例

    Returns:
        过滤后的信号序列
    """
    # 计算滚动分位数阈值
    window = 60 * 24 * 7  # 一周窗口

    # 计算滚动的上下分位数
    rolling_top_threshold = signal_series.rolling(
        window=window, min_periods=window // 2
    ).quantile(1 - top_ratio)
    rolling_bottom_threshold = signal_series.rolling(
        window=window, min_periods=window // 2
    ).quantile(bottom_ratio)

    # 创建过滤后的信号
    filtered_signal = signal_series.copy()

    # 中间80%的信号设置为0
    mask = (signal_series <= rolling_top_threshold) & (
        signal_series >= rolling_bottom_threshold
    )
    filtered_signal[mask] = 0

    return filtered_signal


def calculate_ols_signals(
    symbol: str,
    factor_df: pd.DataFrame,
    return_df: pd.Series,
    ret_step: int,
    window: int = 60 * 24 * 30 * 6,
    predicate_window: int = 60 * 24 * 7,
) -> pd.DataFrame:
    """
    根据因子序列和收益率序列生成预测仓位及对应时间戳。
    参数:
      factor_df: 因子值DataFrame，index为时间戳，columns为品种
      return_df: 收益率Series，对应factor_df.index
      ret_step: 预测步长(bar数)
      window: 回看窗口大小(bar数)
      predicate_window: 预测窗口大小(bar数)
    返回:
      dict:
      positions: 一维数组，每个元素为一次预测的仓位
      timestamps: 对应的时间戳索引
    """
    gap = ret_step
    all_positions = []
    all_timestamps = []

    for i in range(0, len(factor_df) - window - predicate_window + 1, predicate_window):
        # 预测窗口因子
        X = factor_df.iloc[i : i + window - gap].values
        y = return_df.iloc[i : i + window - gap].values

        # 预测窗口数据
        X_pred = factor_df.iloc[i + window : i + window + predicate_window].values
        pred_timestamps = factor_df.iloc[
            i + window : i + window + predicate_window
        ].index

        beta = ols(X, y, fit_intercept=False)
        intercept = beta[0]  # 截取截距
        coef = beta[-1]  # 截取系数
        positions = X_pred * coef + intercept
        # # 存储结果
        all_positions.extend(positions.flatten())
        all_timestamps.extend(pred_timestamps)

    sig_df = pd.DataFrame({symbol: all_positions}, index=all_timestamps)
    return sig_df


def evaluate_symbol_metrics(
    expression: str,
    symbol: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    input_columns: list[str],
    if_draw: bool = True,
    output_dir: str = config.outputdir,
):
    """评估单个交易对的因子表达式性能
    Args:
        expression: 因子表达式
        symbol: 交易对
        start_month: 起始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 回测频率
        input_columns: 输入特征列
        if_draw: 是否绘制图表
        output_dir: 输出目录
    """
    # 能否一个因子同时测多个预测周期
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    df = get_trade_field_by_month(
        symbol=symbol,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        columns=(
            input_columns + ["close"] if "close" not in input_columns else input_columns
        ),
    )
    df.ffill(inplace=True)
    init_args = ft.InitArgs(1)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    factors = []
    for timestamp, row in df.iterrows():
        data = {col: np.array([row[col]], dtype=np.float64) for col in input_columns}
        factor_value = factor_tree.update(data)
        factors.append(factor_value[0])
    factor_df = pd.DataFrame({symbol: factors}, index=df.index)
    return_df = df["close"].shift(-ret_step) / df["close"] - 1
    factor_df.fillna(0, inplace=True)
    return_df.fillna(0, inplace=True)

    sig_df = factor_df.copy()

    # 对仓位进行标准化处理,这个取一周还是一个月，对整体收益曲线影响不大
    sig_df = sig_df / sig_df.abs().rolling(60 * 24 * 7).max()

    df_close = pd.DataFrame({symbol: df["close"]}, index=df.index)

    def mean_method(x):
        # 不平稳化的话，收益不一定会好，但bps一定很垃圾。ewm比rolling稍好一些
        return x.ewm(span=ret_step, adjust=False).mean().fillna(0)

    mean_sig = mean_method(sig_df)

    # 对信号进行过滤
    # 去计算每个分组的收益率指标
    # filtered_mean_sig = mean_sig.copy()
    # for col in filtered_mean_sig.columns:
    #     filtered_mean_sig[col] = filter_top_bottom_signals(
    #         filtered_mean_sig[col], top_ratio=0.1, bottom_ratio=0.0
    #     )

    sig = mean_sig
    result = {}
    result["signal"] = sig[symbol]
    result["close"] = df_close[symbol]
    fee = 0.00

    sig_res = draw_curve(
        df_close=df_close,
        sig=sig,
        fee=fee,
        if_draw=if_draw,
        plot_path=f"{output_dir}/pnl_curve_{symbol}.png",  # 保存每个品种的图表
        factor_name=expression,
    )
    result["pnl"] = sig_res["pnl"]
    result["metrics"] = sig_res["metrics"]

    _ = draw_seg_curve(
        df_close=df_close,
        sig=sig,
        fee=fee,
        if_draw=if_draw,
        plot_path=f"{output_dir}/pnl_curve_seg_{symbol}.png",  # 保存每个品种的分组图表
        factor_name=expression,
    )
    # 降低换手率：缩短交易频率,
    # 降低exposure: 仓位-之前的仓位的滚动mean
    # print(f"{symbol}:")
    # for key, value in sig_res["metrics"].items():
    #     if isinstance(value, (int, float)):
    #         print(f"{key}: {value:.4f}")
    #     else:
    #         print(f"{key}: {value}")
    # pos_sig = sig.copy()
    # neg_sig = sig.copy()
    # print(f"正向信号数量: {pos_sig[pos_sig > 0].count().sum()}")
    # print(f"负向信号数量: {neg_sig[neg_sig < 0].count().sum()}")
    # pos_sig[pos_sig <= 0] = 0
    # neg_sig[neg_sig >= 0] = 0

    # 正向信号回测
    # _ = draw_curve(
    #     df_close=df_close,
    #     sig=pos_sig,
    #     fee=fee,
    #     if_draw=if_draw,
    #     plot_path=f"{output_dir}/pnl_curve_pos_{symbol}.png",  # 保存正向信号的图表
    # )

    # 负向信号回测
    # _ = draw_curve(
    #     df_close=df_close,
    #     sig=neg_sig,
    #     fee=fee,
    #     if_draw=if_draw,
    #     plot_path=f"{output_dir}/pnl_curve_neg_{symbol}.png",  # 保存负向信号的图表
    # )

    return result


def evaluate_factor(
    symbols: list[str],
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    idx: int = 0,
):
    """
    按照 interval_days 分段回测，计算 Sharpe 比率。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_month: 回测开始日期，例如 "202301"
        end_month: 回测结束日期，例如 "202312"
        frequency: 时间频率，例如 "5m"

    """

    logger.info(f"Testing performance of expression: {expression}")
    logger.info(f"Reason: {reason}")
    logger.info(
        f"Start month: {start_month}, End month: {end_month}, frequency: {frequency}, ret_frequency: {ret_frequency}"
    )
    logger.info(f"Backtesting symbols: {symbols}")

    ret_msg = ""
    # 大模型生成的因子有很多都不完整但能够解析计算，先将因子表达式统一成完整的表达式
    # 方便后续去重、存储
    try:
        expression = expression.replace(" ", "")  # 去除所有空格
        parse_expression = ft.FactorTree.parse_expression(expression)
        if parse_expression != expression:
            msg = f"Warning: Parsed expression '{parse_expression}' does not match original expression '{expression}'."
            logger.warning(msg)
            ret_msg += msg + "\n"
        expression = parse_expression
        input_columns = ft.FactorTree.get_input_names(expression)

    except Exception as e:
        msg = f"Error in parsing expression: {e}"
        logger.error(msg)
        return 0, 0, 0, 0, ret_msg
    logger.info(f"input_columns: {input_columns}")

    is_normalized = (
        expression.startswith("ts_zscore")
        or expression.startswith("ts_rank")
        or expression.startswith("ts_minmax")
    )
    if config.auto_normalize and not is_normalized:
        expression = f"ts_zscore({expression},{config.normalize_window})"
        is_normalized = True

    base_output_dir = config.outputdir + "/feature_bt_ts"
    os.makedirs(base_output_dir, exist_ok=True)

    # 单独读取每个 interval 的数据
    signals = {}
    closes = {}
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = {}
        for symbol in symbols:
            futures[symbol] = executor.submit(
                evaluate_symbol_metrics,
                expression=expression,
                symbol=symbol,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                ret_frequency=ret_frequency,
                input_columns=input_columns,
                if_draw=True,
                output_dir=base_output_dir,
            )
        for symbol, future in futures.items():
            try:
                result = future.result()
                signals[symbol] = result["signal"]
                closes[symbol] = result["close"]
            except Exception as e:
                logger.error(f"Error processing symbol {symbol}: {e}")
                ret_msg += f"Error processing symbol {symbol}: {e}. "
                return 0, 0, 0, 0, ret_msg

    signals_df = pd.DataFrame(signals)
    closes_df = pd.DataFrame(closes)
    signals_df.fillna(0, inplace=True)
    closes_df.fillna(0, inplace=True)

    fee = 0
    res = draw_curve(
        df_close=closes_df,
        sig=signals_df,
        fee=fee,
        if_draw=True,
        plot_path=f"{base_output_dir}/pnl_curve_all.png",  # 保存所有品种的图表
        factor_name=expression,
    )
    metric = res["metrics"]
    # 计算详细的策略指标
    for key, value in metric.items():
        if isinstance(value, (float)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    metric["args"] = {
        "symbols": symbols,
        "start_month": start_month,
        "end_month": end_month,
        "expression": expression,
        "reason": reason,
        "frequency": frequency,
        "ret_frequency": ret_frequency,
    }

    metric = serialize_for_json(metric, decimals=4)
    # 保存到 JSON 文件
    with open(f"{base_output_dir}/{idx}_grid_search_results.json", "w") as f:
        json.dump(metric, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":

    evaluate_factor(
        symbols=config.symbols,
        expression=config.expression,
        reason=config.reason,
        start_month=config.factor_start_month,
        end_month=config.factor_end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
    )
