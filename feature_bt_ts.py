import numpy as np
import pandas as pd
import logging
import os
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import factor_tree_py as ft

from util.evaluate import draw_curve, PortfolioMetrics
from util.math import calculate_position_with_intercept, calculate_position
from util.helper import serialize_for_json

from load_data.trades_field_loader import get_trade_field_by_month

import config

# 配置日志
logger = logging.getLogger(__name__)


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

    window = 60 * 24 * 7 * 2  # 回看窗口大小
    # 取一个月比取三个月收益明显更好,能更快监控到趋势的变化
    # 取一周收益更多，但是波动更大，两周或许是一个综合的窗口
    predicate_window = 60 * 24  # 预测窗口大小
    # 取60非常垃圾，直接负收益，因为太收短期波动影响了
    # 取24小时收益更好，12小时其次，48小时其次
    gap = ret_step
    all_positions = []  # 存储所有预测的仓位
    all_timestamps = []  # 存储对应的时间戳
    coefs = []
    # 问题，能否对越近的时间权重更大
    for i in range(0, len(factor_df) - window - predicate_window + 1, predicate_window):
        X = factor_df.iloc[i : i + window - gap].values
        y = return_df.iloc[i : i + window - gap].values

        # 预测窗口数据
        X_pred = factor_df.iloc[i + window : i + window + predicate_window].values
        pred_timestamps = factor_df.iloc[
            i + window : i + window + predicate_window
        ].index

        positions, [coef, intercept] = calculate_position_with_intercept(X, y, X_pred)
        # # 存储结果
        coefs.append([coef, intercept])
        all_positions.extend(positions)
        all_timestamps.extend(pred_timestamps)

    # import matplotlib.pyplot as plt

    # symbol_name = symbol.replace("/", "_")  # 替换斜杠以适应文件名
    # 绘制coefficients变化图
    # coefs_df = pd.DataFrame(coefs, columns=["coef", "intercept"])
    # coefs_df.index = all_timestamps[: len(coefs_df)]
    # coefs_df.plot(title=f"Coefficients for {symbol}", figsize=(12, 6))
    # plt.savefig(f"coefficients_{symbol_name}.png")
    # plt.close()
    # logger.info(f"平均系数: {coefs_df['coef'].mean()}")

    sig_df = pd.DataFrame({"timestamp": all_timestamps, symbol: all_positions})
    sig_df.set_index("timestamp", inplace=True)

    # 对仓位进行标准化处理
    # 这个取一周还是一个月，对整体收益曲线影响不大
    # 取一周比一个月sharpe更好
    sig_df = sig_df / sig_df.abs().rolling(60 * 24 * 7).max()

    sig_df = sig_df.reindex(df.index, fill_value=0)
    df_close = pd.DataFrame({symbol: df["close"]})
    # print(df_close.info())

    def mean_method(x):
        # 缩小alpha确实可以提高bp，但收益下降
        return x.ewm(alpha=0.05, adjust=False).mean().fillna(0)
        # return x
        # return x.rolling(ret_step).mean().fillna(0)

    mean_sig = mean_method(sig_df)
    result = {}
    result["signal"] = mean_sig[symbol]
    result["close"] = df_close[symbol]
    fee = 0.00

    sig_res = draw_curve(
        df_close=df_close,
        sig=mean_sig,
        fee=fee,
        if_draw=if_draw,
        default_shift=1,
        plot_path=f"{output_dir}/pnl_curve_{symbol}.png",  # 保存每个品种的图表
        factor_name=expression,
    )
    result["pnl"] = sig_res["pnl"]
    result["metrics"] = sig_res["metrics"]

    # 降低换手率：缩短交易频率,
    # 降低exposure: 仓位-之前的仓位的滚动mean
    print(f"{symbol}:")
    for key, value in sig_res["metrics"].items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    # pos_sig = sig_df.copy()
    # neg_sig = sig_df.copy()
    # print(f"正向信号数量: {pos_sig[pos_sig > 0].count().sum()}")
    # print(f"负向信号数量: {neg_sig[neg_sig < 0].count().sum()}")
    # pos_sig[pos_sig <= 0] = 0
    # neg_sig[neg_sig >= 0] = 0
    # mean_pos_sig = mean_method(pos_sig)
    # mean_neg_sig = mean_method(neg_sig)

    # 正向信号回测
    # pnl_pos = draw_curve(
    #     df_close=df_close,
    #     sig=mean_pos_sig,
    #     fee=fee,
    #     if_draw=True,
    #     from_dt="2021-01-01",
    #     default_shift=1,
    #     plot_path=f"pnl_curve_pos_{symbol_name}.png",  # 保存正向信号的图表
    # )

    # plt.show()
    # # 负向信号回测
    # pnl_neg = draw_curve(
    #     df_close=df_close,
    #     sig=mean_neg_sig,
    #     fee=fee,
    #     if_draw=True,
    #     from_dt="2021-01-01",
    #     default_shift=1,
    #     plot_path=f"pnl_curve_neg_{symbol_name}.png",  # 保存负向信号的图表
    # )

    # # 计算并展示正/负信号的各项指标
    # P_pos = PortfolioMetrics(mean_pos_sig, pnl_pos)
    # P_pos.calculate_all_metrics()
    # print("正向信号回测指标：", P_pos.metrics)

    # P_neg = PortfolioMetrics(mean_neg_sig, pnl_neg)
    # P_neg.calculate_all_metrics()
    # print("负向信号回测指标：", P_neg.metrics)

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
            msg = f"warning: parsing expression with: {parse_expression} do not match origin expression."
            logger.warning(msg)
            ret_msg += msg + "."
        expression = parse_expression
        input_columes = ft.FactorTree.get_input_names(expression)

    except Exception as e:
        msg = f"Error in parsing expression: {e}"
        logger.error(msg)
        ret_msg += msg
        return 0, 0, 0, 0, ret_msg
    logger.info(f"input_columes: {input_columes}")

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
        futures = []
        for symbol in symbols:
            futures.append(
                executor.submit(
                    evaluate_symbol_metrics,
                    expression=expression,
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    ret_frequency=ret_frequency,
                    input_columns=input_columes,
                    if_draw=True,
                    output_dir=base_output_dir,
                )
            )
        for future in as_completed(futures):
            try:
                result = future.result()
                signals[symbol] = result["signal"]
                closes[symbol] = result["close"]
            except Exception as e:
                logger.error(f"Error processing symbol {symbol}: {e}")
                ret_msg += f"Error processing symbol {symbol}: {e}. "

    # 检查所有signals的索引是否一致
    # for symbol, sig in signals.items():
    #     if not sig.index.equals(signals[symbols[0]].index):
    #         logger.error(f"Signals for {symbol} do not match the first symbol's index.")
    #         return 0, 0, 0, 0, "Signals index mismatch."
    # for symbol, close in closes.items():
    #     if not close.index.equals(closes[symbols[0]].index):
    #         logger.error(f"Closes for {symbol} do not match the first symbol's index.")
    #         return 0, 0, 0, 0, "Closes index mismatch."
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
