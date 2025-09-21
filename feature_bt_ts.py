from ast import expr
import numpy as np
import pandas as pd
import logging
import os
import json
import shutil
import time
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import factor_tree_py as ft


FIELD_MAP = {
    "@vwap_pos_5": "(@close/ts_wmean(@close,@volume,5)-1)",
    "@vwap_pos_10": "(@close/ts_wmean(@close,@volume,10)-1)",
    "@vwap_pos_30": "(@close/ts_wmean(@close,@volume,30)-1)",
    "@vwap_pos_60": "(@close/ts_wmean(@close,@volume,60)-1)",
    "@vwap_pos_120": "(@close/ts_wmean(@close,@volume,120)-1)",
    "@vwap_pos_240": "(@close/ts_wmean(@close,@volume,240)-1)",
    "@price_ret_5": "ts_ret(@close,5)",
    "@price_ret_10": "ts_ret(@close,10)",
    "@price_ret_30": "ts_ret(@close,30)",
    "@price_ret_60": "ts_ret(@close,60)",
    "@price_ret_120": "ts_ret(@close,120)",
    "@price_ret_240": "ts_ret(@close,240)",
    "@price_ret_1440": "ts_ret(@close,1440)",
    "@price_mom_5": "(@close/ts_mean(@close,5) -1)",
    "@price_mom_10": "(@close/ts_mean(@close,10) -1)",
    "@price_mom_30": "(@close/ts_mean(@close,30) -1)",
    "@price_mom_60": "(@close/ts_mean(@close,60) -1)",
    "@price_mom_120": "(@close/ts_mean(@close,120) -1)",
    "@price_mom_240": "(@close/ts_mean(@close,240) -1)",
    "@maxp_5": "(@close/ts_max(@high,5))",
    "@maxp_10": "(@close/ts_max(@high,10))",
    "@maxp_30": "(@close/ts_max(@high,30))",
    "@maxp_60": "(@close/ts_max(@high,60))",
    "@maxp_120": "(@close/ts_max(@high,120))",
    "@maxp_240": "(@close/ts_max(@high,240))",
    "@maxp_1440": "(@close/ts_max(@high,1440))",
    "@minp_5": "(ts_min(@low,5)/@close)",
    "@minp_10": "(ts_min(@low,10)/@close)",
    "@minp_30": "(ts_min(@low,30)/@close)",
    "@minp_60": "(ts_min(@low,60)/@close)",
    "@minp_120": "(ts_min(@low,120)/@close)",
    "@minp_240": "(ts_min(@low,240)/@close)",
    "@minp_1440": "(ts_min(@low,1440)/@close)",
    "@highlow_5": "((@close-ts_min(@low,5))/(ts_max(@high,5)-ts_min(@low,5))-0.5)",
    "@highlow_10": "((@close-ts_min(@low,10))/(ts_max(@high,10)-ts_min(@low,10))-0.5)",
    "@highlow_30": "((@close-ts_min(@low,30))/(ts_max(@high,30)-ts_min(@low,30))-0.5)",
    "@highlow_60": "((@close-ts_min(@low,60))/(ts_max(@high,60)-ts_min(@low,60))-0.5)",
    "@highlow_120": "((@close-ts_min(@low,120))/(ts_max(@high,120)-ts_min(@low,120))-0.5)",
    "@highlow_240": "((@close-ts_min(@low,240))/(ts_max(@high,240)-ts_min(@low,240))-0.5)",
    "@highlow_1440": "((@close-ts_min(@low,1440))/(ts_max(@high,1440)-ts_min(@low,1440))-0.5)",
    "@cnt_imb": "imbalance(@buy_cnt,@sell_cnt)",
    "@cnt_imb_5": "imbalance(ts_sum(@buy_cnt,5),ts_sum(@sell_cnt,5))",
    "@cnt_imb_10": "imbalance(ts_sum(@buy_cnt,10),ts_sum(@sell_cnt,10))",
    "@cnt_imb_30": "imbalance(ts_sum(@buy_cnt,30),ts_sum(@sell_cnt,30))",
    "@cnt_imb_60": "imbalance(ts_sum(@buy_cnt,60),ts_sum(@sell_cnt,60))",
    "@cnt_imb_120": "imbalance(ts_sum(@buy_cnt,120),ts_sum(@sell_cnt,120))",
    "@amt_imb": "imbalance(@buy_amt,@sell_amt)",
    "@amt_imb_5": "imbalance(ts_sum(@buy_amt,5),ts_sum(@sell_amt,5))",
    "@amt_imb_10": "imbalance(ts_sum(@buy_amt,10),ts_sum(@sell_amt,10))",
    "@amt_imb_30": "imbalance(ts_sum(@buy_amt,30),ts_sum(@sell_amt,30))",
    "@amt_imb_60": "imbalance(ts_sum(@buy_amt,60),ts_sum(@sell_amt,60))",
    "@amt_imb_120": "imbalance(ts_sum(@buy_amt,120),ts_sum(@sell_amt,120))",
    "@large_amt_imb": "imbalance(@large_buy_amt,@large_sell_amt)",
    "@large_amt_imb_5": "imbalance(ts_sum(@large_buy_amt,5),ts_sum(@large_sell_amt,5))",
    "@large_amt_imb_10": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,10),ts_sum(@large_sell_amt+@huge_sell_amt,10))",
    "@large_amt_imb_30": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,30),ts_sum(@large_sell_amt+@huge_sell_amt,30))",
    "@large_amt_imb_60": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,60),ts_sum(@large_sell_amt+@huge_sell_amt,60))",
    "@large_amt_imb_120": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,120),ts_sum(@large_sell_amt+@huge_sell_amt,120))",
    "@huge_amt_imb": "imbalance(@huge_buy_amt,@huge_sell_amt)",
    "@huge_amt_imb_5": "imbalance(ts_sum(@huge_buy_amt,5),ts_sum(@huge_sell_amt,5))",
    "@huge_amt_imb_10": "imbalance(ts_sum(@huge_buy_amt,10),ts_sum(@huge_sell_amt,10))",
    "@huge_amt_imb_30": "imbalance(ts_sum(@huge_buy_amt,30),ts_sum(@huge_sell_amt,30))",
    "@huge_amt_imb_60": "imbalance(ts_sum(@huge_buy_amt,60),ts_sum(@huge_sell_amt,60))",
    "@huge_amt_imb_120": "imbalance(ts_sum(@huge_buy_amt,120),ts_sum(@huge_sell_amt,120))",
    "@large_cnt_rt_5": "ts_sum(@large_cnt+@huge_cnt,5)/ts_sum(@count,5)",
    "@large_cnt_rt_10": "ts_sum(@large_cnt+@huge_cnt,10)/ts_sum(@count,10)",
    "@large_cnt_rt_30": "ts_sum(@large_cnt+@huge_cnt,30)/ts_sum(@count,30)",
    "@large_cnt_rt_60": "ts_sum(@large_cnt+@huge_cnt,60)/ts_sum(@count,60)",
    "@large_cnt_rt_120": "ts_sum(@large_cnt+@huge_cnt,120)/ts_sum(@count,120)",
    "@large_cnt_rt_mom_5": "(@large_cnt_rt/@large_cnt_rt_5 -1)",
    "@large_cnt_rt_mom_10": "(@large_cnt_rt_5/@large_cnt_rt_10 -1)",
    "@large_cnt_rt_mom_30": "(@large_cnt_rt_10/@large_cnt_rt_30 -1)",
    "@large_cnt_rt_mom_60": "(@large_cnt_rt_30/@large_cnt_rt_60 -1)",
    "@large_cnt_imb": "imbalance(@large_buy_cnt,@large_sell_cnt)",
    "@small_cnt_imb": "imbalance(@small_buy_cnt,@small_sell_cnt)",
    "@large_small_cnt_imbb_5": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),5)",
    "@large_small_cnt_imbb_10": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),10)",
    "@large_small_cnt_imbb_30": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),30)",
    "@large_small_cnt_imbb_60": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),60)",
    "@large_small_cnt_imbb_120": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),120)",
    "@large_small_vol_imbb_5": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),5)",
    "@large_small_vol_imbb_10": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),10)",
    "@large_small_vol_imbb_30": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),30)",
    "@large_small_vol_imbb_60": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),60)",
    "@large_small_vol_imbb_120": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),120)",
    "@amt_imb": "imbalance(@buy_amt,@sell_amt)",
    "@cnt_imb": "imbalance(@buy_cnt,@sell_cnt)",
    "@amt_cnt_imbb_5": "ts_mean(imbalance(@amt_imb,@cnt_imb),5)",
    "@amt_cnt_imbb_10": "ts_mean(imbalance(@amt_imb,@cnt_imb),10)",
    "@amt_cnt_imbb_30": "ts_mean(imbalance(@amt_imb,@cnt_imb),30)",
    "@amt_cnt_imbb_60": "ts_mean(imbalance(@amt_imb,@cnt_imb),60)",
    "@amt_cnt_imbb_120": "ts_mean(imbalance(@amt_imb,@cnt_imb),120)",
    "@ret_rv_5": "ts_mean(@ret_rv,5)",
    "@ret_rv_10": "ts_mean(@ret_rv,10)",
    "@ret_rv_30": "ts_mean(@ret_rv,30)",
    "@ret_rv_60": "ts_mean(@ret_rv,60)",
    "@ret_rv_120": "ts_mean(@ret_rv,120)",
    "@ret_rv_mom_5": "(@ret_rv/@ret_rv_5-1)",
    "@ret_rv_mom_10": "(@ret_rv_5/@ret_rv_10-1)",
    "@ret_rv_mom_30": "(@ret_rv_10/@ret_rv_30-1)",
    "@ret_rv_mom_60": "(@ret_rv_30/@ret_rv_60-1)",
    "@ret_rv_mom_120": "(@ret_rv_60/@ret_rv_120-1)",
    "@vol_mean": "(@volume/@count)",
    "@vol_cv": "(@vol_std/@vol_mean)",
}

from util.evaluate import (
    draw_curve,
    draw_seg_curve,
    draw_seg_return,
    draw_rolling_ic,
    draw_pos_neg_curve,
)
from util.math import adf_test
from util.helper import (
    serialize_for_json,
    norm_signals,
    filter_top_bottom_signals,
    clip_extreme_signals,
    parse_expression,
)

from load_data.trades_field_loader import get_trade_field_by_month

import config

# 配置日志
logger = logging.getLogger(__name__)


def save_factors(
    high_value_file: str = None, all_file: str = None, clean_file: bool = False
):
    """
    读取所有保存的因子回测结果，筛选出优秀的因子并保存到CSV文件
    """
    import os
    import json
    import pandas as pd
    import re
    import datetime as dt

    # 获取feature_bt_ts目录
    feature_bt_ts_dir = os.path.join(config.outputdir, "feature_bt_ts")

    if not os.path.exists(feature_bt_ts_dir):
        logger.warning(f"Directory {feature_bt_ts_dir} does not exist")
        return

    all_factors = []
    high_value_factors = []

    def filter_func(factor_data: dict) -> bool:
        try:
            sharpe_ratio = factor_data.get("sharpe_ratio", 0)
            return sharpe_ratio > 1
        except Exception as e:
            logger.error(f"Error in filter_func: {e}")
            return False

    # 遍历所有数字命名的文件夹
    for folder_name in os.listdir(feature_bt_ts_dir):
        folder_path = os.path.join(feature_bt_ts_dir, folder_name)
        # 检查是否为目录且文件夹名全为数字
        if os.path.isdir(folder_path) and re.match(r"^\d+$", folder_name):
            json_file = os.path.join(folder_path, "grid_search_results.json")
            if os.path.exists(json_file):
                # 读取JSON文件
                with open(json_file, "r", encoding="utf-8") as f:
                    factor_data = json.load(f)

                # 创建一行数据
                row_data = {}

                # 复制所有基础指标
                for key, value in factor_data.items():
                    if key != "args":
                        key = key.replace(" ", "_").lower().strip()
                        row_data[key] = value

                # 提取args中的特定字段
                if "args" in factor_data:
                    args = factor_data["args"]
                    row_data["expression"] = args.get("expression", "")
                    row_data["origin_expression"] = args.get("origin_expression", "")
                    row_data["reason"] = args.get("reason", "")
                    row_data["frequency"] = args.get("frequency", "")
                    row_data["ret_frequency"] = args.get("ret_frequency", "")
                    row_data["symbols"] = str(args.get("symbols", []))  # 转为字符串

                row_data["save_time"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if filter_func(row_data):
                    high_value_factors.append(row_data)
                else:
                    all_factors.append(row_data)

    # 转换为DataFrame并保存
    # if all_factors:
    df = pd.DataFrame(all_factors)
    df_high_value = pd.DataFrame(high_value_factors)
    if high_value_file and os.path.exists(high_value_file):
        existing_df = pd.read_csv(high_value_file)
        df_high_value = pd.concat([existing_df, df_high_value], ignore_index=True)
    if all_file and os.path.exists(all_file):
        existing_df = pd.read_csv(all_file)
        df = pd.concat([existing_df, df], ignore_index=True)

    # 按照expression去重，保留save_time最新的一条记录
    df = df.sort_values("save_time", ascending=False).drop_duplicates(
        subset=["expression"], keep="first"
    )
    df_high_value = df_high_value.sort_values(
        "save_time", ascending=False
    ).drop_duplicates(subset=["expression"], keep="first")
    # 按Sortino Ratio绝对值降序排序
    df["abs_sharpe"] = df["sharpe_ratio"].abs()
    df = df.sort_values("abs_sharpe", ascending=False)
    df = df.drop("abs_sharpe", axis=1)

    df_high_value["abs_sharpe"] = df_high_value["sharpe_ratio"].abs()
    df_high_value = df_high_value.sort_values("abs_sharpe", ascending=False)
    df_high_value = df_high_value.drop("abs_sharpe", axis=1)

    columns = [
        "sharpe_ratio",
        "sortino_ratio",
        "bps_return",
        "ret_frequency",
        "frequency",
        "expression",
        "reason",
        "annualized_return",
        "calmar_ratio",
        "leverage",
        "exposure",
        "not_empty_days",
        "daily_turnover",
        "total_turnover",
        "max_drawdown",
        "max_drawdown_days",
        "std",
        "skew",
        "kurt",
        "mean_traded_coins",
        "origin_expression",
        "symbols",
        "begin_dt",
        "end_dt",
        "run_days",
        "save_time",
    ]
    df_high_value.to_csv(
        high_value_file, columns=columns, index=False, encoding="utf-8"
    )
    df.to_csv(all_file, columns=columns, index=False, encoding="utf-8")
    logger.info(
        f"Successfully saved {len(df_high_value)} qualified factors to {high_value_file} and {len(df)} qualified factors to {all_file}"
    )
    if clean_file:
        for folder_name in os.listdir(feature_bt_ts_dir):
            folder_path = os.path.join(feature_bt_ts_dir, folder_name)
            if os.path.isdir(folder_path) and re.match(r"^\d+$", folder_name):
                shutil.rmtree(folder_path)
                logger.info(f"Deleted folder {folder_path}")


def remove_non_stable_factors():
    """删除非平稳的因子（并行执行，仅提交is_stable函数）"""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    factor_df = pd.read_csv(config.saved_factors)
    print(f"Loaded {len(factor_df)} factors from saved_factors.csv")

    # 预先解析所有表达式所需字段
    expr_inputcols = []
    for _, row in factor_df.iterrows():
        expr = row["expression"]
        parse_result = parse_expression(expr)
        input_columns = parse_result["input_columns"]
        expr_inputcols.append((expr, input_columns))

    results = []
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = {
            executor.submit(is_stable, expr, input_columns): expr
            for expr, input_columns in expr_inputcols
        }
        for future in as_completed(futures):
            expr = futures[future]
            try:
                stable = future.result()
            except Exception as e:
                logger.warning(f"Expression {expr} check failed: {e}")
                stable = False
            if not stable:
                logger.warning(f"Expression {expr} is not stable, skip.")
            results.append((expr, stable))

    # 只保留平稳的因子
    stable_exprs = set(expr for expr, stable in results if stable)
    filtered_df = factor_df[factor_df["expression"].isin(stable_exprs)]

    filtered_df.to_csv(config.saved_factors, index=False)
    logger.info(
        f"Successfully removed {len(factor_df) - len(filtered_df)} non-stable factors from {config.saved_factors}"
    )


def re_evaluate_saved_factors():
    """重新评估保存的因子"""
    factor_df = pd.read_csv(config.saved_factors)
    print(f"Loaded {len(factor_df)} factors from saved_factors.csv")
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        for _, row in factor_df.iterrows():
            expr = row["expression"]
            reason = row["reason"]
            ret_freq = row["ret_frequency"]
            futures.append(
                executor.submit(
                    evaluate_timeseries_factor,
                    symbols=config.symbols,
                    expression=expr,
                    reason=reason,
                    ret_frequency=ret_freq,
                    start_month=config.factor_start_month,
                    end_month=config.factor_end_month,
                    frequency=config.frequency,
                    parallel=False,
                )
            )
        for future in as_completed(futures):
            try:
                result = future.result()
                logger.info(f"Re-evaluated factor: {result}")
            except Exception as e:
                logger.error(f"Error re-evaluating factor: {e}")
    save_factors(
        high_value_file=config.saved_factors,
        all_file=config.all_factors,
        clean_file=True,
    )


def is_stable(expression: str, input_columns: list[str]) -> bool:
    """检验表达式是否平稳"""
    import time

    start_time = time.time()
    df = get_trade_field_by_month(
        symbol="BTCUSDT",
        start_month=config.start_month,
        end_month=config.start_month,
        frequency=config.frequency,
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
    elapsed_time = time.time() - start_time
    logger.info(
        f"is_stable executed in {elapsed_time:.2f} seconds for expression: {expression} stable: {stable}"
    )
    return stable


def evaluate_symbol_metrics(
    expression: str,
    symbol: str,
    start_month: str,
    end_month: str,
    frequency: str,
    reb_frequency: str,
    ret_frequency: str,
    input_columns: list[str],
    output_dir: str = config.outputdir,
):
    """评估单个交易对的因子表达式性能
    Args:
        expression: 因子表达式
        symbol: 交易对
        start_month: 起始月份
        end_month: 结束月份
        frequency: 数据频率
        reb_frequency: 调仓频率
        ret_frequency: 回测频率
        input_columns: 输入特征列
        output_dir: 输出目录
    """
    logger.info(f"Evaluating symbol: {symbol} with expression: {expression}")
    # 能否一个因子同时测多个预测周期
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
    for _, row in df.iterrows():
        data = {col: np.array([row[col]], dtype=np.float64) for col in input_columns}
        factor_value = factor_tree.update(data)
        factors.append(factor_value[0])
    factor_df = pd.DataFrame({symbol: factors}, index=df.index)
    factor_df.fillna(0, inplace=True)

    logger.info(f"factor_df: {factor_df.describe()}")

    # 线性回归只会引入噪声
    sig_df = factor_df.copy()

    norm_window = 60 * 24 * 7
    sig_df = norm_signals(signals=sig_df, window=norm_window, norm_func="zscore")
    # 是否去极值对因子性能影响不大
    # sig_df = clip_extreme_signals(
    #     signals=sig_df, window=norm_window, upper=0.999, lower=0.001
    # )
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    logger.info(f"sig_df: {sig_df.describe()}")
    # 如果不加平滑，就相当于预测1m
    sig_df = sig_df.ewm(span=ret_step, adjust=False).mean().fillna(0)
    # sig_df = filter_top_bottom_signals(
    #     signal_series=sig_df,
    #     window=norm_window,
    #     top_ratio=0.1,
    #     bottom_ratio=0.1,
    # )
    df_close = pd.DataFrame({symbol: df["close"]}, index=df.index)

    # if reb_frequency != frequency:
    #     reb_step = int(
    #         pd.Timedelta(reb_frequency).total_seconds()
    #         / pd.Timedelta(frequency).total_seconds()
    #     )
    #     # sig_df = sig_df.rolling(window=reb_step).mean().fillna(0)
    #     # sig_df = sig_df.ewm(span=reb_step, adjust=False).mean().fillna(0)
    #     sig_df = sig_df[::reb_step]
    #     df_close = df_close[::reb_step]

    sig = sig_df
    result = {}
    result["signal"] = sig[symbol]
    result["close"] = df_close[symbol]
    if config.draw:
        draw_curve(
            df_close=df_close,
            sig=sig,
            if_draw=True,
            plot_path=f"{output_dir}/pnl_curve_{symbol}.png",  # 保存每个品种的图表
            factor_name=expression,
        )
        draw_seg_return(
            df_close=df_close,
            sig=sig,
            plot_path=f"{output_dir}/seg_return_{symbol}.png",  # 保存每个品种的分组收益图
            factor_name=expression,
        )
        # draw_rolling_ic(
        #     df_close=df_close,
        #     sig=sig,
        #     plot_path=f"{output_dir}/rolling_ic_{symbol}.png",
        #     factor_name=expression,
        # )
        draw_pos_neg_curve(
            df_close=df_close,
            sig=sig,
            plot_path=f"{output_dir}/pnl_pos_neg_curve_{symbol}.png",
            factor_name=expression,
        )
        # draw_seg_curve(
        #     df_close=df_close,
        #     sig=sig,
        #     plot_path=f"{output_dir}/pnl_curve_seg_{symbol}.png",  # 保存每个品种的分组图表
        #     factor_name=expression,
        #     seg_num=1,
        # )
    return result


def evaluate_factor_symbols(
    symbols: list[str],
    expression: str,
    start_month: str,
    end_month: str,
    frequency: str,
    reb_frequency: str,
    ret_frequency: str,
    input_columns: list[str],
    output_dir: str,
    parallel: bool = True,
):

    signals = {}
    closes = {}
    if parallel:
        import multiprocessing as mp

        mp.set_start_method("spawn", force=True)
        ret_msg = ""
        with ProcessPoolExecutor(
            max_workers=min(len(symbols), config.max_workers)
        ) as executor:
            futures = {}
            for symbol in symbols:
                future = executor.submit(
                    evaluate_symbol_metrics,
                    expression=expression,
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    reb_frequency=reb_frequency,
                    ret_frequency=ret_frequency,
                    input_columns=input_columns,
                    output_dir=output_dir,
                )

                futures[future] = symbol

            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    result = future.result()
                    signals[symbol] = result["signal"]
                    closes[symbol] = result["close"]
                    logger.info(f"Completed processing symbol: {symbol}")
                except Exception as e:
                    logger.error(f"Error processing symbol {symbol}: {e}")
                    ret_msg += f"Error processing symbol {symbol}: {e}. "
                    return {"error": ret_msg}
    else:
        for symbol in symbols:
            result = evaluate_symbol_metrics(
                expression=expression,
                symbol=symbol,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                reb_frequency=reb_frequency,
                ret_frequency=ret_frequency,
                input_columns=input_columns,
                output_dir=output_dir,
            )
            signals[symbol] = result["signal"]
            closes[symbol] = result["close"]
            logger.info(f"Completed processing symbol: {symbol}")
    return {"signals": signals, "closes": closes}


def replace_expression(expression: str) -> str:
    """替换因子表达式"""

    while True:
        origin_expression = expression
        for key, value in FIELD_MAP.items():
            expression = expression.replace(key, value)
        if expression == origin_expression:
            break
    return expression


def evaluate_timeseries_factor(
    symbols: list[str],
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    reb_frequency: str,
    ret_frequency: str,
    parallel: bool = False,
) -> dict:
    """
    按照 interval_days 分段回测，计算 Sharpe 比率。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_month: 回测开始日期，例如 "202301"
        end_month: 回测结束日期，例如 "202312"
        reb_frequency: 调仓频率，例如 "5m"
        ret_frequency: 回测预测收益率的频率，例如 "30m"
        frequency: 时间频率，例如 "5m"

    """

    logger.info(f"Testing performance of expression: {expression},reason: {reason}")
    logger.info(
        f"Start month: {start_month}, End month: {end_month}, frequency: {frequency}, ret_frequency: {ret_frequency}"
    )
    logger.info(f"Backtesting symbols: {symbols}")

    start_ts = time.perf_counter()

    origin_expression = expression

    ret_msg = ""
    expression = replace_expression(expression)
    logger.info(f"replace_expression: {expression}")
    parse_result = parse_expression(expression)
    expression = parse_result["parse_expression"]
    if expression == "":
        logger.error(f"parse_expression failed. error:{parse_result['error']}")
        return {"error": parse_result["error"]}
    input_columns = parse_result["input_columns"]
    stable = is_stable(expression, input_columns)
    if not stable:
        logger.warning(f"Expression {expression} is not stable, skip.")
        return {"error": "Expression is not stable"}
    if expression != origin_expression:
        ret_msg += f"parse_expression: {expression} do not match origin expression: {origin_expression}."
    # 大模型生成的因子有很多都不完整但能够解析计算，先将因子表达式统一成完整的表达式
    logger.info(f"parse_expression: {expression}, input_columns: {input_columns}")

    is_normalized = expression.startswith(config.normalize_function)
    if config.auto_normalize and not is_normalized:
        expression = (
            f"{config.normalize_function}({expression},{config.normalize_window})"
        )
        is_normalized = True

    time.sleep(random.uniform(0, 5.0))  # 模拟处理延迟

    random_timestamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S") + str(
        random.randint(100000000, 999999999)
    )
    base_output_dir = config.outputdir + "/feature_bt_ts/" + random_timestamp
    os.makedirs(base_output_dir, exist_ok=True)
    # 拷贝配置文件和脚本到输出目录
    shutil.copy2(config.repositorydir + "/config.py", base_output_dir + "/config.py")
    shutil.copy2(
        config.repositorydir + "/feature_bt_ts.py",
        base_output_dir + "/feature_bt_ts.py",
    )

    result = evaluate_factor_symbols(
        symbols=symbols,
        expression=expression,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        reb_frequency=reb_frequency,
        parallel=parallel,
        output_dir=base_output_dir,
        input_columns=input_columns,
    )

    signals_df = pd.DataFrame(result["signals"])
    closes_df = pd.DataFrame(result["closes"])

    fee = 0
    res = draw_curve(
        df_close=closes_df,
        sig=signals_df,
        fee=fee,
        if_draw=config.draw,
        plot_path=f"{base_output_dir}/pnl_curve_all.png",  # 保存所有品种的图表
        factor_name=expression,
    )
    # draw_seg_return(
    #     df_close=closes_df,
    #     sig=signals_df,
    #     plot_path=f"{base_output_dir}/seg_return_all.png",  # 保存所有品种的分组收益图
    #     factor_name=expression,
    # )
    metric = res["metrics"]

    metric["args"] = {
        "symbols": symbols,
        "start_month": start_month,
        "end_month": end_month,
        "expression": expression,
        "origin_expression": origin_expression,
        "reason": reason,
        "frequency": frequency,
        "ret_frequency": ret_frequency,
    }

    metric = serialize_for_json(metric, decimals=4)
    # 计算详细的策略指标
    for key, value in metric.items():
        if isinstance(value, (float)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    # 保存到 JSON 文件
    with open(f"{base_output_dir}/grid_search_results.json", "w") as f:
        json.dump(metric, f, indent=4, ensure_ascii=False)
    # pnl = res["pnl"]
    # pnl.to_csv(f"{base_output_dir}/pnl.csv", index=True, encoding="utf-8")
    # signals_df.to_csv(f"{base_output_dir}/signals.csv", index=True, encoding="utf-8")
    # closes_df.to_csv(f"{base_output_dir}/closes.csv", index=True, encoding="utf-8")

    elapsed = time.perf_counter() - start_ts
    logger.info(f"Evaluation completed in {elapsed:.2f} seconds.")

    return metric


if __name__ == "__main__":

    # re_evaluate_saved_factors()
    # remove_non_stable_factors()

    save_factors(
        high_value_file=config.saved_factors,
        all_file=config.all_factors,
        clean_file=True,
    )

    # evaluate_timeseries_factor(
    #     symbols=config.symbols,
    #     expression=config.expression,
    #     reason=config.reason,
    #     reb_frequency=config.reb_frequency,
    #     ret_frequency=config.ret_frequency,
    #     start_month=config.factor_start_month,
    #     end_month=config.factor_end_month,
    #     frequency=config.frequency,
    #     parallel=False,
    # )
