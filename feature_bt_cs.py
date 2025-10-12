import numpy as np
import pandas as pd
import logging
import time
import os
import json
import shutil
import random
import re
import datetime as dt
from concurrent.futures import ProcessPoolExecutor, as_completed

import factor_tree_py as ft

from load_data.trades_field_loader import get_trade_field_by_month
from util.factor_helper import parse_expression, is_stable
from util.helper import get_month_range, serialize_for_json
from util.math import calculate_seg_return
import config

logger = logging.getLogger(__name__)


def save_factors(
    high_value_file: str = None, all_file: str = None, clean_file: bool = False
):
    """
    读取所有保存的因子回测结果，筛选出优秀的因子并保存到CSV文件
    """
    # 获取feature_bt_cs目录
    feature_bt_cs_dir = os.path.join(config.outputdir, "feature_bt_cs")

    if not os.path.exists(feature_bt_cs_dir):
        logger.warning(f"Directory {feature_bt_cs_dir} does not exist")
        return

    all_factors = []
    high_value_factors = []

    def filter_func(factor_data: dict) -> bool:
        try:
            ic = factor_data.get("ic", 0)
            long_short_mean = factor_data.get("long_short_mean", 0)
            # return abs(ic) > 0.01 and abs(long_short_mean) > 0.001
            # 方向相反的因子不要
            if ic * long_short_mean < 0:
                return False
            # ic计算不合理的因子不要
            if ic == 0:
                return False
            return abs(long_short_mean) > 0.001
        except Exception as e:
            logger.error(f"Error in filter_func: {e}")
            return False

    # 遍历所有数字命名的文件夹
    for folder_name in os.listdir(feature_bt_cs_dir):
        folder_path = os.path.join(feature_bt_cs_dir, folder_name)
        # 检查是否为目录且文件夹名全为数字
        if os.path.isdir(folder_path) and re.match(r"^\d+$", folder_name):
            json_file = os.path.join(folder_path, "metrics.json")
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
    # 按IC绝对值降序排序
    # df["abs_ic"] = df["ic"].abs()
    # df = df.sort_values("abs_ic", ascending=False)
    # df = df.drop("abs_ic", axis=1)

    # df_high_value["abs_ic"] = df_high_value["ic"].abs()
    # df_high_value = df_high_value.sort_values("abs_ic", ascending=False)
    # df_high_value = df_high_value.drop("abs_ic", axis=1)
    df["abs_return"] = df["long_short_mean"].abs()
    df = df.sort_values("abs_return", ascending=False)
    df = df.drop("abs_return", axis=1)

    df_high_value["abs_return"] = df_high_value["long_short_mean"].abs()
    df_high_value = df_high_value.sort_values("abs_return", ascending=False)
    df_high_value = df_high_value.drop("abs_return", axis=1)
    columns = [
        "ic",
        "ir",
        "long_short_mean",
        "ic_std",
        "ret_frequency",
        "frequency",
        "expression",
        "reason",
        "origin_expression",
        "symbols",
        "begin_dt",
        "end_dt",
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
        for folder_name in os.listdir(feature_bt_cs_dir):
            folder_path = os.path.join(feature_bt_cs_dir, folder_name)
            if os.path.isdir(folder_path) and re.match(r"^\d+$", folder_name):
                shutil.rmtree(folder_path)
                logger.info(f"Deleted folder {folder_path}")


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

# TODO:修复输入界面数据计算不了的bug,rsi(@close,60)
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
        df["return"] = df["close"].shift(-ret_step) / df["close"] - 1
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

    # 计算IC值，返回pd.Series，index为时间戳
    rankic_values = []
    ic_values = []
    index = data_frames[symbols[0]].index
    for t in range(factor_matrix.shape[0]):
        factor_row = factor_matrix[t]
        return_row = return_matrix[t]
        if np.nanstd(return_row) == 0.0 or np.nanstd(factor_row) == 0.0:
            rank_ic = np.nan
            ic = np.nan
        else:
            import scipy

            rank_ic = scipy.stats.spearmanr(factor_row, return_row)[0]
            ic = np.corrcoef(factor_row, return_row)[0, 1]
        rankic_values.append(rank_ic)
        ic_values.append(ic)
    rankic_series = pd.Series(rankic_values, index=index)
    ic_series = pd.Series(ic_values, index=index)

    # 计算多空收益，返回pd.Series，index为时间戳
    long_short_returns = []
    long_top_returns = []
    short_bottom_returns = []
    # n_top = max(1, int(n_symbols * 0.1))
    # n_bottom = max(1, int(n_symbols * 0.1))
    n_top = 5
    n_bottom = 5
    fee = 0.0000
    for t in range(factor_matrix.shape[0]):
        factor_row = factor_matrix[t]
        return_row = return_matrix[t]
        # 排序，获取头部和尾部的索引
        if np.all(np.isnan(factor_row)) or np.all(np.isnan(return_row)):
            long_short_returns.append(np.nan)
            long_top_returns.append(np.nan)
            short_bottom_returns.append(np.nan)
            continue
        sorted_idx = np.argsort(factor_row)
        top_idx = sorted_idx[-n_top:]
        bottom_idx = sorted_idx[:n_bottom]
        # 取对应的收益
        long_returns = return_row[top_idx]
        short_returns = return_row[bottom_idx]
        # 等权平均
        long_mean = np.nanmean(long_returns) if len(long_returns) > 0 else 0.0
        short_mean = np.nanmean(short_returns) if len(short_returns) > 0 else 0.0
        # 扣除手续费，假设多头和空头各自开仓和平仓各收一次手续费
        long_short_return = long_mean - short_mean - 2 * fee
        long_top_returns.append(long_mean - 2 * fee)
        short_bottom_returns.append(-short_mean - 2 * fee)
        long_short_returns.append(long_short_return)
    long_short_series = pd.Series(long_short_returns, index=index)
    long_top_series = pd.Series(long_top_returns, index=index)
    short_bottom_series = pd.Series(short_bottom_returns, index=index)

    return {
        "rankic_values": rankic_series,
        "ic_values": ic_series,
        "long_short_returns": long_short_series,
        "long_top_returns": long_top_series,
        "short_bottom_returns": short_bottom_series,
    }


def evaluate_cs_factor_parallel(
    symbols: list[str],
    expression: str,
    input_columns: list[str],
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    parallel: bool = False,
) -> dict:
    """
    按照月份分段回测，支持并行和串行两种模式
    """
    ic_values = []
    rankic_values = []
    long_short_returns = []
    long_top_returns = []
    short_bottom_returns = []
    months = get_month_range(start_month, end_month)

    if parallel:
        # 并行处理
        with ProcessPoolExecutor(
            max_workers=min(len(months), config.max_workers)
        ) as executor:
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
                    rankic_vals = result["rankic_values"]
                    long_short_rets = result["long_short_returns"]
                    long_top_rets = result["long_top_returns"]
                    short_bottom_rets = result["short_bottom_returns"]
                    logger.info(
                        f"计算因子{expression}在{month}的IC值: {np.nanmean(ic_vals)}, 秩相关系数: {np.nanmean(rankic_vals)}, 多空收益: {np.nanmean(long_short_rets)}"
                    )
                    ic_values.append(ic_vals)
                    rankic_values.append(rankic_vals)
                    long_short_returns.append(long_short_rets)
                    long_top_returns.append(long_top_rets)
                    short_bottom_returns.append(short_bottom_rets)
                except Exception as e:
                    msg = f"Error in calculating metrics for month {month}: {e}"
                    logger.error(f"{msg}")
                    continue
    else:
        # 串行处理
        for month in months:
            try:
                result = evaluate_cs_factor_for_interval(
                    symbols=symbols,
                    expression=expression,
                    input_columns=input_columns,
                    ret_frequency=ret_frequency,
                    frequency=frequency,
                    month=month,
                )
                ic_vals = result["ic_values"]
                rankic_vals = result["rankic_values"]
                long_short_rets = result["long_short_returns"]
                long_top_rets = result["long_top_returns"]
                short_bottom_rets = result["short_bottom_returns"]
                logger.info(
                    f"计算因子{expression}在{month}的IC值: {np.nanmean(ic_vals)}, 秩相关系数: {np.nanmean(rankic_vals)}, 多头收益: {np.nanmean(long_top_rets)}, 空头收益: {np.nanmean(short_bottom_rets)}, 多空收益: {np.nanmean(long_short_rets)}"
                )
                ic_values.append(ic_vals)
                rankic_values.append(rankic_vals)
                long_short_returns.append(long_short_rets)
                long_top_returns.append(long_top_rets)
                short_bottom_returns.append(short_bottom_rets)
            except Exception as e:
                msg = f"Error in calculating metrics for month {month}: {e}"
                logger.error(f"{msg}")
                continue

    return {
        "ic_values": ic_values,
        "rankic_values": rankic_values,
        "long_short_returns": long_short_returns,
        "long_top_returns": long_top_returns,
        "short_bottom_returns": short_bottom_returns,
    }


def evaluate_cs_factor(
    symbols: list[str],
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    force_bt: bool = False,
    parallel: bool = False,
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
        try:
            df = pd.read_csv(config.feature_file_path)
            if not df[df["expression"] == expression].empty:
                logger.info(f"Expression {expression} already backtested. Skipping.")
                return {"error": "Expression already backtested"}
        except FileNotFoundError:
            logger.info("Feature file not found, proceeding with backtest.")

    origin_expression = expression
    if config.auto_normalize:
        expression = f"cs_zscore({expression})"

    parse_result = parse_expression(expression)
    expression = parse_result["parse_expression"]
    if expression == "":
        logger.error(f"parse_expression failed. error:{parse_result['error']}")
        return {"error": parse_result["error"]}
    input_columns = parse_result["input_columns"]

    # 创建输出目录
    random_timestamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S") + str(
        random.randint(100000000, 999999999)
    )
    base_output_dir = os.path.join(config.outputdir, "feature_bt_cs", random_timestamp)
    os.makedirs(base_output_dir, exist_ok=True)

    # 拷贝配置文件和脚本到输出目录
    shutil.copy2(
        os.path.join(config.repositorydir, "config.py"),
        os.path.join(base_output_dir, "config.py"),
    )
    shutil.copy2(
        os.path.join(config.repositorydir, "feature_bt_cs.py"),
        os.path.join(base_output_dir, "feature_bt_cs.py"),
    )

    # 调用并行处理函数
    result = evaluate_cs_factor_parallel(
        symbols=symbols,
        expression=expression,
        input_columns=input_columns,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        parallel=parallel,
    )

    ic_values = result["ic_values"]
    long_top_returns = result["long_top_returns"]
    short_bottom_returns = result["short_bottom_returns"]
    long_short_returns = result["long_short_returns"]
    rankic_values = result["rankic_values"]
    ic_values = pd.concat(ic_values).sort_index()
    long_top_returns = pd.concat(long_top_returns).sort_index()
    short_bottom_returns = pd.concat(short_bottom_returns).sort_index()
    long_short_returns = pd.concat(long_short_returns).sort_index()
    rankic_values = pd.concat(rankic_values).sort_index()

    ic_mean = np.nanmean(ic_values)
    ic_std = np.nanstd(ic_values)
    ir = ic_mean / ic_std
    rankic_mean = np.nanmean(rankic_values)
    rankic_std = np.nanstd(rankic_values)
    rankir = rankic_mean / rankic_std
    long_short_mean = np.nanmean(long_short_returns)
    long_top_mean = np.nanmean(long_top_returns)
    short_bottom_mean = np.nanmean(short_bottom_returns)

    elapse = time.perf_counter() - start_ts
    logger.info(
        f"Total time taken for backtest cs factor {expression}: {elapse:.2f} seconds"
    )

    # 绘制图表
    import matplotlib.pyplot as plt

    # 计算多空收益的累计净值曲线
    pnl = long_short_returns.cumsum()
    plt.figure(figsize=(10, 5))
    plt.plot(pnl.index, pnl.values, label="Long-Short PnL")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.title(f"Long-Short PnL Curve for {expression}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, "long_short_pnl_curve.png"))
    plt.close()

    long_top_pnl = long_top_returns.cumsum()

    # 画出多头收益曲线
    plt.figure(figsize=(10, 5))
    plt.plot(long_top_pnl.index, long_top_pnl.values, label="Long Top Returns")
    plt.xlabel("Date")
    plt.ylabel("Long Top Returns")
    plt.title(f"Long Top Returns Curve for {expression}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, "long_top_returns_curve.png"))
    plt.close()

    short_bottom_pnl = short_bottom_returns.cumsum()
    # 画出空头收益曲线
    plt.figure(figsize=(10, 5))
    plt.plot(
        short_bottom_pnl.index,
        short_bottom_pnl.values,
        label="Short Bottom Returns",
    )
    plt.xlabel("Date")
    plt.ylabel("Short Bottom Returns")
    plt.title(f"Short Bottom Returns Curve for {expression}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, "short_bottom_returns_curve.png"))
    plt.close()

    # # 画出ic随着时间变化的图，rolling 1个月的平均来平滑
    ic_series = ic_values.sort_index()
    real_window = int(1440 * 7 / int(frequency.replace("m", "")))
    ic_rolling = ic_series.rolling(window=real_window, min_periods=real_window).mean()
    plt.figure(figsize=(10, 5))
    plt.plot(ic_rolling.index, ic_rolling.values, label="IC (1M Rolling Mean)")
    plt.xlabel("Date")
    plt.ylabel("IC Value")
    plt.title(f"IC Over Time (Rolling Mean) for {expression}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, "ic_rolling_curve.png"))
    plt.close()

    # 构建返回结果
    metric = {
        "ic": ic_mean,
        "ir": ir,
        "long_short_mean": long_short_mean,
        "ic_std": ic_std,
        "rankic_mean": rankic_mean,
        "rankir": rankir,
        "long_top_mean": long_top_mean,
        "short_bottom_mean": short_bottom_mean,
        "begin_dt": ic_values.index.min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_dt": ic_values.index.max().strftime("%Y-%m-%d %H:%M:%S"),
        "args": {
            "symbols": symbols,
            "expression": expression,
            "origin_expression": origin_expression,
            "reason": reason,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "ret_frequency": ret_frequency,
        },
    }

    # 序列化并保存结果
    metric = serialize_for_json(metric, decimals=4)

    # 打印详细指标
    for key, value in metric.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # 保存到 JSON 文件
    with open(
        os.path.join(base_output_dir, "metrics.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metric, f, indent=4, ensure_ascii=False)

    logger.info(f"Results saved to {base_output_dir}")

    return metric


if __name__ == "__main__":

    # save_factors(
    #     high_value_file=config.saved_factors_cs,
    #     all_file=config.all_factors_cs,
    #     clean_file=False,
    # )

    result = evaluate_cs_factor(
        symbols=config.cs_symbols_240501_full,
        expression=config.expression,
        reason=config.reason,
        start_month=config.factor_start_month,
        end_month=config.factor_end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
        force_bt=True,
        parallel=True,  # 默认使用并行处理
    )
    if "error" in result:
        logger.error(f"测试结果: {result['error']}")
        exit(1)
    logger.info(f"测试结果: {result}")
