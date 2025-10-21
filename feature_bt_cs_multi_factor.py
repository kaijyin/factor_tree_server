from math import isnan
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
import multiprocessing as mp
import scipy.stats

import factor_tree_py as ft

from load_data.trades_field_loader import get_trade_field_by_month
from util.factor_helper import parse_expression
from util.evaluate import PortfolioMetrics
from util.helper import get_month_range, serialize_for_json
import config

logger = logging.getLogger(__name__)


def evaluate_multi_factor_for_interval(
    symbols: list[str],
    expressions: list[str],
    weights: list[float],
    month: str,
    ret_frequency: str,
    frequency: str,
) -> dict:
    """
    对多个因子进行加权组合回测（升级版 - 直接截面传入）

    注意：
    - 每个因子表达式会自动套上 cs_zscore() 进行截面标准化
    - 使用 FactorTree(stock_count) 批量计算所有symbol的因子值
    - 最后按权重加权求和得到组合因子

    Args:
        symbols: 交易对列表
        expressions: 因子表达式列表（会自动添加cs_zscore标准化）
        weights: 因子权重列表，需要与 expressions 长度一致
        month: 月份
        ret_frequency: 收益频率
        frequency: 数据频率

    Returns:
        包含 IC、收益等指标的字典
    """
    if len(expressions) != len(weights):
        raise ValueError(
            f"expressions 和 weights 长度不一致: {len(expressions)} vs {len(weights)}"
        )

    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # 1. 解析所有因子表达式，自动添加截面标准化，并收集所需的列
    all_input_columns = set(["close"])
    parsed_expressions = []
    input_columns_per_factor = []  # 每个因子需要的输入列

    for expr in expressions:
        # 在表达式外套一层 cs_zscore() 进行截面标准化
        expr_with_zscore = f"cs_zscore({expr})"

        parse_result = parse_expression(expr_with_zscore)
        if parse_result["parse_expression"] == "":
            raise ValueError(
                f"解析因子表达式失败: {expr_with_zscore}, error: {parse_result['error']}"
            )
        parsed_expressions.append(parse_result["parse_expression"])
        input_columns_per_factor.append(parse_result["input_columns"])
        all_input_columns.update(parse_result["input_columns"])

    all_input_columns = list(all_input_columns)

    # 2. 为每个 symbol 加载数据
    data_frames = {}
    for symbol in symbols:
        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=month,
            end_month=month,
            frequency=frequency,
            columns=all_input_columns,
        )
        df["return"] = df["close"].shift(-ret_step) / df["close"] - 1
        df.fillna(0, inplace=True)
        data_frames[symbol] = df

    # 3. 将data_frames转化为每一个列单独一个numpy二维数组，shape为 (T, N)
    # T = 时间点数，N = symbol数
    data = {}
    symbols_list = list(data_frames.keys())
    all_columns_with_return = all_input_columns + ["return"]

    for column in all_columns_with_return:
        col_arrays = [
            data_frames[symbol][column].values.astype(np.float64)
            for symbol in symbols_list
        ]
        # 按列堆叠，shape: (T, N)
        data[column] = np.stack(col_arrays, axis=1)

    # 4. 为每个因子创建一个 FactorTree(stock_count)
    stock_count = len(symbols_list)
    factor_trees = []

    for expr in parsed_expressions:
        factor_tree = ft.FactorTree(stock_count)
        factor_tree.create_tree(expr)
        factor_trees.append(factor_tree)

    # 5. 逐时刻计算每个因子的值
    time_length = len(data_frames[symbols_list[0]].index)
    index = data_frames[symbols_list[0]].index
    num_factors = len(expressions)

    # factor_matrices[factor_idx] = 二维数组 (T, N)
    factor_matrices = [np.zeros((time_length, stock_count)) for _ in range(num_factors)]

    logger.info(
        f"开始计算 {len(expressions)} 个因子在 {month} 的因子值，共 {time_length} 个时刻（升级版-直接截面传入）"
    )

    for t in range(time_length):
        # 对每个因子分别计算
        for factor_idx in range(num_factors):
            # 提取当前时刻所有symbol的数据，shape: (N,) for each column
            # 只提取该因子需要的列
            current_data = {
                col: data[col][t, :] for col in input_columns_per_factor[factor_idx]
            }

            # 一次性计算所有symbol的因子值，返回 shape: (N,)
            factor_values = factor_trees[factor_idx].update(current_data)
            factor_matrices[factor_idx][t, :] = factor_values

    # 6. 对每个时刻的因子进行加权求和（因子已通过cs_zscore自动标准化）
    combined_factor_matrix = np.zeros_like(factor_matrices[0])  # (T, N)

    logger.info(f"开始对因子进行加权组合（因子已通过cs_zscore标准化）")

    for t in range(combined_factor_matrix.shape[0]):
        weighted_sum = np.zeros(stock_count)
        for factor_idx in range(num_factors):
            # 提取当前时刻的因子值（已经过cs_zscore标准化）
            factor_values_at_t = factor_matrices[factor_idx][t, :]
            # 直接加权（不需要再手动标准化）
            weighted_sum += weights[factor_idx] * factor_values_at_t

        combined_factor_matrix[t, :] = weighted_sum

    # 7. 获取收益矩阵（已经在data中）
    return_matrix = data["return"]  # shape: (T, N)

    # 8. 计算 IC 值
    rankic_values = []
    ic_values = []

    for t in range(combined_factor_matrix.shape[0]):
        factor_row = combined_factor_matrix[t]
        return_row = return_matrix[t]

        # 过滤掉 NaN 值
        valid_mask = ~(np.isnan(factor_row) | np.isnan(return_row))
        if valid_mask.sum() < 100:
            rank_ic = np.nan
            ic = np.nan
        else:
            valid_factor = factor_row[valid_mask]
            valid_return = return_row[valid_mask]
            if np.std(valid_factor) < 1e-8 or np.std(valid_return) < 1e-8:
                rank_ic = np.nan
                ic = np.nan
            else:
                rank_ic = scipy.stats.spearmanr(valid_factor, valid_return)[0]
                ic = np.corrcoef(valid_factor, valid_return)[0, 1]
        rankic_values.append(rank_ic)
        ic_values.append(ic)

    rankic_series = pd.Series(rankic_values, index=index)
    ic_series = pd.Series(ic_values, index=index)

    # 9. 计算多空收益
    long_short_returns = []
    long_top_returns = []
    short_bottom_returns = []
    n_top = 20
    n_bottom = 20
    fee = 0.001

    for t in range(combined_factor_matrix.shape[0]):
        factor_row = combined_factor_matrix[t]
        return_row = return_matrix[t]

        if np.all(np.isnan(factor_row)) or np.all(np.isnan(return_row)):
            long_short_returns.append(np.nan)
            long_top_returns.append(np.nan)
            short_bottom_returns.append(np.nan)
            continue

        sorted_idx = np.argsort(factor_row)
        top_idx = sorted_idx[-n_top:]
        bottom_idx = sorted_idx[:n_bottom]

        long_returns = return_row[top_idx]
        short_returns = return_row[bottom_idx]

        long_mean = np.nanmean(long_returns) if len(long_returns) > 0 else 0.0
        short_mean = np.nanmean(short_returns) if len(short_returns) > 0 else 0.0

        long_mean_per_period = (long_mean - fee) / ret_step
        short_mean_per_period = (short_mean - fee) / ret_step

        long_return = long_mean_per_period
        short_return = -short_mean_per_period
        long_short_return = (long_return + short_return) / 2

        long_top_returns.append(long_return)
        short_bottom_returns.append(short_return)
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


def evaluate_multi_factor_parallel(
    symbols: list[str],
    expressions: list[str],
    weights: list[float],
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    parallel: bool = False,
) -> dict:
    """
    按月份分段回测多因子组合
    """
    ic_values = []
    rankic_values = []
    long_short_returns = []
    long_top_returns = []
    short_bottom_returns = []
    months = get_month_range(start_month, end_month)

    if parallel:
        # 并行处理
        mp.set_start_method("spawn", force=True)
        worker_count = min(len(months), config.max_workers)
        with mp.Pool(processes=worker_count) as pool:
            async_results = []
            for month in months:
                async_result = pool.apply_async(
                    evaluate_multi_factor_for_interval,
                    kwds=dict(
                        symbols=symbols,
                        expressions=expressions,
                        weights=weights,
                        ret_frequency=ret_frequency,
                        frequency=frequency,
                        month=month,
                    ),
                )
                async_results.append((month, async_result))

            # 收集结果
            for month, async_result in async_results:
                try:
                    result = async_result.get()
                    ic_vals = result["ic_values"]
                    rankic_vals = result["rankic_values"]
                    long_short_rets = result["long_short_returns"]
                    long_top_rets = result["long_top_returns"]
                    short_bottom_rets = result["short_bottom_returns"]
                    logger.info(
                        f"多因子组合在{month}的IC值: {np.nanmean(ic_vals):.4f}, "
                        f"秩相关系数: {np.nanmean(rankic_vals):.4f}, "
                        f"多空收益: {np.nanmean(long_short_rets):.6f}"
                    )
                    ic_values.append(ic_vals)
                    rankic_values.append(rankic_vals)
                    long_short_returns.append(long_short_rets)
                    long_top_returns.append(long_top_rets)
                    short_bottom_returns.append(short_bottom_rets)
                except Exception as e:
                    logger.error(f"计算月份 {month} 失败: {e}")
                    import traceback

                    traceback.print_exc()
                    continue
    else:
        # 串行处理
        for month in months:
            try:
                result = evaluate_multi_factor_for_interval(
                    symbols=symbols,
                    expressions=expressions,
                    weights=weights,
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
                    f"多因子组合在{month}的IC值: {np.nanmean(ic_vals):.4f}, "
                    f"秩相关系数: {np.nanmean(rankic_vals):.4f}, "
                    f"多头收益: {np.nanmean(long_top_rets):.6f}, "
                    f"空头收益: {np.nanmean(short_bottom_rets):.6f}, "
                    f"多空收益: {np.nanmean(long_short_rets):.6f}"
                )
                ic_values.append(ic_vals)
                rankic_values.append(rankic_vals)
                long_short_returns.append(long_short_rets)
                long_top_returns.append(long_top_rets)
                short_bottom_returns.append(short_bottom_rets)
            except Exception as e:
                logger.error(f"计算月份 {month} 失败: {e}")
                import traceback

                traceback.print_exc()
                continue

    return {
        "ic_values": ic_values,
        "rankic_values": rankic_values,
        "long_short_returns": long_short_returns,
        "long_top_returns": long_top_returns,
        "short_bottom_returns": short_bottom_returns,
    }


def evaluate_multi_factor(
    symbols: list[str],
    expressions: list[str],
    weights: list[float],
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    force_bt: bool = False,
    parallel: bool = False,
    if_draw: bool = False,
) -> dict:
    """
    多因子组合回测主函数

    核心逻辑：
    1. 每个因子自动添加 cs_zscore() 进行截面标准化
    2. 使用 FactorTree(stock_count) 批量计算因子值
    3. 按权重加权求和得到组合因子评分
    4. 基于组合评分计算 IC、收益等指标

    Args:
        symbols: 交易对列表
        expressions: 因子表达式列表（会自动添加cs_zscore标准化）
        weights: 因子权重列表（会自动归一化）
        reason: 回测原因/说明
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        force_bt: 是否强制回测
        parallel: 是否并行处理
        if_draw: 是否绘图

    Returns:
        包含回测指标的字典
    """
    start_ts = time.perf_counter()

    # 验证输入
    if len(expressions) != len(weights):
        raise ValueError(
            f"因子数量与权重数量不一致: {len(expressions)} vs {len(weights)}"
        )

    # 归一化权重
    weights = np.array(weights)
    weights = weights / np.sum(np.abs(weights))

    logger.info(f"\n{'='*80}")
    logger.info(f"开始多因子组合回测")
    logger.info(f"因子数量: {len(expressions)}")
    logger.info(f"因子权重: {weights.tolist()}")
    for i, (expr, w) in enumerate(zip(expressions, weights)):
        logger.info(f"  因子 {i+1}: {expr[:80]}... (权重: {w:.4f})")
    logger.info(f"回测原因: {reason}")
    logger.info(f"{'='*80}\n")

    # 创建输出目录
    random_timestamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S") + str(
        random.randint(100000000, 999999999)
    )
    base_output_dir = os.path.join(
        config.outputdir, "feature_bt_cs_multi", random_timestamp
    )
    os.makedirs(base_output_dir, exist_ok=True)

    # 拷贝配置文件和脚本到输出目录
    shutil.copy2(
        os.path.join(config.repositorydir, "config.py"),
        os.path.join(base_output_dir, "config.py"),
    )
    shutil.copy2(
        os.path.join(config.repositorydir, "feature_bt_cs_multi_factor.py"),
        os.path.join(base_output_dir, "feature_bt_cs_multi_factor.py"),
    )

    # 调用并行/串行处理函数
    result = evaluate_multi_factor_parallel(
        symbols=symbols,
        expressions=expressions,
        weights=weights.tolist(),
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

    # 计算 IC 指标
    ic_nan_ratio = np.isnan(ic_values).sum() / len(ic_values)
    if ic_nan_ratio > 0.5:
        ic = np.nan
        ic_std = np.nan
        ic_ir = np.nan
    else:
        ic = np.nanmean(ic_values)
        ic_std = np.nanstd(ic_values)
        ic_ir = ic / ic_std if ic_std > 1e-8 else np.nan

    # 计算 Rank IC 指标
    rankic_nan_ratio = np.isnan(rankic_values).sum() / len(rankic_values)
    if rankic_nan_ratio > 0.5:
        rankic = np.nan
        rankic_std = np.nan
        rankir = np.nan
    else:
        rankic = np.nanmean(rankic_values)
        rankic_std = np.nanstd(rankic_values)
        rankir = rankic / rankic_std if rankic_std > 1e-8 else np.nan

    # 计算组合指标
    portfolio_metrics = PortfolioMetrics(
        sig=pd.DataFrame(long_short_returns),
        pnl=pd.DataFrame(long_short_returns),
    )
    portfolio_metrics.calculate_pnl_metrics()

    annual_return = portfolio_metrics.metrics["Annualized Return"]
    sharpe_ratio = portfolio_metrics.metrics["Sharpe Ratio"]
    sortino_ratio = portfolio_metrics.metrics["Sortino Ratio"]
    max_drawdown = portfolio_metrics.metrics["Max Drawdown"]
    max_drawdown_duration = portfolio_metrics.metrics["Max Drawdown Days"]
    calmar_ratio = portfolio_metrics.metrics["Calmar Ratio"]
    return_std = portfolio_metrics.metrics["Std"]
    return_skew = portfolio_metrics.metrics["Skew"]
    return_kurt = portfolio_metrics.metrics["Kurt"]

    # 收益指标
    long_short_mean = np.nanmean(long_short_returns)
    long_top_mean = np.nanmean(long_top_returns)
    short_bottom_mean = np.nanmean(short_bottom_returns)
    long_short_std = np.nanstd(long_short_returns)

    elapse = time.perf_counter() - start_ts
    logger.info(f"\n{'='*80}")
    logger.info(f"回测完成，耗时: {elapse:.2f} 秒")
    logger.info(f"IC: {ic:.4f}, IC IR: {ic_ir:.4f}")
    logger.info(f"Rank IC: {rankic:.4f}, Rank IC IR: {rankir:.4f}")
    logger.info(f"Sharpe: {sharpe_ratio:.4f}, Annual Return: {annual_return:.4f}")
    logger.info(f"Max Drawdown: {max_drawdown:.4f}, Calmar: {calmar_ratio:.4f}")
    logger.info(f"{'='*80}\n")

    # 绘图
    if if_draw:
        from feature_bt_cs import plot_comprehensive_analysis

        # 构造组合因子的表达式字符串
        # 表达式已自动添加cs_zscore，直接显示加权组合
        combined_expr = " + ".join(
            [
                f"{w:.3f}*cs_zscore({expr[:25]}...)"
                for expr, w in zip(expressions, weights)
            ]
        )

        plot_comprehensive_analysis(
            ic_values=ic_values,
            rankic_values=rankic_values,
            long_short_returns=long_short_returns,
            long_top_returns=long_top_returns,
            short_bottom_returns=short_bottom_returns,
            ic=ic,
            ic_std=ic_std,
            ic_ir=ic_ir,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown=max_drawdown,
            max_drawdown_duration=max_drawdown_duration,
            calmar_ratio=calmar_ratio,
            annual_return=annual_return,
            long_short_mean=long_short_mean,
            return_std=return_std,
            return_skew=return_skew,
            return_kurt=return_kurt,
            origin_expression=f"Multi-Factor: {combined_expr}",
            ret_frequency=ret_frequency,
            frequency=frequency,
            output_dir=base_output_dir,
            start_month=start_month,
            end_month=end_month,
        )

    # 构建返回结果
    metric = {
        # IC相关指标
        "ic": ic,
        "ic_std": ic_std,
        "icir": ic_ir,
        "rankic": rankic,
        "rankic_std": rankic_std,
        "rankicir": rankir,
        # 收益指标
        "long_short_mean": long_short_mean,
        "long_top_mean": long_top_mean,
        "short_bottom_mean": short_bottom_mean,
        "long_short_std": long_short_std,
        # 风险与收益指标
        "annual_return": annual_return,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration": max_drawdown_duration,
        "calmar_ratio": calmar_ratio,
        # 统计特征
        "return_std": return_std,
        "return_skew": return_skew,
        "return_kurt": return_kurt,
        # 时间范围
        "begin_dt": ic_values.index.min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_dt": ic_values.index.max().strftime("%Y-%m-%d %H:%M:%S"),
        # 参数
        "args": {
            "symbol_num": len(symbols),
            "expressions": expressions,
            "weights": weights.tolist(),
            "reason": reason,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "ret_frequency": ret_frequency,
        },
    }

    # 序列化并保存结果
    metric = serialize_for_json(metric, decimals=6)

    # 保存到 JSON 文件
    with open(
        os.path.join(base_output_dir, "metrics.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metric, f, indent=4, ensure_ascii=False)

    logger.info(f"结果已保存到 {base_output_dir}")

    return metric


if __name__ == "__main__":
    # 示例：组合两个因子进行回测

    # 方案1：等权组合
    expressions = [
        # "minus(ts_mean(@large_cnt, 30) / ts_mean(@small_cnt, 30))",
        # "minus(@large_cnt_rt_5)",
        "ts_rsi(@close, 60) * ts_mean(@amt_imb, 30)",
        "minus(ts_rank(subtract(@close,ts_min(@low,5)),240))",
    ]
    weights = [0.5, 0.5]

    # 方案2：自定义权重
    # expressions = [
    #     "ts_corr(@close, @volume, 60)",
    #     "ts_mean(@amt_imb, 30)",
    #     "ts_ret(@close, 120)",
    # ]
    # weights = [0.4, 0.4, 0.2]

    result = evaluate_multi_factor(
        symbols=config.cs_symbols_240501_full,
        expressions=expressions,
        weights=weights,
        reason="test",
        start_month=config.start_month,
        end_month=config.end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
        force_bt=True,
        parallel=True,
        if_draw=True,
    )

    if "error" in result:
        logger.error(f"回测失败: {result['error']}")
        exit(1)

    logger.info(f"回测成功!")
    logger.info(f"IC: {result['ic']:.4f}, Sharpe: {result['sharpe_ratio']:.4f}")
