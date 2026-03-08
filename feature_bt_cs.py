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
from concurrent.futures import ProcessPoolExecutor

import factor_tree_py as ft

from load_data.trades_field_loader import (
    get_trade_field_by_month,
    filter_symbols_by_amount,
)
from util.factor_helper import parse_expression
from util.evaluate import PortfolioMetrics, CrossSectionEvaluator
from util.helper import (
    get_month_range,
    serialize_for_json,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)
import config

logger = logging.getLogger(__name__)


def compute_factor_vector_for_filter(args):
    """
    计算单个因子的截面rank标准化序列，用于filter_factors并行处理

    Args:
        args: tuple 包含 (idx, expression, months, fixed_symbols, frequency, total_count)

    Returns:
        tuple(idx, factor_vector) 或 None
    """

    (
        idx,
        expression,
        months,
        fixed_symbols,
        frequency,
        total_count,
    ) = args

    logger.info(f"处理因子 {idx + 1}/{total_count}")

    try:
        parse_result = parse_expression(expression)
        if not parse_result["parse_expression"]:
            return None

        expr_parsed = parse_result["parse_expression"]
        input_cols = parse_result["input_columns"]

        # 创建FactorTree并构建计算树
        ft_calc = ft.FactorTree(len(fixed_symbols))
        ft_calc.create_tree(expr_parsed)

        ranked_values = []
        for month in months:
            # 加载所有标的的数据
            month_data = {}
            for sym in fixed_symbols:
                try:
                    month_data[sym] = get_trade_field_by_month(
                        sym, month, month, frequency, input_cols, False
                    )
                except Exception:
                    pass

            if len(month_data.keys()) != len(fixed_symbols):
                raise ValueError("当月有标的缺失数据")
            # --- 只保留前一周的数据 ---
            date_index = month_data[fixed_symbols[0]].index
            if len(date_index) > 0:
                last_dt = date_index[-1]
                start_dt = last_dt - pd.Timedelta(days=2)
                if not isinstance(date_index, pd.DatetimeIndex):
                    date_index = pd.to_datetime(date_index)
                mask = date_index >= start_dt
                for sym in fixed_symbols:
                    month_data[sym] = month_data[sym].loc[mask]
            time_length = len(month_data[fixed_symbols[0]].index)

            all_fields_data = {}
            for field in input_cols:
                field_data = []
                for sym in fixed_symbols:
                    field_data.append(month_data[sym][field].values.astype(np.float64))
                all_fields_data[field] = np.stack(field_data, axis=1)  # (T, N)

            # 逐时刻计算因子值
            for t in range(time_length):
                current_data = {
                    field: all_fields_data[field][t, :] for field in input_cols
                }
                factor_values = ft_calc.update(current_data)
                mask = ~np.isnan(factor_values)
                ranks = np.full(len(factor_values), np.nan)
                if mask.sum() > 1:
                    ranks[mask] = pd.Series(factor_values[mask]).rank(pct=True).values
                ranked_values.append(ranks)

        if ranked_values:
            return (idx, np.concatenate([rv.flatten() for rv in ranked_values]))
        else:
            return None

    except Exception as e:
        logger.warning(f"因子{idx + 1}失败: {e}")
        return None


# 做初步筛选，把那些只是稍微改了表达式里的结构的因子删掉
def filter_factors(
    factor_file_path: str,
    corr_threshold: float = 0.8,
    rank_by: str = "sharpe_ratio",
    start_month: str = "202401",
    end_month: str = "202401",
    frequency: str = "30m",
    symbols_file_path: str = config.binance_symbols_file_path,
    delay_month: int = 1,
) -> pd.DataFrame:
    """
    根据因子间相关性筛选因子

    算法流程：
    1. 计算每个因子在指定时间段的截面因子值
    2. 对每个时间点的截面进行rank标准化（转为百分位数）
    3. 计算因子间的Pearson相关性（对于rank后的数据，Pearson等价于Spearman）
    4. 迭代删除高相关因子，保留rank_by指标更好的因子

    参数:
        factor_file_path: 因子文件路径（CSV格式，必须包含expression列和评估指标列）
        corr_threshold: 相关性阈值，高于此值的因子对会被处理
        rank_by: 用于排序的指标名称（如"sharpe_ratio"、"ic"、"rankic"等）
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        symbols_file_path: symbols文件路径
        delay_month: 上市延迟月数

    返回:
        pd.DataFrame: 筛选后的因子DataFrame
    """
    import hashlib
    import pickle

    logger.info("=" * 80)
    logger.info("开始因子相关性筛选")
    logger.info(f"因子文件: {factor_file_path}")
    logger.info(f"相关性阈值: {corr_threshold}")
    logger.info(f"排序指标: {rank_by}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info("=" * 80)

    # 1. 读取因子文件
    factors_df = pd.read_csv(factor_file_path)
    logger.info(f"成功读取 {len(factors_df)} 个因子")

    if "expression" not in factors_df.columns:
        raise ValueError("因子文件中缺少'expression'列")

    if rank_by not in factors_df.columns:
        raise ValueError(f"因子文件中缺少'{rank_by}'列")

    expressions = factors_df["expression"].tolist()
    logger.info(f"提取到 {len(expressions)} 个因子表达式")

    # 2. 生成缓存键
    cache_dir = os.path.join(config.cachedir, ".filter_factors")
    os.makedirs(cache_dir, exist_ok=True)

    cache_params = {
        "expressions": "_".join(sorted(expressions)),
        "start_month": start_month,
        "end_month": end_month,
        "frequency": frequency,
        "symbols_file_path": symbols_file_path,
        "delay_month": delay_month,
    }
    param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
    cache_key = hashlib.md5(param_str.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"corr_matrix_{cache_key}.pkl")

    # 3. 尝试从缓存加载相关性矩阵
    corr_matrix = None
    valid_indices = None

    if os.path.exists(cache_file):
        try:
            logger.info(f"从缓存加载相关性矩阵: {cache_file}")
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)

            # 验证缓存元数据
            if (
                cached_data.get("expressions") == expressions
                and cached_data.get("start_month") == start_month
                and cached_data.get("end_month") == end_month
                and cached_data.get("frequency") == frequency
            ):
                corr_matrix = cached_data["corr_matrix"]
                valid_indices = cached_data["valid_indices"]
                logger.info(f"缓存命中！相关性矩阵: {corr_matrix.shape}")
            else:
                logger.warning("缓存元数据不匹配，重新计算")
        except Exception as e:
            logger.warning(f"加载缓存失败: {e}，重新计算")

    # 4. 如果没有缓存，则计算因子值和相关性矩阵
    if corr_matrix is None:
        logger.info("开始计算因子值...")

        symbols_df = load_symbols_with_listing_date(symbols_file_path)
        fixed_symbols = get_symbols_listed_before_month(
            symbols_df, start_month, delay_month
        )

        logger.info(f"使用 {len(fixed_symbols)} 个标的")

        # 计算所有因子的截面rank标准化后的因子值
        months = get_month_range(start_month, end_month)
        valid_indices = []
        factor_vectors = []

        # 使用 ProcessPoolExecutor 进行并行
        factor_vectors = []
        valid_indices = []
        months_tuple = tuple(months)
        total_count = len(expressions)
        max_workers = getattr(config, "max_workers", None) or os.cpu_count() or 1
        max_workers = min(max_workers, total_count) if total_count > 0 else 1

        task_args = [
            (
                idx,
                expression,
                months_tuple,
                fixed_symbols,
                frequency,
                total_count,
            )
            for idx, expression in enumerate(expressions)
        ]

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(
                executor.map(
                    compute_factor_vector_for_filter,
                    task_args,
                )
            )

        for res in results:
            if res is not None:
                idx, factor_vector = res
                factor_vectors.append(factor_vector)
                valid_indices.append(idx)
        if not valid_indices:
            logger.error("没有有效的因子值")
            return pd.DataFrame()

        logger.info(f"有效因子数: {len(valid_indices)}/{len(expressions)}")

        # 5. 计算相关性矩阵
        logger.info("计算相关性矩阵...")

        # 确保所有向量长度一致
        lengths = [len(v) for v in factor_vectors]
        if len(set(lengths)) != 1:
            raise ValueError(f"所有因子向量长度需一致，但得到的长度为: {lengths}")
        factor_vectors_aligned = factor_vectors

        factor_matrix = pd.DataFrame(
            np.array(factor_vectors_aligned).T, columns=valid_indices
        )
        # 因子值已经过rank标准化，直接用Pearson计算相关性
        corr_matrix = factor_matrix.corr(method="pearson")
        logger.info(f"相关性矩阵: {corr_matrix.shape}")

        # 6. 保存缓存
        try:
            cache_data = {
                "corr_matrix": corr_matrix,
                "valid_indices": valid_indices,
                "expressions": expressions,
                "start_month": start_month,
                "end_month": end_month,
                "frequency": frequency,
                "created_at": pd.Timestamp.now().isoformat(),
            }
            logger.info(f"保存相关性矩阵到缓存: {cache_file}")
            with open(cache_file, "wb") as f:
                pickle.dump(cache_data, f, protocol=4)
            logger.info("缓存保存成功")
        except Exception as e:
            logger.warning(f"保存缓存失败: {e}")

    # 7. 迭代删除高相关因子
    logger.info("开始删除高相关因子...")

    remaining = valid_indices.copy()
    iteration = 0

    while True:
        iteration += 1
        current_corr = corr_matrix.loc[remaining, remaining].abs()
        np.fill_diagonal(current_corr.values, 0)

        max_corr = current_corr.max().max()
        if max_corr < corr_threshold:
            logger.info(f"完成！最大相关性 {max_corr:.4f} < {corr_threshold}")
            break

        # 找到最大相关性的因子对
        max_pos = current_corr.stack().idxmax()
        i, j = max_pos

        # 比较指标，删除较小的
        metric_i = factors_df.loc[i, rank_by]
        metric_j = factors_df.loc[j, rank_by]
        keep = None

        if pd.isna(metric_i) or (
            not pd.isna(metric_j) and abs(metric_i) < abs(metric_j)
        ):
            to_remove = i
            keep = j
        else:
            to_remove = j
            keep = i

        logger.info(
            f"轮{iteration}: 相关性={current_corr.loc[i, j]:.4f}，保留因子：{factors_df.loc[keep, 'expression']} {rank_by}={factors_df.loc[keep, rank_by]:.4f} 删除因子：{factors_df.loc[to_remove, 'expression']} {rank_by}={factors_df.loc[to_remove, rank_by]:.4f} "
        )
        remaining.remove(to_remove)

    # 8. 返回筛选结果
    filtered_df = factors_df.loc[remaining].reset_index(drop=True)
    # 删除IC小于0的因子
    filtered_df = filtered_df[
        (filtered_df["ic"] >= 0) & (filtered_df["rankic"] >= 0)
    ].reset_index(drop=True)

    logger.info("=" * 80)
    logger.info(f"筛选完成！{len(factors_df)} -> {len(filtered_df)} 个因子")
    logger.info("=" * 80)

    return filtered_df


def parse_frequency_to_minutes(frequency: str) -> int:
    """
    Parse frequency string to minutes.

    Args:
        frequency: Frequency string like "5m", "1h", "1d"

    Returns:
        Number of minutes
    """
    import re

    match = re.match(r"(\d+)([mhd])", frequency.lower())
    if not match:
        raise ValueError(f"Invalid frequency format: {frequency}")

    value = int(match.group(1))
    unit = match.group(2)

    if unit == "m":
        return value
    elif unit == "h":
        return value * 60
    elif unit == "d":
        return value * 24 * 60
    else:
        raise ValueError(f"Unsupported frequency unit: {unit}")


def plot_comprehensive_analysis(
    train_data: dict,
    metric: dict,
    test_data: dict = None,
    output_dir: str = "./",
    frequency: str = "30m",
    start_month: str = "",
    end_month: str = "",
) -> None:
    """
    Plot comprehensive analysis charts for factor backtesting.

    Args:
        train_data: 训练集数据字典，包含:
            - long_short_returns: pd.Series
            - seg_returns: pd.DataFrame (各分组收益，列为分组编号)
        metric: 完整的指标字典，包含:
            - icir, sharpe_ratio, annual_return 等训练集指标
            - seg_returns: list (各分组的平均收益)
            - test_set: dict (可选) 包含测试集指标
            - args: dict 包含参数信息（如 origin_expression, seg_num）
        test_data: 测试集数据字典（可选），包含:
            - long_short_returns: pd.Series
        output_dir: 输出目录
        frequency: 时间频率
        start_month: 开始月份（训练集）
        end_month: 结束月份（训练集）
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.gridspec import GridSpec

    # 提取训练集数据
    long_short_returns = train_data["long_short_returns"]
    seg_returns_df = train_data["seg_returns"]  # DataFrame with seg_num columns

    # 提取训练集指标
    ic_ir = metric["icir"]
    rankic = metric["rankic"]
    rankicir = metric["rankicir"]
    sharpe_ratio = metric["sharpe_ratio"]
    annual_return = metric["annual_return"]
    max_drawdown = metric["max_drawdown"]
    max_drawdown_duration = metric.get("max_drawdown_duration", 0)
    calmar_ratio = metric["calmar_ratio"]
    long_short_mean = metric["long_short_mean"]
    seg_mean_returns = metric["seg_returns"]  # List of mean returns for each segment
    turnover_rate = metric.get("turnover_rate", 0.0)

    # 提取测试集指标（如果有）
    test_metrics = metric.get("test_set", None)

    # 提取参数
    origin_expression = metric.get("args", {}).get("origin_expression", "")
    seg_num = metric.get("args", {}).get("seg_num", 10)

    # 判断是否有测试集
    has_test_set = test_data is not None and test_metrics is not None

    # 创建图表布局
    if has_test_set:
        # 有测试集：2x2布局
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
    else:
        # 无测试集：1x3布局
        fig = plt.figure(figsize=(24, 8))
        gs = GridSpec(1, 3, figure=fig, hspace=0.35, wspace=0.3)

    btc_returns = pd.Series(dtype=float)
    try:
        btc_df = get_trade_field_by_month(
            symbol="BTCUSDT",
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            columns=["close"],
            print_info=False,
        )
        # 直接计算单期收益率（每个 frequency 周期的实际收益）
        btc_df["return"] = btc_df["close"].shift(-1) / btc_df["close"] - 1
        btc_returns = btc_df["return"].fillna(0)
        logger.info(
            f"Successfully loaded BTC returns from {start_month} to {end_month} for comparison"
        )
    except Exception as e:
        logger.warning(f"Failed to load BTC returns: {e}")

    # 1. Long-Short Cumulative Returns (Top Left)
    ax1 = fig.add_subplot(gs[0, 0])
    long_short_pnl = long_short_returns.cumsum()
    ax1.plot(
        long_short_pnl.index,
        long_short_pnl.values,
        label="Long-Short",
        color="#2E86AB",
        linewidth=2,
    )
    ax1.set_xlabel("Date", fontsize=10)
    ax1.set_ylabel("Cumulative Return", fontsize=10)
    ax1.set_title("Long-Short Cumulative Returns", fontsize=12, fontweight="bold")
    ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 2. All Segments Cumulative Returns (Top Right)
    ax2 = fig.add_subplot(gs[0, 1])

    # 使用色彩映射为每个分组分配颜色
    import matplotlib.cm as cm
    from matplotlib.colors import LinearSegmentedColormap

    # 自定义颜色映射：深红 -> 紫色 -> 深蓝 -> 青色 -> 深绿（避开黄色）
    custom_colors = [
        "#8B0000",
        "#B22222",
        "#DC143C",
        "#E34234",
        "#8B008B",
        "#4B0082",
        "#0000CD",
        "#1E90FF",
        "#00CED1",
        "#20B2AA",
        "#3CB371",
        "#2E8B57",
        "#006400",
    ]
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list(
        "custom_red_green", custom_colors, N=n_bins
    )
    colors = cmap(np.linspace(0, 1, seg_num))

    # 绘制每个分组的累计收益
    for seg_id in range(seg_num):
        seg_pnl = seg_returns_df[seg_id].cumsum()
        ax2.plot(
            seg_pnl.index,
            seg_pnl.values,
            label=f"Seg {seg_id+1}",
            color=colors[seg_id],
            linewidth=2.0,
            alpha=0.95,
        )

    # Add BTC returns
    if btc_returns is not None and len(btc_returns) > 0:
        btc_pnl = btc_returns.cumsum()
        ax2.plot(
            btc_pnl.index,
            btc_pnl.values,
            label="BTC",
            color="#F7931A",
            linewidth=2.5,
            alpha=0.9,
            linestyle="--",
        )

    ax2.set_xlabel("Date", fontsize=10)
    ax2.set_ylabel("Cumulative Return", fontsize=10)
    ax2.set_title("All Segments Cumulative Returns", fontsize=12, fontweight="bold")
    ax2.legend(loc="best", fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 3. Segment Mean Returns Bar Chart
    if has_test_set:
        ax4 = fig.add_subplot(gs[1, 1])
    else:
        ax4 = fig.add_subplot(gs[0, 2])

    # Plot segment mean returns as bar chart
    seg_ids = list(range(seg_num))
    ax4.bar(
        seg_ids,
        seg_mean_returns,
        color=colors,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.8,
    )
    ax4.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax4.set_xlabel("Segment", fontsize=10)
    ax4.set_ylabel("Mean Return", fontsize=10)
    ax4.set_title("Segment Mean Returns", fontsize=12, fontweight="bold")
    ax4.set_xticks(seg_ids)
    ax4.set_xticklabels([f"S{i+1}" for i in seg_ids], fontsize=8)
    ax4.grid(True, alpha=0.3, axis="y")

    # 4. Test Set Long-Short Cumulative Returns (Bottom Left, if exists)
    if has_test_set:
        ax5 = fig.add_subplot(gs[1, 0])
        test_long_short_returns = test_data["long_short_returns"]
        test_long_short_pnl = test_long_short_returns.cumsum()
        ax5.plot(
            test_long_short_pnl.index,
            test_long_short_pnl.values,
            label="Test Set Long-Short",
            color="#E63946",
            linewidth=2,
        )
        ax5.set_xlabel("Date", fontsize=10)
        ax5.set_ylabel("Cumulative Return", fontsize=10)
        ax5.set_title("Test Set Cumulative Returns", fontsize=12, fontweight="bold")
        ax5.legend(loc="best", fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Add main title
    fig.suptitle(
        f"Factor Backtesting Comprehensive Analysis\n{origin_expression}",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    # Add statistics text below the title
    if has_test_set:
        # 有测试集：显示训练集和测试集对比
        test_rankic = test_metrics.get("rankic", 0.0)
        test_dd_days = abs(test_metrics.get("max_drawdown_duration", 0))
        stats_text = (
            f"Train - Sharpe: {sharpe_ratio:.4f} | "
            f"Annual Ret: {annual_return:.4f} | "
            f"RankIC: {rankic:.4f} | "
            f"Max DD: {max_drawdown:.4f} | "
            f"DD Days: {abs(max_drawdown_duration):.0f} | "
            f"Calmar: {calmar_ratio:.4f} | "
            f"Turnover: {turnover_rate:.4f}\n"
            f"Test - Sharpe: {test_metrics['sharpe_ratio']:.4f} | "
            f"Annual Ret: {test_metrics['annual_return']:.4f} | "
            f"RankIC: {test_rankic:.4f} | "
            f"Max DD: {test_metrics['max_drawdown']:.4f} | "
            f"DD Days: {test_dd_days:.0f} | "
            f"Calmar: {test_metrics['calmar_ratio']:.4f} | "
            f"Turnover: {test_metrics['turnover_rate']:.4f}"
        )
    else:
        # 只有训练集
        sortino_ratio = metric.get("sortino_ratio", 0.0)
        return_std = metric.get("return_std", 0.0)
        return_skew = metric.get("return_skew", 0.0)
        return_kurt = metric.get("return_kurt", 0.0)
        stats_text = (
            f"Sharpe: {sharpe_ratio:.4f} | "
            f"Sortino: {sortino_ratio:.4f} | "
            f"Annual Ret: {annual_return:.4f} | "
            f"ICIR: {ic_ir:.4f} | "
            f"RankIC: {rankic:.4f} | "
            f"RankICIR: {rankicir:.4f} | "
            f"Max DD: {max_drawdown:.4f} | "
            f"DD Days: {abs(max_drawdown_duration):.0f}\n"
            f"Calmar: {calmar_ratio:.4f} | "
            f"Std: {return_std:.6f} | "
            f"Skew: {return_skew:.4f} | "
            f"Kurt: {return_kurt:.4f} | "
            f"Turnover: {turnover_rate:.4f}"
        )
    fig.text(
        0.5,
        0.935,
        stats_text,
        ha="center",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8),
    )

    # Save the figure
    output_path = os.path.join(output_dir, "comprehensive_analysis.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Comprehensive analysis chart saved to {output_path}")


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
            frequency = factor_data.get("frequency", "")
            ret_frequency = factor_data.get("ret_frequency", "")
            if frequency != "1m" or ret_frequency != "10m":
                return False
            rankic = factor_data.get("rankic", None)
            rankicir = factor_data.get("rankicir", None)
            sharpe = factor_data.get("sharpe_ratio", None)
            ic = factor_data.get("ic", None)
            expression = factor_data.get("expression", None)
            max_drawdown_duration = factor_data.get("max_drawdown_duration", None)
            calmar_ratio = factor_data.get("calmar_ratio", None)
            origin_expression = factor_data.get("origin_expression", None)
            turnover_rate = factor_data.get("turnover_rate", None)
            # if isnan(turnover_rate) or turnover_rate > 0.7 or turnover_rate < 0.01:
            #     return False
            annual_return = factor_data.get("annual_return", None)
            if not rankic or isnan(rankic) or not annual_return or isnan(annual_return):
                return False
            # 如果括号数目超过10
            if origin_expression.count("(") > 10:
                return False
            if ic < 0.002:
                return False
            if abs(max_drawdown_duration) > 150:
                return False
            # if calmar_ratio < 1.5:
            #     return False
            # if sharpe < 2 and annual_return < 0.1:
            #     return False
            # if abs(rankicir) < 0.1:
            #     return False
            reason = factor_data.get("reason", "")
            if reason == "test":
                return False
            return True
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
                    reason = args.get("reason", "")
                    row_data["reason"] = reason.replace("\n", "").replace("\r", "")
                    row_data["frequency"] = args.get("frequency", "")
                    row_data["ret_frequency"] = args.get("ret_frequency", "")
                    row_data["symbol_num"] = args.get("symbol_num", 0)

                row_data["save_time"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if filter_func(row_data):
                    high_value_factors.append(row_data)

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

    # 合并后对所有因子（包括已有的）重新应用筛选规则
    # 这样可以确保如果筛选规则改变，之前的因子也会被重新评估
    df_high_value = df_high_value[
        df_high_value.apply(lambda row: filter_func(row.to_dict()), axis=1)
    ]
    logger.info(
        f"After re-filtering with current rules: {len(df_high_value)} high-value factors remain"
    )
    df_high_value["abs_ic"] = df_high_value["ic"].abs()
    df_high_value = df_high_value.sort_values("abs_ic", ascending=False)
    columns = [
        "ic",
        "icir",
        "rankic",
        "rankicir",
        "annual_return",
        "sharpe_ratio",
        "turnover_rate",
        "long_short_mean",
        "long_top_mean",
        "short_bottom_mean",
        "origin_expression",
        "max_drawdown",
        "max_drawdown_duration",
        "sortino_ratio",
        "calmar_ratio",
        "return_std",
        "return_skew",
        "return_kurt",
        "ret_frequency",
        "frequency",
        "symbol_num",
        "expression",
        "reason",
        "begin_dt",
        "end_dt",
        "save_time",
    ]

    # 为缺失的列添加默认值
    # 数值类型列默认为 0，字符串类型列默认为空字符串
    numeric_cols = {
        "ic",
        "icir",
        "rankic",
        "rankicir",
        "long_short_mean",
        "long_top_mean",
        "short_bottom_mean",
        "turnover_rate",
        "annual_return",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "max_drawdown_duration",
        "calmar_ratio",
        "return_std",
        "return_skew",
        "return_kurt",
        "symbol_num",
    }

    for col in columns:
        default_value = 0 if col in numeric_cols else ""
        if col not in df.columns:
            df[col] = default_value
        if col not in df_high_value.columns:
            df_high_value[col] = default_value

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


def rerun_saved_factors(
    high_value_file: str,
    start_month: str,
    end_month: str,
    symbols_file_path: str = config.symbols_file_path,
    delay_month: int = 3,
    parallel: bool = True,
    if_draw: bool = True,
    force_bt: bool = True,
    only_negative_sharpe: bool = False,
    test_start_month: str = None,
    test_end_month: str = None,
    seg_num: int = 10,
    fee_rate: float = 0.0005,
):
    """
    重新运行保存在 CSV 文件中的因子

    Args:
        high_value_file: 保存因子的 CSV 文件路径
        start_month: 回测开始日期
        end_month: 回测结束日期
        symbols_file_path: symbols.csv文件路径
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 0)
        parallel: 是否并行处理
        if_draw: 是否绘制图表
        force_bt: 是否强制重新回测
        only_negative_sharpe: 是否只重新运行 sharpe < 0 的因子，并对表达式取反
        test_start_month: 测试集开始日期 (默认: None)
        test_end_month: 测试集结束日期 (默认: None)
        seg_num: 分组数量 (默认: 10)
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)
    """
    if not os.path.exists(high_value_file):
        logger.error(f"File {high_value_file} does not exist")
        return

    # 读取 CSV 文件
    df = pd.read_csv(high_value_file)
    logger.info(f"Loaded {len(df)} factors from {high_value_file}")

    # 如果只运行 sharpe < 0 的因子，则过滤
    if only_negative_sharpe:
        if "sharpe_ratio" in df.columns:
            original_count = len(df)
            df = df[df["sharpe_ratio"] < 0].copy()
            logger.info(
                f"Filtered to {len(df)} factors with sharpe_ratio < 0 "
                f"(from {original_count} total factors)"
            )
        else:
            logger.warning(
                "sharpe_ratio column not found, cannot filter by negative sharpe"
            )

    # 遍历每个因子并重新运行
    total = len(df)
    failed_count = 0
    success_count = 0

    for idx, row in df.iterrows():
        try:
            expression = row["expression"]
            if only_negative_sharpe:
                expression = "minus(" + expression + ")"
            reason = row["reason"]
            origin_expresion = row["origin_expression"]
            ret_frequency = row["ret_frequency"]
            frequency = row["frequency"]

            logger.info(f"Rerunning factor {idx+1}/{total}")
            logger.info(f"Expression: {expression}")

            # 重新运行因子
            result = evaluate_cs_factor(
                symbols_file_path=symbols_file_path,
                expression=expression,
                origin_expression=origin_expresion,
                reason=reason,
                start_month=start_month,
                end_month=end_month,
                test_start_month=test_start_month,
                test_end_month=test_end_month,
                frequency=frequency,
                ret_frequency=ret_frequency,
                delay_month=delay_month,
                force_bt=force_bt,
                parallel=parallel,
                if_draw=if_draw,
                seg_num=seg_num,
                fee_rate=fee_rate,
            )

            if "error" in result:
                logger.error(f"Factor {idx+1} failed: {result['error']}")
                failed_count += 1
            else:
                logger.info(f"Factor {idx+1} succeeded")
                ic_val = result.get("ic", np.nan)
                rankic_val = result.get("rankic", np.nan)
                sharpe_val = result.get("sharpe_ratio", np.nan)
                annual_ret_val = result.get("annual_return", np.nan)

                ic_str = f"{ic_val:.4f}" if not np.isnan(ic_val) else "N/A"
                rankic_str = f"{rankic_val:.4f}" if not np.isnan(rankic_val) else "N/A"
                sharpe_str = f"{sharpe_val:.4f}" if not np.isnan(sharpe_val) else "N/A"
                annual_ret_str = (
                    f"{annual_ret_val:.4f}" if not np.isnan(annual_ret_val) else "N/A"
                )

                logger.info(
                    f"训练集 - IC: {ic_str}, "
                    f"RankIC: {rankic_str}, "
                    f"Sharpe: {sharpe_str}, "
                    f"Annual Return: {annual_ret_str}"
                )

                # 输出测试集结果（如果有）
                if "test_set" in result and result["test_set"] is not None:
                    test_set = result["test_set"]
                    test_ic_val = test_set.get("ic", np.nan)
                    test_rankic_val = test_set.get("rankic", np.nan)
                    test_sharpe_val = test_set.get("sharpe_ratio", np.nan)
                    test_annual_ret_val = test_set.get("annual_return", np.nan)

                    test_ic_str = (
                        f"{test_ic_val:.4f}" if not np.isnan(test_ic_val) else "N/A"
                    )
                    test_rankic_str = (
                        f"{test_rankic_val:.4f}"
                        if not np.isnan(test_rankic_val)
                        else "N/A"
                    )
                    test_sharpe_str = (
                        f"{test_sharpe_val:.4f}"
                        if not np.isnan(test_sharpe_val)
                        else "N/A"
                    )
                    test_annual_ret_str = (
                        f"{test_annual_ret_val:.4f}"
                        if not np.isnan(test_annual_ret_val)
                        else "N/A"
                    )

                    logger.info(
                        f"测试集 - IC: {test_ic_str}, "
                        f"RankIC: {test_rankic_str}, "
                        f"Sharpe: {test_sharpe_str}, "
                        f"Annual Return: {test_annual_ret_str}"
                    )

                success_count += 1

        except Exception as e:
            logger.error(f"Error rerunning factor {idx+1}: {e}")
            failed_count += 1
            continue

    logger.info(f"Rerun completed!")
    logger.info(f"Total: {total}, Success: {success_count}, Failed: {failed_count}")


def evaluate_cs_factor_for_interval_upgrade(
    symbols_df: pd.DataFrame,
    expression: str,
    input_columns: list[str],
    month: str,
    ret_frequency: str,
    frequency: str,
    delay_month: int = 0,
    delay_step: int = 0,
    fixed_symbols: list = None,
    seg_num: int = 10,
    fee_rate: float = 0.0005,
    top_symbols_by_amount: int = 100,
    money: float = None,
    liquid_ratio: float = 0.01,
) -> dict:
    """
    使用直接截面数据传入的方式计算因子指标（升级版）

    与 evaluate_cs_factor_for_interval 的区别：
    - 创建一个 stock_count=len(symbols) 的 FactorTree，一次性传入所有symbol的数据
    - 而不是为每个symbol创建独立的 FactorTree

    参数:
        symbols_df: 包含symbol和listing_date的DataFrame
        expression: 因子表达式，例如 "ts_mean(@close, 30)"
        input_columns: 输入特征列，例如 ["close", "volume"]
        month: 月份，例如 "202405"
        ret_frequency: 收益频率，例如 "1d"
        frequency: 时间频率，例如 "30m"
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 0)
        delay_step: 开仓延迟步数 (默认: 1)，模拟用1个frequency的时间去开仓，
                    收益率变为 close[t+ret_step] / close[t+delay_step] - 1
        fixed_symbols: 固定标的池，如果提供则使用固定标的，否则动态更新
        seg_num: 分组数量 (默认: 10)
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)
        top_symbols_by_amount: 每月按成交额筛选的标的数量上限 (默认: 100)
        money: 总资金量（可选），如果提供则使用流动性约束计算收益
        liquid_ratio: 流动性比例系数（默认: 0.01），用于计算可交易金额上限

    返回:
        dict: 包含 rankic_values, ic_values, long_short_returns, seg_returns 等的字典
    """
    # 根据月份获取符合条件的symbols
    if fixed_symbols is not None:
        # 使用固定标的池
        symbols = fixed_symbols
    else:
        # 动态获取符合条件的symbols
        symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

        # 基于当月成交额筛选交易池
        if top_symbols_by_amount is not None:
            symbols = filter_symbols_by_amount(
                symbols=symbols,
                month=month,
                frequency=frequency,
                top_n=top_symbols_by_amount,
            )

    logger.info(f"计算因子{expression}在{month}的IC值，交易对数量: {len(symbols)}")

    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # 1. 加载所有symbol的数据
    data_frames = {}
    # 如果需要流动性约束，确保加载 amount 列
    columns_to_load = list(set(input_columns + ["close"]))
    if money is not None:
        columns_to_load = list(set(columns_to_load + ["amount"]))

    for symbol in symbols:
        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=month,
            end_month=month,
            frequency=frequency,
            columns=columns_to_load,
            print_info=False,
        )
        # 计算收益率：从 t+delay_step 到 t+ret_step 的收益
        # 这模拟了用 delay_step 个 frequency 的时间去开仓
        # 收益 = close[t+ret_step] / close[t+delay_step] - 1
        df["return"] = df["close"].shift(-ret_step) / df["close"].shift(-delay_step) - 1
        df.fillna(0, inplace=True)
        data_frames[symbol] = df

    # 2. 将data_frames转化为每一个列单独一个numpy二维数组，每个数组的shape为 (T, N)
    # T = 时间点数，N = symbol数
    data = {}
    symbols_list = list(data_frames.keys())
    all_columns = input_columns + ["return"]
    if money is not None:
        all_columns = list(set(all_columns + ["amount"]))

    for column in all_columns:
        # 以每个symbol的df[column]为一列，拼成二维数组，并设置为float64
        col_arrays = [
            data_frames[symbol][column].values.astype(np.float64)
            for symbol in symbols_list
        ]
        # 按列堆叠，shape: (T, N)
        data[column] = np.stack(col_arrays, axis=1)

    # 计算流动性矩阵（如果提供了money参数）
    liquidity_matrix = None
    if money is not None:
        # 流动性 = 该月该币种的总成交额 * liquid_ratio / 该月的时间点数
        # 这表示每个时间点可交易的金额上限
        amount_matrix = data["amount"]  # shape: (T, N)
        time_length = amount_matrix.shape[0]
        # 计算每个symbol该月的总成交额
        total_amount_per_symbol = np.nansum(amount_matrix, axis=0)  # shape: (N,)
        # 计算每个时间点的流动性上限
        liquidity_per_period = (
            total_amount_per_symbol * liquid_ratio / time_length
        )  # shape: (N,)
        # 扩展为 (T, N) 矩阵
        liquidity_matrix = np.tile(
            liquidity_per_period, (time_length, 1)
        )  # shape: (T, N)

    # 3. 初始化因子树，stock_count = symbol数量
    stock_count = len(symbols_list)
    factor_tree = ft.FactorTree(stock_count)
    factor_tree.create_tree(expression)

    # 4. 逐时刻计算因子值
    time_length = len(data_frames[symbols_list[0]].index)
    index = data_frames[symbols_list[0]].index

    # 计算所有时刻的因子值
    factor_matrix = []
    for t in range(time_length):
        # 提取当前时刻所有symbol的数据，shape: (N,) for each column
        current_data = {col: data[col][t, :] for col in input_columns}

        # 一次性计算所有symbol的因子值，返回 shape: (N,)
        factor_values = factor_tree.update(current_data)
        factor_matrix.append(factor_values)

    factor_matrix = np.array(factor_matrix)  # shape: (T, N)
    return_matrix = data["return"]  # shape: (T, N)

    # 对因子值和收益率都做截面zscore标准化
    # zscore: (x - mean) / std，在axis=1上按时间对每一个时间点的N个symbol做zscore
    def zscore(ts_matrix):
        mean = np.nanmean(ts_matrix, axis=1, keepdims=True)
        std = np.nanstd(ts_matrix, axis=1, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        result = (ts_matrix - mean) / std
        result = np.nan_to_num(result, nan=0.0)
        return result

    # normalized_factor_matrix = zscore(factor_matrix)
    # normalized_return_matrix = zscore(return_matrix)

    # 5. 使用 CrossSectionEvaluator 计算所有指标
    evaluator = CrossSectionEvaluator(
        factor_values=factor_matrix,
        returns=return_matrix,
        timestamps=index,
        returns_raw=return_matrix,
        ret_step=ret_step,
        seg_num=seg_num,
        fee_rate=fee_rate,
        liquidity=liquidity_matrix,
        money=money,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 返回时间序列数据
    return evaluator.series_data


def evaluate_cs_factor_parallel(
    symbols_df: pd.DataFrame,
    expression: str,
    input_columns: list[str],
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    delay_month: int = 0,
    delay_step: int = 0,
    parallel: bool = False,
    fixed_symbols: list = None,
    seg_num: int = 10,
    fee_rate: float = 0.0005,
    top_symbols_by_amount: int = 100,
    money: float = None,
    liquid_ratio: float = 0.01,
) -> dict:
    """
    按照月份分段回测，支持并行和串行两种模式

    参数:
        symbols_df: 包含symbol和listing_date的DataFrame
        expression: 因子表达式
        input_columns: 输入特征列
        start_month: 起始月份
        end_month: 结束月份
        frequency: 时间频率
        ret_frequency: 收益频率
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 0)
        delay_step: 开仓延迟步数 (默认: 1)，模拟用1个frequency的时间去开仓
        parallel: 是否并行处理
        seg_num: 分组数量 (默认: 10)
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)
        fixed_symbols: 固定标的池，如果提供则使用固定标的，否则动态更新
        top_symbols_by_amount: 每月按成交额筛选的标的数量上限 (默认: 100)
        money: 总资金量（可选），如果提供则使用流动性约束计算收益
        liquid_ratio: 流动性比例系数（默认: 0.01），用于计算可交易金额上限
    """
    ic_values = []
    rankic_values = []
    long_short_returns = []
    seg_returns = []  # 收集每个分组的收益 DataFrame
    turnover_rates = []  # 收集每个月的换手率序列
    months = get_month_range(start_month, end_month)

    if parallel:
        # 并行处理
        mp.set_start_method("spawn", force=True)
        worker_count = min(len(months), config.max_workers)
        with mp.Pool(processes=worker_count) as pool:
            async_results = []
            for month in months:
                async_result = pool.apply_async(
                    evaluate_cs_factor_for_interval_upgrade,
                    kwds=dict(
                        symbols_df=symbols_df,
                        expression=expression,
                        input_columns=input_columns,
                        ret_frequency=ret_frequency,
                        frequency=frequency,
                        month=month,
                        delay_month=delay_month,
                        delay_step=delay_step,
                        fixed_symbols=fixed_symbols,
                        seg_num=seg_num,
                        fee_rate=fee_rate,
                        top_symbols_by_amount=top_symbols_by_amount,
                        money=money,
                        liquid_ratio=liquid_ratio,
                    ),
                )
                async_results.append((month, async_result))

            # 收集结果（按提交顺序获取）
            for month, async_result in async_results:
                try:
                    result = async_result.get()
                    ic_vals = result["ic_values"]
                    rankic_vals = result["rankic_values"]
                    long_short_rets = result["long_short_returns"]
                    seg_rets = result["seg_returns"]  # DataFrame with seg_num columns
                    turnover_vals = result.get("turnover_rates", pd.Series([]))
                    turnover_mean = (
                        np.nanmean(turnover_vals) if len(turnover_vals) > 0 else 0.0
                    )
                    logger.info(
                        f"计算因子{expression}在{month}的IC值: {np.nanmean(ic_vals)}, 秩相关系数: {np.nanmean(rankic_vals)}, 多空收益: {np.nanmean(long_short_rets)}, 平均换手率: {turnover_mean:.4f}"
                    )
                    ic_values.append(ic_vals)
                    rankic_values.append(rankic_vals)
                    long_short_returns.append(long_short_rets)
                    seg_returns.append(seg_rets)
                    turnover_rates.append(turnover_vals)
                except Exception as e:
                    msg = f"Error in calculating metrics for month {month}: {e}"
                    logger.error(f"{msg}")
                    continue
    else:
        # 串行处理
        for month in months:
            try:
                result = evaluate_cs_factor_for_interval_upgrade(
                    symbols_df=symbols_df,
                    expression=expression,
                    input_columns=input_columns,
                    ret_frequency=ret_frequency,
                    frequency=frequency,
                    month=month,
                    delay_month=delay_month,
                    delay_step=delay_step,
                    fixed_symbols=fixed_symbols,
                    seg_num=seg_num,
                    fee_rate=fee_rate,
                    top_symbols_by_amount=top_symbols_by_amount,
                    money=money,
                    liquid_ratio=liquid_ratio,
                )
                ic_vals = result["ic_values"]
                rankic_vals = result["rankic_values"]
                long_short_rets = result["long_short_returns"]
                seg_rets = result["seg_returns"]  # DataFrame with seg_num columns
                turnover_vals = result.get("turnover_rates", pd.Series([]))
                turnover_mean = (
                    np.nanmean(turnover_vals) if len(turnover_vals) > 0 else 0.0
                )
                logger.info(
                    f"计算因子{expression}在{month}的IC值: {np.nanmean(ic_vals)}, 秩相关系数: {np.nanmean(rankic_vals)}, 多空收益: {np.nanmean(long_short_rets)}, 平均换手率: {turnover_mean:.4f}"
                )
                ic_values.append(ic_vals)
                rankic_values.append(rankic_vals)
                long_short_returns.append(long_short_rets)
                seg_returns.append(seg_rets)
                turnover_rates.append(turnover_vals)
            except Exception as e:
                msg = f"Error in calculating metrics for month {month}: {e}"
                logger.error(f"{msg}")
                continue

    return {
        "ic_values": ic_values,
        "rankic_values": rankic_values,
        "long_short_returns": long_short_returns,
        "seg_returns": seg_returns,  # List of DataFrames, each with seg_num columns
        "turnover_rates": turnover_rates,
    }


def evaluate_cs_factor(
    symbols_file_path: str,
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    origin_expression: str = None,
    delay_month: int = 1,
    delay_step: int = 0,
    force_bt: bool = False,
    parallel: bool = False,
    if_draw: bool = False,
    append_symbols: bool = True,
    test_start_month: str = None,
    test_end_month: str = None,
    seg_num: int = 10,
    fee_rate: float = 0.0000,
    top_symbols_by_amount: int = 1000,
    money: float = None,
    liquid_ratio: float = 0.01,
) -> dict:
    """
    按照 interval_days 分段回测，计算 IC、IR等指标。

    参数:
        symbols_file_path: symbols.csv文件路径
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        origin_expression: 原始因子表达式，例如 "ts_mean(@close, 5)"
        reason: 因子逻辑说明
        start_month: 回测开始日期，例如 "202301"
        end_month: 回测结束日期，例如 "202312"
        frequency: 时间频率，例如 "5m"
        ret_frequency: 收益频率，例如 "1d"
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 3)
        delay_step: 开仓延迟步数 (默认: 1)，模拟用1个frequency的时间去开仓，收益率变为从t+delay_step到t+ret_step的收益
        force_bt: 是否强制回测
        parallel: 是否并行处理
        if_draw: 是否绘图
        append_symbols: 是否动态添加新上市的币 (默认: True)
            - True: 动态更新标的池，新上市的币满足条件后可以加入
            - False: 只使用start_month之前已上市的币，不添加新币
        test_start_month: 测试集开始日期 (默认: None，表示不使用测试集)
        test_end_month: 测试集结束日期 (默认: None，表示不使用测试集)
        seg_num: 分组数量 (默认: 10)，将标的分为seg_num组，头部和尾部各占1/seg_num
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)
        top_symbols_by_amount: 每月按成交额筛选的标的数量上限 (默认: 100)
        money: 总资金量（可选），如果提供则使用流动性约束计算收益
        liquid_ratio: 流动性比例系数（默认: 0.01），用于计算可交易金额上限

    返回:
        dict: 包含 IC、IR、各分组收益等指标的字典，如果使用测试集则包含 test_set 字段
    """

    start_ts = time.perf_counter()
    # logger.info(f"Testing performance of expression: {expression}")

    # 验证 delay_step 参数
    # if ret_frequency == frequency:
    #     raise ValueError(
    #         f"ret_frequency ({ret_frequency}) 不能等于 frequency ({frequency})，"
    #         f"否则 ret_step=1，delay_step 无意义"
    #     )

    # 加载symbols及其上市日期
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

    # 如果不添加新币，则固定标的池为start_month时就已存在的币
    fixed_symbols = None
    if not append_symbols:
        fixed_symbols = get_symbols_listed_before_month(
            symbols_df, start_month, delay_month
        )
        logger.info(
            f"固定标的池模式: 只使用{start_month}之前上市的 {len(fixed_symbols)} 个币"
        )

    # 检查是否已经回测过
    if not force_bt:
        try:
            df = pd.read_csv(config.saved_factors_cs)
            if not df[df["expression"] == expression].empty:
                logger.info(f"Expression {expression} already backtested. Skipping.")
                return {"error": "Expression already backtested"}
        except FileNotFoundError:
            logger.info("Feature file not found, proceeding with backtest.")

    if origin_expression is None:
        origin_expression = expression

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
        symbols_df=symbols_df,
        expression=expression,
        input_columns=input_columns,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        delay_month=delay_month,
        delay_step=delay_step,
        parallel=parallel,
        fixed_symbols=fixed_symbols,
        seg_num=seg_num,
        fee_rate=fee_rate,
        top_symbols_by_amount=top_symbols_by_amount,
        money=money,
        liquid_ratio=liquid_ratio,
    )

    ic_values = result["ic_values"]
    seg_returns_list = result[
        "seg_returns"
    ]  # List of DataFrames, each with seg_num columns
    long_short_returns = result["long_short_returns"]
    rankic_values = result["rankic_values"]
    turnover_rates = result["turnover_rates"]
    ic_values = pd.concat(ic_values).sort_index()
    # seg_returns_list是多个月的DataFrame列表，每个DataFrame有seg_num列
    # 合并为一个大的DataFrame，索引为时间，列为分组编号
    seg_returns_df = pd.concat(seg_returns_list).sort_index()
    long_short_returns = pd.concat(long_short_returns).sort_index()
    rankic_values = pd.concat(rankic_values).sort_index()
    turnover_rates = pd.concat(turnover_rates).sort_index()

    # 计算 IC，如果超过 50% 的值是 NaN，则设置为 NaN
    ic_nan_ratio = np.isnan(ic_values).sum() / len(ic_values)
    if ic_nan_ratio > 0.5:
        ic = np.nan
        ic_std = np.nan
        ic_ir = np.nan
    else:
        ic = np.nanmean(ic_values)
        ic_std = np.nanstd(ic_values)
        ic_ir = ic / ic_std if ic_std > 1e-8 else np.nan

    # 计算 Rank IC，如果超过 50% 的值是 NaN，则设置为 NaN
    rankic_nan_ratio = np.isnan(rankic_values).sum() / len(rankic_values)
    if rankic_nan_ratio > 0.5:
        rankic = np.nan
        rankic_std = np.nan
        rankir = np.nan
    else:
        rankic = np.nanmean(rankic_values)
        rankic_std = np.nanstd(rankic_values)
        rankir = rankic / rankic_std if rankic_std > 1e-8 else np.nan

    # 计算平均换手率
    if len(turnover_rates) > 0:
        turnover_rate = np.nanmean(turnover_rates)
    else:
        turnover_rate = 0.0

    portfolio_metrics = PortfolioMetrics(
        sig=pd.DataFrame(long_short_returns),
        pnl=pd.DataFrame(long_short_returns),
    )

    # 如果两个sharpe和盈利曲线一样，但一个信号两天都不咋变化，另一个因子每次都是独立的，第一个肯定更稳。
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
    # 计算每个分组的平均收益
    seg_mean_returns = [np.nanmean(seg_returns_df[seg_id]) for seg_id in range(seg_num)]
    long_short_std = np.nanstd(long_short_returns)

    # 计算测试集指标（如果提供了测试集参数）
    test_metrics = None
    test_data_for_plot = None
    if test_start_month is not None and test_end_month is not None:
        logger.info(f"\n{'='*80}")
        logger.info(f"开始计算测试集指标: {test_start_month} - {test_end_month}")
        logger.info(f"{'='*80}")

        test_result = evaluate_cs_factor_parallel(
            symbols_df=symbols_df,
            expression=expression,
            input_columns=input_columns,
            start_month=test_start_month,
            end_month=test_end_month,
            frequency=frequency,
            ret_frequency=ret_frequency,
            delay_month=delay_month,
            parallel=parallel,
            fixed_symbols=fixed_symbols,
            seg_num=seg_num,
            fee_rate=fee_rate,
            top_symbols_by_amount=top_symbols_by_amount,
            money=money,
            liquid_ratio=liquid_ratio,
        )

        test_ic_values = test_result["ic_values"]
        test_rankic_values = test_result["rankic_values"]
        test_long_short_returns = test_result["long_short_returns"]
        test_seg_returns_list = test_result["seg_returns"]
        test_turnover_rates = test_result["turnover_rates"]

        test_ic_values = pd.concat(test_ic_values).sort_index()
        test_rankic_values = pd.concat(test_rankic_values).sort_index()
        test_long_short_returns = pd.concat(test_long_short_returns).sort_index()
        test_seg_returns_df = pd.concat(test_seg_returns_list).sort_index()
        test_turnover_rates = pd.concat(test_turnover_rates).sort_index()

        # 计算测试集IC
        test_ic_nan_ratio = np.isnan(test_ic_values).sum() / len(test_ic_values)
        if test_ic_nan_ratio > 0.5:
            test_ic = np.nan
            test_ic_std = np.nan
            test_ic_ir = np.nan
        else:
            test_ic = np.nanmean(test_ic_values)
            test_ic_std = np.nanstd(test_ic_values)
            test_ic_ir = test_ic / test_ic_std if test_ic_std > 1e-8 else np.nan

        # 计算测试集Rank IC
        test_rankic_nan_ratio = np.isnan(test_rankic_values).sum() / len(
            test_rankic_values
        )
        if test_rankic_nan_ratio > 0.5:
            test_rankic = np.nan
            test_rankic_std = np.nan
            test_rankir = np.nan
        else:
            test_rankic = np.nanmean(test_rankic_values)
            test_rankic_std = np.nanstd(test_rankic_values)
            test_rankir = (
                test_rankic / test_rankic_std if test_rankic_std > 1e-8 else np.nan
            )

        # 计算测试集换手率
        if len(test_turnover_rates) > 0:
            test_turnover_rate = np.nanmean(test_turnover_rates)
        else:
            test_turnover_rate = 0.0

        # 计算测试集组合指标
        test_portfolio_metrics = PortfolioMetrics(
            sig=pd.DataFrame(test_long_short_returns),
            pnl=pd.DataFrame(test_long_short_returns),
        )
        test_portfolio_metrics.calculate_pnl_metrics()
        test_annual_return = test_portfolio_metrics.metrics["Annualized Return"]
        test_sharpe_ratio = test_portfolio_metrics.metrics["Sharpe Ratio"]
        test_sortino_ratio = test_portfolio_metrics.metrics["Sortino Ratio"]
        test_max_drawdown = test_portfolio_metrics.metrics["Max Drawdown"]
        test_max_drawdown_duration = test_portfolio_metrics.metrics["Max Drawdown Days"]
        test_calmar_ratio = test_portfolio_metrics.metrics["Calmar Ratio"]

        # 收益指标
        test_long_short_mean = np.nanmean(test_long_short_returns)
        test_seg_mean_returns = [
            np.nanmean(test_seg_returns_df[seg_id]) for seg_id in range(seg_num)
        ]

        test_metrics = {
            "ic": test_ic,
            "ic_std": test_ic_std,
            "icir": test_ic_ir,
            "rankic": test_rankic,
            "rankic_std": test_rankic_std,
            "rankicir": test_rankir,
            "annual_return": test_annual_return,
            "sharpe_ratio": test_sharpe_ratio,
            "sortino_ratio": test_sortino_ratio,
            "max_drawdown": test_max_drawdown,
            "max_drawdown_duration": test_max_drawdown_duration,
            "calmar_ratio": test_calmar_ratio,
            "long_short_mean": test_long_short_mean,
            "seg_returns": test_seg_mean_returns,
            "turnover_rate": test_turnover_rate,
            "begin_dt": test_ic_values.index.min().strftime("%Y-%m-%d %H:%M:%S"),
            "end_dt": test_ic_values.index.max().strftime("%Y-%m-%d %H:%M:%S"),
        }

        # 保存测试集数据用于绘图
        test_data_for_plot = {
            "long_short_returns": test_long_short_returns,
        }

        logger.info(f"\n{'='*80}")
        logger.info(f"测试集指标计算完成:")
        logger.info(f"IC: {test_ic:.4f}, ICIR: {test_ic_ir:.4f}")
        logger.info(f"RankIC: {test_rankic:.4f}, RankICIR: {test_rankir:.4f}")
        logger.info(
            f"Sharpe: {test_sharpe_ratio:.4f}, Annual Return: {test_annual_return:.4f}"
        )
        logger.info(f"Turnover Rate: {test_turnover_rate:.4f}")
        logger.info(f"{'='*80}\n")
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
        "seg_returns": seg_mean_returns,  # 每个分组的平均收益列表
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
        # 换手率
        "turnover_rate": turnover_rate,
        # 时间范围
        "begin_dt": ic_values.index.min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_dt": ic_values.index.max().strftime("%Y-%m-%d %H:%M:%S"),
        # 参数
        "args": {
            "symbol_num": len(symbols_df),  # 总的交易对数量
            "expression": expression,
            "origin_expression": origin_expression,
            "reason": reason,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "ret_frequency": ret_frequency,
            "delay_month": delay_month,
            "append_symbols": append_symbols,
            "fixed_symbol_num": (
                len(fixed_symbols) if fixed_symbols is not None else None
            ),
            "test_start_month": test_start_month,
            "test_end_month": test_end_month,
            "seg_num": seg_num,
            "fee_rate": fee_rate,
            "top_symbols_by_amount": top_symbols_by_amount,
        },
    }

    # 添加测试集指标（如果有）
    if test_metrics is not None:
        metric["test_set"] = test_metrics

    # Plot comprehensive analysis charts
    if if_draw:
        # 创建训练集evaluator（用于绘图）
        train_evaluator = CrossSectionEvaluator(
            factor_values=np.zeros((len(long_short_returns), 1)),  # 占位符
            returns=np.zeros((len(long_short_returns), 1)),  # 占位符
            timestamps=long_short_returns.index,
            ret_step=1,
            seg_num=seg_num,
            fee_rate=fee_rate,
        )
        # 直接设置已计算的数据
        train_evaluator.series_data = {
            "ic_values": ic_values,
            "rankic_values": rankic_values,
            "long_short_returns": long_short_returns,
            "seg_returns": seg_returns_df,
            "turnover_rates": turnover_rates,
        }
        train_evaluator.metrics = {
            "ic": ic,
            "ic_std": ic_std,
            "icir": ic_ir,
            "rankic": rankic,
            "rankic_std": rankic_std,
            "rankicir": rankir,
            "annual_return": annual_return,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "max_drawdown": max_drawdown,
            "max_drawdown_duration": max_drawdown_duration,
            "calmar_ratio": calmar_ratio,
            "return_std": return_std,
            "return_skew": return_skew,
            "return_kurt": return_kurt,
            "long_short_mean": long_short_mean,
            "seg_returns": seg_mean_returns,
            "turnover_rate": turnover_rate,
        }

        # 创建测试集evaluator（如果有）
        test_evaluator = None
        if test_metrics is not None:
            test_evaluator = CrossSectionEvaluator(
                factor_values=np.zeros((len(test_long_short_returns), 1)),  # 占位符
                returns=np.zeros((len(test_long_short_returns), 1)),  # 占位符
                timestamps=test_long_short_returns.index,
                ret_step=1,
                seg_num=seg_num,
                fee_rate=fee_rate,
            )
            test_evaluator.series_data = {
                "ic_values": test_ic_values,
                "rankic_values": test_rankic_values,
                "long_short_returns": test_long_short_returns,
                "seg_returns": test_seg_returns_df,
                "turnover_rates": test_turnover_rates,
            }
            test_evaluator.metrics = test_metrics

        # 使用新的绘图接口
        train_evaluator.plot_analysis(
            output_path=os.path.join(base_output_dir, "comprehensive_analysis.png"),
            title=f"Factor Backtesting Comprehensive Analysis\n{origin_expression}",
            test_evaluator=test_evaluator,
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )

    # 序列化并保存结果
    metric = serialize_for_json(metric, decimals=6)

    # 保存到 JSON 文件
    with open(
        os.path.join(base_output_dir, "metrics.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metric, f, indent=4, ensure_ascii=False)

    elapse = time.perf_counter() - start_ts
    logger.info(
        f"Total time taken for backtest cs factor {expression}: {elapse:.2f} seconds"
    )
    logger.info(f"Results saved to {base_output_dir}")

    return metric


if __name__ == "__main__":

    start_month = "202405"
    end_month = "202503"
    test_start_month = None
    test_end_month = None
    fee_rate = 0.0000
    seg_num = 10
    delay_month = 0
    top_symbols_by_amount = 1000
    expression = "minus(@mid_amt_imb_10)"
    # expression = "(ts_ema(@close, 10) / ts_ema(@close, 30) - 1) * ts_zscore(imbalance(ts_sum(@small_buy_amt, 60), ts_sum(@small_sell_amt, 60)), 120) * ts_rank(ts_sum(@small_amt, 30)/ts_sum(@amount, 30), 240)"
    reason = "imbalance"
    # expression = "ts_zscore(imbalance(ts_ema(@huge_buy_amt,20), ts_ema(@huge_sell_amt,20)) - ts_delay(@price_ret_30,1), 30)"
    frequency = "1m"
    ret_frequency = "10m"
    delay_step = 1
    symbol_file_path = config.binance_symbols_file_path
    money = None
    liquid_ratio = None
    # 选项1: 保存因子
    # save_factors(
    #     high_value_file="llm_10m_step.csv",
    #     all_file=config.all_factors_cs,
    #     clean_file=False,
    # )
    factor_file_path = config.repositorydir + "/features/llm_10m_step.csv"

    start_month = "202405"
    end_month = "202405"
    df = filter_factors(
        factor_file_path=factor_file_path,
        corr_threshold=0.8,
        rank_by="ic",
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        symbols_file_path=symbol_file_path,
    )
    df.to_csv("filtered_factors_1m_10m.csv", index=False)

    # import pandas as pd

    # # 读取两个csv文件
    # df1 = pd.read_csv(config.llm_saved_factors_cs_5m_15m)
    # df2 = pd.read_csv(config.llm_saved_factors_cs_5m_15m_filtered)

    # # 合并两个dataframe，自动对齐不同的列，不存在的列补nan
    # merged_df = pd.concat([df1, df2], ignore_index=True, sort=True)

    # # 按照sharpe_ratio排序，若sharpe_ratio全为nan，保持原有顺序
    # if "sharpe_ratio" in merged_df.columns:
    #     merged_df = merged_df.sort_values(
    #         by="sharpe_ratio", ascending=False, na_position="last"
    #     )
    # # 按照df1的原始列顺序保存，如果merged_df中有这些列则按顺序保存，没有的列补nan，其它列放在后面
    # ordered_columns = [col for col in df1.columns if col in merged_df.columns]
    # remaining_columns = [col for col in merged_df.columns if col not in ordered_columns]
    # merged_df = merged_df[ordered_columns + remaining_columns]

    # # 保存到all_llm_factors_cs文件
    # merged_df.to_csv("llm_saved_factors_cs_5m_15m_merged.csv", index=False)

    # 选项2: 重新运行保存的因子（negative sharpe）
    # rerun_saved_factors(
    #     high_value_file=config.saved_factors_cs,
    #     symbols_file_path=config.symbols_file_path,
    #     only_negative_sharpe=False,
    #     parallel=True,
    #     if_draw=True,
    #     force_bt=True,
    #     start_month=start_month,
    #     end_month=end_month,
    #     test_start_month=test_start_month,
    #     test_end_month=test_end_month,
    #     delay_month=delay_month,
    #     seg_num=seg_num,
    #     fee_rate=fee_rate,
    # )

    # # 选项4: 运行单个因子
    # result = evaluate_cs_factor(
    #     symbols_file_path=symbol_file_path,
    #     delay_month=delay_month,
    #     expression=expression,
    #     reason=reason,
    #     seg_num=seg_num,
    #     fee_rate=fee_rate,
    #     start_month=start_month,
    #     end_month=end_month,
    #     test_start_month=test_start_month,
    #     test_end_month=test_end_month,
    #     frequency=frequency,
    #     ret_frequency=ret_frequency,
    #     force_bt=True,
    #     parallel=True,
    #     if_draw=True,
    #     append_symbols=False,
    #     top_symbols_by_amount=top_symbols_by_amount,
    #     money=money,
    #     liquid_ratio=liquid_ratio,
    #     delay_step=delay_step,
    # )
    # if "error" in result:
    #     logger.error(f"测试结果: {result['error']}")
    #     exit(1)
    # logger.info(f"测试结果: {result}")
