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
from util.helper import (
    get_month_range,
    serialize_for_json,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)
import config

logger = logging.getLogger(__name__)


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
            if "large" in expression or "huge" in expression:
                return False
            annual_return = factor_data.get("annual_return", None)
            if not rankic or isnan(rankic) or not annual_return or isnan(annual_return):
                return False
            # 如果括号数目超过10
            if origin_expression.count("(") > 10:
                return False
            if ic < 0:
                return False
            if sharpe < 0:
                return False
            # if abs(max_drawdown_duration) > 150:
            #     return False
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
    df_high_value = df_high_value.sort_values("sharpe_ratio", ascending=False)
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
    fixed_symbols: list = None,
    seg_num: int = 10,
    fee_rate: float = 0.0005,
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
        fixed_symbols: 固定标的池，如果提供则使用固定标的，否则动态更新
        seg_num: 分组数量 (默认: 10)
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)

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

    if not symbols or len(symbols) < 100:
        logger.warning(
            f"月份 {month} 符合条件的交易对数量不足100个 (当前: {len(symbols)})，跳过该月"
        )
        # 返回空结果
        return {
            "rankic_values": pd.Series([]),
            "ic_values": pd.Series([]),
            "long_short_returns": pd.Series([]),
            "long_top_returns": pd.Series([]),
            "short_bottom_returns": pd.Series([]),
        }

    logger.info(f"计算因子{expression}在{month}的IC值，交易对数量: {len(symbols)}")

    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # 1. 加载所有symbol的数据
    data_frames = {}
    for symbol in symbols:
        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=month,
            end_month=month,
            frequency=frequency,
            columns=(list(set(input_columns + ["close"]))),
            print_info=False,
        )
        df["return"] = df["close"].shift(-ret_step) / df["close"] - 1
        df.fillna(0, inplace=True)
        data_frames[symbol] = df

    # 2. 将data_frames转化为每一个列单独一个numpy二维数组，每个数组的shape为 (T, N)
    # T = 时间点数，N = symbol数
    data = {}
    symbols_list = list(data_frames.keys())
    all_columns = input_columns + ["return"]

    for column in all_columns:
        # 以每个symbol的df[column]为一列，拼成二维数组，并设置为float64
        col_arrays = [
            data_frames[symbol][column].values.astype(np.float64)
            for symbol in symbols_list
        ]
        # 按列堆叠，shape: (T, N)
        data[column] = np.stack(col_arrays, axis=1)

    # 3. 初始化因子树，stock_count = symbol数量
    stock_count = len(symbols_list)
    factor_tree = ft.FactorTree(stock_count)
    factor_tree.create_tree(expression)

    # 4. 逐时刻计算因子值和指标
    time_length = len(data_frames[symbols_list[0]].index)
    index = data_frames[symbols_list[0]].index

    ic_values = []
    rankic_values = []
    long_short_returns = []
    # seg_returns_dict: key为分组编号(0到seg_num-1)，value为该组的收益列表
    seg_returns_dict = {i: [] for i in range(seg_num)}
    turnover_rates = []

    # 计算每组的大小
    seg_size = max(1, stock_count // seg_num)

    # 只维护头尾两组的持仓历史（用于计算换手率和手续费）
    # position_history[0] = 最差组持仓历史
    # position_history[seg_num-1] = 最好组持仓历史
    position_history_bottom = [None] * ret_step  # 第0组（最差）
    position_history_top = [None] * ret_step  # 第seg_num-1组（最好）

    for t in range(time_length):
        # 提取当前时刻所有symbol的数据，shape: (N,) for each column
        current_data = {col: data[col][t, :] for col in input_columns}
        # logger.info("current_data: %s", current_data)

        # 一次性计算所有symbol的因子值，返回 shape: (N,)
        factor_values = factor_tree.update(current_data)
        # logger.info("factor_values: %s", factor_values)
        # TODO：之前计算是分开的，为什么现在又有问题:因为factor_tree的版本，需要修复

        # 获取当前时刻所有symbol的收益，shape: (N,)
        return_values = data["return"][t, :]

        # 计算 IC 和 Rank IC
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        if valid_mask.sum() < 100:  # 至少需要100个有效样本
            rank_ic = np.nan
            ic = np.nan
        else:
            valid_factor = factor_values[valid_mask]
            valid_return = return_values[valid_mask]
            if np.std(valid_factor) < 1e-8 or np.std(valid_return) < 1e-8:
                rank_ic = np.nan
                ic = np.nan
            else:
                rank_ic = scipy.stats.spearmanr(valid_factor, valid_return)[0]
                ic = np.corrcoef(valid_factor, valid_return)[0, 1]

        rankic_values.append(rank_ic)
        ic_values.append(ic)

        # 计算各分组收益
        if np.all(np.isnan(factor_values)) or np.all(np.isnan(return_values)):
            long_short_returns.append(np.nan)
            for seg_id in range(seg_num):
                seg_returns_dict[seg_id].append(np.nan)
            turnover_rates.append(np.nan)
            # 记录当前持仓（只记录头尾两组）
            position_history_bottom[t % ret_step] = None
            position_history_top[t % ret_step] = None
        else:
            # 按因子值从小到大排序
            sorted_idx = np.argsort(factor_values)

            # 分组：第0组是最差的（最小因子值），第seg_num-1组是最好的（最大因子值）
            seg_positions = {}
            seg_mean_returns = {}

            for seg_id in range(seg_num):
                start_idx = seg_id * seg_size
                end_idx = start_idx + seg_size if seg_id < seg_num - 1 else stock_count
                seg_idx = sorted_idx[start_idx:end_idx]
                seg_positions[seg_id] = set(seg_idx)

                # 计算该组的平均收益
                seg_ret_values = return_values[seg_idx]
                seg_mean = (
                    np.nanmean(seg_ret_values) if len(seg_ret_values) > 0 else 0.0
                )
                seg_mean_returns[seg_id] = seg_mean

            # 只计算头尾两组的换手率和手续费
            bottom_positions = seg_positions[0]  # 最差组
            top_positions = seg_positions[seg_num - 1]  # 最好组

            prev_bottom = position_history_bottom[t % ret_step]
            prev_top = position_history_top[t % ret_step]

            # 计算整体换手率（多空作为一个整体，因为都是等权）
            if prev_bottom is not None and prev_top is not None:
                # 计算需要平仓和开仓的总数量
                bottom_to_close = prev_bottom - bottom_positions
                bottom_to_open = bottom_positions - prev_bottom
                top_to_close = prev_top - top_positions
                top_to_open = top_positions - prev_top

                # 总换手数量
                total_to_close = len(bottom_to_close) + len(top_to_close)
                total_to_open = len(bottom_to_open) + len(top_to_open)

                # 总持仓数量
                total_positions = len(bottom_positions) + len(top_positions)

                # 换手率 = (平仓数 + 开仓数) / (2 * 总持仓数)
                turnover = (
                    (total_to_close + total_to_open) / (2 * total_positions)
                    if total_positions > 0
                    else 0.0
                )
            else:
                # 第一次建仓
                turnover = 1.0

            turnover_rates.append(turnover)

            # 手续费（只针对头尾两组）
            transaction_cost_top_bottom = turnover * fee_rate

            # 记录当前持仓（只记录头尾两组）
            position_history_bottom[t % ret_step] = bottom_positions
            position_history_top[t % ret_step] = top_positions

            # 1. 计算每个分组的收益（用于观察分析，不扣手续费）
            for seg_id in range(seg_num):
                seg_return_per_period = seg_mean_returns[seg_id] / ret_step
                seg_returns_dict[seg_id].append(seg_return_per_period)

            # 2. 计算多空策略收益（实际交易策略，扣除手续费）
            # 多空策略：做多最好组，做空最差组
            long_mean_per_period = (
                seg_mean_returns[seg_num - 1] - transaction_cost_top_bottom
            ) / ret_step
            short_mean_per_period = (
                -seg_mean_returns[0] - transaction_cost_top_bottom
            ) / ret_step
            # 多空收益 = 做多收益 + 做空收益
            long_short_returns.append(long_mean_per_period + short_mean_per_period)

    # 转换为 pandas Series
    rankic_series = pd.Series(rankic_values, index=index)
    ic_series = pd.Series(ic_values, index=index)
    long_short_series = pd.Series(long_short_returns, index=index)

    # 将各分组的收益转换为DataFrame，列名为分组编号
    seg_returns_df = pd.DataFrame(seg_returns_dict, index=index)

    # 换手率也转换为序列，保持与IC一致
    turnover_series = pd.Series(turnover_rates, index=index)

    return {
        "rankic_values": rankic_series,
        "ic_values": ic_series,
        "long_short_returns": long_short_series,
        "seg_returns": seg_returns_df,
        "turnover_rates": turnover_series,
    }


def evaluate_cs_factor_for_interval(
    symbols_df: pd.DataFrame,
    expression: str,
    input_columns: list[str],
    month: str,
    ret_frequency: str,
    frequency: str,
    delay_month: int = 0,
    fixed_symbols: list = None,
    seg_num: int = 10,
    fee_rate: float = 0.0005,
) -> dict:
    """
    对每个symbol单独计算其因子值，最后统一计算IC。

    与 evaluate_cs_factor_for_interval_upgrade 的区别：
    - 为每个symbol创建独立的 FactorTree（stock_count=1）
    - 而不是创建一个包含所有symbol的 FactorTree

    参数:
        symbols_df: 包含symbol和listing_date的DataFrame
        expression: 因子表达式，例如 "ts_mean(@close, 30)"
        input_columns: 输入特征列，例如 ["close", "volume"]
        month: 月份，例如 "202405"
        ret_frequency: 收益频率，例如 "1d"
        frequency: 时间频率，例如 "30m"
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 0)
        fixed_symbols: 固定标的池，如果提供则使用固定标的，否则动态更新
        seg_num: 分组数量 (默认: 10)
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)

    返回:
        dict: 包含 rankic_values, ic_values, long_short_returns, seg_returns, turnover_rates 等的字典
    """
    # 根据月份获取符合条件的symbols
    if fixed_symbols is not None:
        # 使用固定标的池
        symbols = fixed_symbols
    else:
        # 动态获取符合条件的symbols
        symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

    if not symbols or len(symbols) < 100:
        logger.warning(
            f"月份 {month} 符合条件的交易对数量不足100个 (当前: {len(symbols)})，跳过该月"
        )
        # 返回空结果
        return {
            "rankic_values": pd.Series([]),
            "ic_values": pd.Series([]),
            "long_short_returns": pd.Series([]),
            "seg_returns": pd.DataFrame([]),
            "turnover_rates": pd.Series([]),
        }

    logger.info(f"计算因子{expression}在{month}的IC值，交易对数量: {len(symbols)}")

    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # 1. 加载所有symbol的数据
    data_frames = {}
    for symbol in symbols:
        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=month,
            end_month=month,
            frequency=frequency,
            columns=(list(set(input_columns + ["close"]))),
            print_info=False,
        )
        df["return"] = df["close"].shift(-ret_step) / df["close"] - 1
        df.fillna(0, inplace=True)
        data_frames[symbol] = df

    # 2. 为每个symbol单独创建factor_tree，stock=1
    factor_trees = {}
    factor_values_dict = {}
    for symbol in symbols:
        factor_tree = ft.FactorTree(1)
        factor_tree.create_tree(expression)
        factor_trees[symbol] = factor_tree
        factor_values_dict[symbol] = []

    # 3. 统一对所有symbol的每个时刻计算因子值
    index = data_frames[symbols[0]].index
    for i in range(len(index)):
        for symbol in symbols:
            df = data_frames[symbol]
            # 构造当前时刻的输入数据，shape为(1,)
            current_data = {col: np.array([df[col].iloc[i]]) for col in input_columns}
            factor_value = factor_trees[symbol].update(current_data)
            # factor_value shape: (1,)
            factor_values_dict[symbol].append(factor_value[0])

    # 4. 构造因子值和收益的二维数组，shape=(时刻数, symbol数)
    factor_matrix = np.array(
        [factor_values_dict[symbol] for symbol in symbols]
    ).T  # shape: (T, N)
    return_matrix = np.array(
        [data_frames[symbol]["return"].values for symbol in symbols]
    ).T  # shape: (T, N)

    stock_count = len(symbols)
    time_length = len(index)

    # 5. 逐时刻计算IC和收益指标
    ic_values = []
    rankic_values = []
    long_short_returns = []
    # seg_returns_dict: key为分组编号(0到seg_num-1)，value为该组的收益列表
    seg_returns_dict = {i: [] for i in range(seg_num)}
    turnover_rates = []

    # 计算每组的大小
    seg_size = max(1, stock_count // seg_num)

    # 只维护头尾两组的持仓历史（用于计算换手率和手续费）
    # position_history[0] = 最差组持仓历史
    # position_history[seg_num-1] = 最好组持仓历史
    position_history_bottom = [None] * ret_step  # 第0组（最差）
    position_history_top = [None] * ret_step  # 第seg_num-1组（最好）

    for t in range(time_length):
        factor_values = factor_matrix[t]  # shape: (N,)
        return_values = return_matrix[t]  # shape: (N,)

        # 计算 IC 和 Rank IC
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        if valid_mask.sum() < 100:  # 至少需要100个有效样本
            rank_ic = np.nan
            ic = np.nan
        else:
            valid_factor = factor_values[valid_mask]
            valid_return = return_values[valid_mask]
            if np.std(valid_factor) < 1e-8 or np.std(valid_return) < 1e-8:
                rank_ic = np.nan
                ic = np.nan
            else:
                rank_ic = scipy.stats.spearmanr(valid_factor, valid_return)[0]
                ic = np.corrcoef(valid_factor, valid_return)[0, 1]

        rankic_values.append(rank_ic)
        ic_values.append(ic)

        # 计算各分组收益
        if np.all(np.isnan(factor_values)) or np.all(np.isnan(return_values)):
            long_short_returns.append(np.nan)
            for seg_id in range(seg_num):
                seg_returns_dict[seg_id].append(np.nan)
            turnover_rates.append(np.nan)
            # 记录当前持仓（只记录头尾两组）
            position_history_bottom[t % ret_step] = None
            position_history_top[t % ret_step] = None
        else:
            # 按因子值从小到大排序
            sorted_idx = np.argsort(factor_values)

            # 分组：第0组是最差的（最小因子值），第seg_num-1组是最好的（最大因子值）
            seg_positions = {}
            seg_mean_returns = {}

            for seg_id in range(seg_num):
                start_idx = seg_id * seg_size
                end_idx = start_idx + seg_size if seg_id < seg_num - 1 else stock_count
                seg_idx = sorted_idx[start_idx:end_idx]
                seg_positions[seg_id] = set(seg_idx)

                # 计算该组的平均收益
                seg_ret_values = return_values[seg_idx]
                seg_mean = (
                    np.nanmean(seg_ret_values) if len(seg_ret_values) > 0 else 0.0
                )
                seg_mean_returns[seg_id] = seg_mean

            # 只计算头尾两组的换手率和手续费
            bottom_positions = seg_positions[0]  # 最差组
            top_positions = seg_positions[seg_num - 1]  # 最好组

            prev_bottom = position_history_bottom[t % ret_step]
            prev_top = position_history_top[t % ret_step]

            # 计算整体换手率（多空作为一个整体，因为都是等权）
            if prev_bottom is not None and prev_top is not None:
                # 计算需要平仓和开仓的总数量
                bottom_to_close = prev_bottom - bottom_positions
                bottom_to_open = bottom_positions - prev_bottom
                top_to_close = prev_top - top_positions
                top_to_open = top_positions - prev_top

                # 总换手数量
                total_to_close = len(bottom_to_close) + len(top_to_close)
                total_to_open = len(bottom_to_open) + len(top_to_open)

                # 总持仓数量
                total_positions = len(bottom_positions) + len(top_positions)

                # 换手率 = (平仓数 + 开仓数) / (2 * 总持仓数)
                turnover = (
                    (total_to_close + total_to_open) / (2 * total_positions)
                    if total_positions > 0
                    else 0.0
                )
            else:
                # 第一次建仓
                turnover = 1.0

            turnover_rates.append(turnover)

            # 手续费（只针对头尾两组）
            transaction_cost_top_bottom = turnover * fee_rate

            # 记录当前持仓（只记录头尾两组）
            position_history_bottom[t % ret_step] = bottom_positions
            position_history_top[t % ret_step] = top_positions

            # 1. 计算每个分组的收益（用于观察分析，不扣手续费）
            for seg_id in range(seg_num):
                seg_return_per_period = seg_mean_returns[seg_id] / ret_step
                seg_returns_dict[seg_id].append(seg_return_per_period)

            # 2. 计算多空策略收益（实际交易策略，扣除手续费）
            # 多空策略：做多最好组，做空最差组
            long_mean_per_period = (
                seg_mean_returns[seg_num - 1] - transaction_cost_top_bottom
            ) / ret_step
            short_mean_per_period = (
                -seg_mean_returns[0] - transaction_cost_top_bottom
            ) / ret_step
            # 多空收益 = 做多收益 + 做空收益
            long_short_returns.append(long_mean_per_period + short_mean_per_period)

    # 转换为 pandas Series
    rankic_series = pd.Series(rankic_values, index=index)
    ic_series = pd.Series(ic_values, index=index)
    long_short_series = pd.Series(long_short_returns, index=index)

    # 将各分组的收益转换为DataFrame，列名为分组编号
    seg_returns_df = pd.DataFrame(seg_returns_dict, index=index)

    # 换手率也转换为序列，保持与IC一致
    turnover_series = pd.Series(turnover_rates, index=index)

    return {
        "rankic_values": rankic_series,
        "ic_values": ic_series,
        "long_short_returns": long_short_series,
        "seg_returns": seg_returns_df,
        "turnover_rates": turnover_series,
    }


def evaluate_cs_factor_parallel(
    symbols_df: pd.DataFrame,
    expression: str,
    input_columns: list[str],
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    delay_month: int = 0,
    parallel: bool = False,
    fixed_symbols: list = None,
    seg_num: int = 10,
    fee_rate: float = 0.0005,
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
        parallel: 是否并行处理
        seg_num: 分组数量 (默认: 10)
        fee_rate: 交易手续费率 (默认: 0.0005，即0.05%)
        fixed_symbols: 固定标的池，如果提供则使用固定标的，否则动态更新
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
                    evaluate_cs_factor_for_interval,
                    kwds=dict(
                        symbols_df=symbols_df,
                        expression=expression,
                        input_columns=input_columns,
                        ret_frequency=ret_frequency,
                        frequency=frequency,
                        month=month,
                        delay_month=delay_month,
                        fixed_symbols=fixed_symbols,
                        seg_num=seg_num,
                        fee_rate=fee_rate,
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
                result = evaluate_cs_factor_for_interval(
                    symbols_df=symbols_df,
                    expression=expression,
                    input_columns=input_columns,
                    ret_frequency=ret_frequency,
                    frequency=frequency,
                    month=month,
                    delay_month=delay_month,
                    fixed_symbols=fixed_symbols,
                    seg_num=seg_num,
                    fee_rate=fee_rate,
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
    delay_month: int = 3,
    force_bt: bool = False,
    parallel: bool = False,
    if_draw: bool = False,
    append_symbols: bool = True,
    test_start_month: str = None,
    test_end_month: str = None,
    seg_num: int = 10,
    fee_rate: float = 0.0000,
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

    返回:
        dict: 包含 IC、IR、各分组收益等指标的字典，如果使用测试集则包含 test_set 字段
    """

    start_ts = time.perf_counter()
    # logger.info(f"Testing performance of expression: {expression}")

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
        symbols_df=symbols_df,
        expression=expression,
        input_columns=input_columns,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        delay_month=delay_month,
        parallel=parallel,
        fixed_symbols=fixed_symbols,
        seg_num=seg_num,
        fee_rate=fee_rate,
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

    # TODO:换手率也应该是考察的一项，目前是没有手续费。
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
        },
    }

    # 添加测试集指标（如果有）
    if test_metrics is not None:
        metric["test_set"] = test_metrics

    # 计算 BTC 的收益率用于对比
    # Plot comprehensive analysis charts
    if if_draw:
        # 准备训练集数据
        train_data = {
            "long_short_returns": long_short_returns,
            "seg_returns": seg_returns_df,  # DataFrame with seg_num columns
        }

        plot_comprehensive_analysis(
            metric=metric,
            train_data=train_data,
            test_data=test_data_for_plot,
            output_dir=base_output_dir,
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
    test_start_month = "202504"
    test_end_month = "202509"
    fee_rate = 0.0000
    seg_num = 10
    delay_month = 3
    expression = "minus(ts_zscore((@high - @close) / (@high - @low), 30))"
    expression = "minus(ts_zscore(@close / ts_mean(@vwap, 20) - 1, 30))"
    # expression = "ts_mean(@large_cnt, 30) / ts_mean(@small_cnt, 30)"
    # expression = (
    #     "ts_corr(@amount, @ret_rv, 20) * ts_demean(@cnt_imb, 10) * ts_rank(@volume, 60)"
    # )
    # expression = "ts_rank(@volume, 60) * ts_zscore(@ret_oc, 10)"
    expression = (
        "minus(ts_corr(ts_ret(@close, 1), @amt_imb, 10) * ts_ema(@price_mom_30, 5))"
    )
    expression = "minus(ts_ema(ts_corr(@huge_buy_amt, @huge_sell_amt, 60), 30) * ts_zscore(@vwap_pos_60, 30) * ts_kurt(@ret_oc, 20))"
    expression = "minus(ts_mean(@large_cnt, 30) / ts_mean(@small_cnt, 30))"

    ret_frequency = "2h"
    symbol_file_path = config.binance_symbols_file_path
    # 选项1: 保存因子
    # save_factors(
    #     high_value_file=config.saved_factors_cs,
    #     all_file=config.all_llm_factors_cs,
    #     clean_file=True,
    # )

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
    result = evaluate_cs_factor(
        symbols_file_path=symbol_file_path,
        delay_month=delay_month,
        expression=expression,
        reason="test",
        seg_num=seg_num,
        fee_rate=fee_rate,
        start_month=start_month,
        end_month=end_month,
        test_start_month=test_start_month,
        test_end_month=test_end_month,
        frequency=config.frequency,
        ret_frequency=ret_frequency,
        force_bt=True,
        parallel=True,  # 默认使用并行处理
        if_draw=True,
        append_symbols=True,
    )
    if "error" in result:
        logger.error(f"测试结果: {result['error']}")
        exit(1)
    logger.info(f"测试结果: {result}")
