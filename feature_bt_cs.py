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
    ic_values: pd.Series,
    rankic_values: pd.Series,
    long_short_returns: pd.Series,
    long_top_returns: pd.Series,
    short_bottom_returns: pd.Series,
    ic: float,
    ic_std: float,
    ic_ir: float,
    sharpe_ratio: float,
    sortino_ratio: float,
    max_drawdown: float,
    max_drawdown_duration: float,
    calmar_ratio: float,
    annual_return: float,
    long_short_mean: float,
    return_std: float,
    return_skew: float,
    return_kurt: float,
    origin_expression: str,
    ret_frequency: str,
    frequency: str,
    output_dir: str,
    start_month: str,
    end_month: str,
) -> None:
    """
    Plot comprehensive analysis charts for factor backtesting.

    Args:
        ic_values: Time series of IC values
        rankic_values: Time series of Rank IC values
        long_short_returns: Time series of long-short returns
        long_top_returns: Time series of long returns
        short_bottom_returns: Time series of short returns
        btc_returns: Time series of BTC returns for comparison
        ic: Mean IC value
        ic_std: Standard deviation of IC
        ic_ir: IC Information Ratio
        sharpe_ratio: Sharpe ratio
        max_drawdown: Maximum drawdown
        calmar_ratio: Calmar ratio
        annual_return: Annualized return
        long_short_mean: Mean of long-short returns
        origin_expression: Original factor expression
        ret_frequency: Return frequency (e.g., "30m", "1h", "1d")
        frequency: Frequency (e.g., "30m", "1h", "1d")
        output_dir: Directory to save the chart
        start_month: Start month
        end_month: End month
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.gridspec import GridSpec

    # Create a large figure with GridSpec layout (2x2 symmetric layout)
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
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

    # 2. Long and Short Cumulative Returns (Top Right)
    ax2 = fig.add_subplot(gs[0, 1])
    long_top_pnl = long_top_returns.cumsum()
    short_bottom_pnl = short_bottom_returns.cumsum()
    ax2.plot(
        long_top_pnl.index,
        long_top_pnl.values,
        label="Long",
        color="#06A77D",
        linewidth=2,
    )
    ax2.plot(
        short_bottom_pnl.index,
        short_bottom_pnl.values,
        label="Short",
        color="#D45D79",
        linewidth=2,
    )
    # Add BTC returns
    if btc_returns is not None and len(btc_returns) > 0:
        btc_pnl = btc_returns.cumsum()
        ax2.plot(
            btc_pnl.index,
            btc_pnl.values,
            label="BTC",
            color="#F7931A",
            linewidth=2,
            alpha=0.7,
            linestyle="--",
        )
    ax2.set_xlabel("Date", fontsize=10)
    ax2.set_ylabel("Cumulative Return", fontsize=10)
    ax2.set_title(
        "Long vs Short vs BTC Cumulative Returns", fontsize=12, fontweight="bold"
    )
    ax2.legend(loc="best", fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 3. IC Distribution (Bottom Left)
    ax3 = fig.add_subplot(gs[1, 0])
    ic_clean = ic_values.dropna()
    ax3.hist(ic_clean.values, bins=50, color="#A23B72", alpha=0.7, edgecolor="black")
    ax3.axvline(x=ic, color="red", linestyle="--", linewidth=2, label=f"Mean: {ic:.4f}")
    ax3.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax3.set_xlabel("IC Value", fontsize=10)
    ax3.set_ylabel("Frequency", fontsize=10)
    ax3.set_title(
        f"IC Distribution (Mean={ic:.4f}, Std={ic_std:.4f})",
        fontsize=12,
        fontweight="bold",
    )
    ax3.legend(loc="best", fontsize=9)
    ax3.grid(True, alpha=0.3, axis="y")

    # 4. Returns Distribution (Bottom Right)
    ax4 = fig.add_subplot(gs[1, 1])

    # Plot returns distribution
    returns_clean = long_short_returns.dropna()
    ax4.hist(
        returns_clean.values, bins=50, color="#F18F01", alpha=0.7, edgecolor="black"
    )
    ax4.axvline(
        x=long_short_mean,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {long_short_mean:.6f}",
    )
    ax4.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax4.set_xlabel("Period Return", fontsize=10)
    ax4.set_ylabel("Frequency", fontsize=10)
    ax4.set_title("Long-Short Returns Distribution", fontsize=12, fontweight="bold")
    ax4.legend(loc="best", fontsize=9)
    ax4.grid(True, alpha=0.3, axis="y")

    # Add main title
    fig.suptitle(
        f"Factor Backtesting Comprehensive Analysis\n{origin_expression}",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    # Add statistics text below the title
    stats_text = (
        f"Sharpe: {sharpe_ratio:.4f} | "
        f"Sortino: {sortino_ratio:.4f} | "
        f"Annual Return: {annual_return:.4f} | "
        f"Max DD: {max_drawdown:.4f} | "
        f"DD Days: {abs(max_drawdown_duration):.0f} | "
        f"Calmar: {calmar_ratio:.4f} | "
        f"ICIR: {ic_ir:.4f}\n"
        f"Std: {return_std:.6f} | "
        f"Skew: {return_skew:.4f} | "
        f"Kurt: {return_kurt:.4f}"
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
            # if "large" in expression or "huge" in expression:
            #     return False
            annual_return = factor_data.get("annual_return", None)
            if not rankic or isnan(rankic) or not annual_return or isnan(annual_return):
                return False
            # 如果括号数目超过10
            if origin_expression.count("(") > 10:
                return False
            if ic < 0:
                return False
            if sharpe < 1.5:
                return False
            if abs(max_drawdown_duration) > 150:
                return False
            if calmar_ratio < 1.5:
                return False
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
                    row_data["reason"] = args.get("reason", "")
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
    df_high_value["abs_return"] = df_high_value["long_short_mean"].abs()
    df_high_value = df_high_value.sort_values("abs_return", ascending=False)
    df_high_value = df_high_value.drop("abs_return", axis=1)
    columns = [
        "ic",
        "icir",
        "rankic",
        "rankicir",
        "annual_return",
        "sharpe_ratio",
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
    symbols_file_path: str = config.symbols_file_path,
    delay_month: int = 3,
    parallel: bool = True,
    if_draw: bool = True,
    force_bt: bool = True,
    max_factors: int = None,
    only_negative_sharpe: bool = False,
):
    """
    重新运行保存在 CSV 文件中的因子

    Args:
        high_value_file: 保存因子的 CSV 文件路径
        symbols_file_path: symbols.csv文件路径
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 0)
        parallel: 是否并行处理
        if_draw: 是否绘制图表
        force_bt: 是否强制重新回测
        max_factors: 最多运行多少个因子，None 表示全部运行
        only_negative_sharpe: 是否只重新运行 sharpe < 0 的因子，并对表达式取反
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

    # 限制因子数量
    if max_factors is not None:
        df = df.head(max_factors)
        logger.info(f"Will rerun first {len(df)} factors")

    # 遍历每个因子并重新运行
    total = len(df)
    failed_count = 0
    success_count = 0

    for idx, row in df.iterrows():
        try:
            expression = row["expression"]
            if only_negative_sharpe:
                expression = "minus(" + expression + ")"
            reason = row.get("reason", "rerun")
            ret_frequency = row.get("ret_frequency", "1d")
            frequency = row.get("frequency", "30m")

            # 使用配置中的默认值
            start_month = config.start_month
            end_month = config.end_month

            logger.info(f"\n{'='*80}")
            logger.info(f"Rerunning factor {idx+1}/{total}")
            logger.info(f"Expression: {expression}")
            logger.info(f"Reason: {reason}")
            logger.info(f"Time range: {start_month} to {end_month}")
            logger.info(f"Frequency: {frequency}, Return frequency: {ret_frequency}")
            logger.info(f"{'='*80}")

            # 重新运行因子
            result = evaluate_cs_factor(
                symbols_file_path=symbols_file_path,
                expression=expression,
                reason=reason,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                ret_frequency=ret_frequency,
                delay_month=delay_month,
                force_bt=force_bt,
                parallel=parallel,
                if_draw=if_draw,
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
                    f"IC: {ic_str}, "
                    f"RankIC: {rankic_str}, "
                    f"Sharpe: {sharpe_str}, "
                    f"Annual Return: {annual_ret_str}"
                )
                success_count += 1

        except Exception as e:
            logger.error(f"Error rerunning factor {idx+1}: {e}")
            failed_count += 1
            continue

    logger.info(f"\n{'='*80}")
    logger.info(f"Rerun completed!")
    logger.info(f"Total: {total}, Success: {success_count}, Failed: {failed_count}")
    logger.info(f"{'='*80}")


def update_saved_factors_with_negative_sharpe_results(
    saved_factors_file: str,
    feature_bt_cs_dir: str = None,
):
    """
    更新 saved_factors_cs.csv，用取反后的因子结果替换掉 sharpe < 0 的因子

    具体步骤：
    1. 从 output/feature_bt_cs/ 目录中找到最新运行的带 minus() 的因子结果
    2. 去掉 minus() 得到原始表达式
    3. 从 saved_factors_cs.csv 中找到对应的 origin_expression
    4. 对 expression 和 origin_expression 都加上 minus()
    5. 删除 saved_factors_cs.csv 中 sharpe < 0 的因子
    6. 用新的取反后的因子结果替换

    Args:
        saved_factors_file: saved_factors_cs.csv 文件路径
        feature_bt_cs_dir: 因子回测结果目录，默认使用 config 中的路径
    """
    if feature_bt_cs_dir is None:
        feature_bt_cs_dir = os.path.join(config.outputdir, "feature_bt_cs")

    if not os.path.exists(saved_factors_file):
        logger.error(f"File {saved_factors_file} does not exist")
        return

    # 读取现有的 saved_factors_cs.csv
    df_saved = pd.read_csv(saved_factors_file)
    logger.info(f"Loaded {len(df_saved)} factors from {saved_factors_file}")

    # 找到 sharpe < 0 的因子
    negative_sharpe_factors = df_saved[df_saved["sharpe_ratio"] < 0].copy()
    logger.info(f"Found {len(negative_sharpe_factors)} factors with sharpe < 0")

    if len(negative_sharpe_factors) == 0:
        logger.info("No negative sharpe factors found, nothing to update")
        return

    # 创建一个字典，key 是原始表达式（不带minus），value 是原始的 origin_expression
    expr_to_origin = {}
    for _, row in negative_sharpe_factors.iterrows():
        expr = row["expression"]
        origin_expr = row["origin_expression"]
        expr_to_origin[expr] = origin_expr

    # 收集所有带 minus() 的新因子结果
    new_factors = []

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

                # 检查是否是带 minus() 的表达式
                if "args" in factor_data:
                    args = factor_data["args"]
                    expression = args.get("expression", "")

                    # 检查是否以 minus( 开头并以 ) 结尾
                    if expression.startswith("minus(") and expression.endswith(")"):
                        # 去掉外层的 minus()
                        original_expr = expression[6:-1]  # 去掉 "minus(" 和 ")"
                        print(original_expr)

                        # 检查这个原始表达式是否在我们要替换的列表中
                        if original_expr in expr_to_origin:
                            # 创建新的因子数据
                            row_data = {}

                            # 复制所有基础指标
                            for key, value in factor_data.items():
                                if key != "args":
                                    key = key.replace(" ", "_").lower().strip()
                                    row_data[key] = value

                            # 提取args中的特定字段
                            row_data["expression"] = f"minus({original_expr})"
                            row_data["origin_expression"] = (
                                f"minus({expr_to_origin[original_expr]})"
                            )
                            row_data["reason"] = args.get("reason", "")
                            row_data["frequency"] = args.get("frequency", "")
                            row_data["ret_frequency"] = args.get("ret_frequency", "")
                            row_data["symbol_num"] = args.get("symbol_num", 0)
                            row_data["save_time"] = dt.datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            )

                            new_factors.append(row_data)
                            logger.info(
                                f"Found reversed factor for: {original_expr[:50]}... "
                                f"(sharpe: {row_data.get('sharpe_ratio', 'N/A'):.4f})"
                            )

    logger.info(f"Found {len(new_factors)} new reversed factors")

    if len(new_factors) == 0:
        logger.warning("No new reversed factors found in output directory")
        return

    # 删除原来 sharpe < 0 的因子
    expressions_to_remove = set(negative_sharpe_factors["expression"].tolist())
    df_filtered = df_saved[~df_saved["expression"].isin(expressions_to_remove)].copy()
    logger.info(f"Removed {len(df_saved) - len(df_filtered)} negative sharpe factors")

    # 添加新的取反后的因子
    df_new = pd.DataFrame(new_factors)
    df_updated = pd.concat([df_filtered, df_new], ignore_index=True)

    # 按照 save_time 排序，保留最新的
    df_updated = df_updated.sort_values("save_time", ascending=False).drop_duplicates(
        subset=["expression"], keep="first"
    )

    # 按 abs(sharpe_ratio) 降序排序
    df_updated["abs_sharpe"] = df_updated["sharpe_ratio"].abs()
    df_updated = df_updated.sort_values("abs_sharpe", ascending=False)
    df_updated = df_updated.drop("abs_sharpe", axis=1)

    # 保存更新后的文件
    columns = [
        "ic",
        "icir",
        "rankic",
        "rankicir",
        "annual_return",
        "sharpe_ratio",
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

    # 确保所有列都存在
    for col in columns:
        if col not in df_updated.columns:
            df_updated[col] = ""

    df_updated.to_csv(
        saved_factors_file, columns=columns, index=False, encoding="utf-8"
    )

    logger.info(f"\n{'='*80}")
    logger.info(f"Successfully updated {saved_factors_file}")
    logger.info(f"Total factors: {len(df_updated)}")
    logger.info(f"Removed negative sharpe factors: {len(expressions_to_remove)}")
    logger.info(f"Added reversed factors: {len(new_factors)}")
    logger.info(f"{'='*80}")


def evaluate_cs_factor_for_interval_upgrade(
    symbols_df: pd.DataFrame,
    expression: str,
    input_columns: list[str],
    month: str,
    ret_frequency: str,
    frequency: str,
    delay_month: int = 0,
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

    返回:
        dict: 包含 rankic_values, ic_values, long_short_returns 等的字典
    """
    # 根据月份获取符合条件的symbols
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
    long_top_returns = []
    short_bottom_returns = []

    n_top = 20
    n_bottom = 20
    fee = 0.000

    for t in range(time_length):
        # 提取当前时刻所有symbol的数据，shape: (N,) for each column
        current_data = {col: data[col][t, :] for col in input_columns}
        # logger.info("current_data: %s", current_data)

        # 一次性计算所有symbol的因子值，返回 shape: (N,)
        factor_values = factor_tree.update(current_data)
        # logger.info("factor_values: %s", factor_values)
        # TODO：之前计算是分开的，为什么现在又有问题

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

        # 计算多空收益
        if np.all(np.isnan(factor_values)) or np.all(np.isnan(return_values)):
            long_short_returns.append(np.nan)
            long_top_returns.append(np.nan)
            short_bottom_returns.append(np.nan)
        else:
            # 按因子值排序
            sorted_idx = np.argsort(factor_values)
            top_idx = sorted_idx[-n_top:]
            bottom_idx = sorted_idx[:n_bottom]

            # 取对应的收益
            long_returns = return_values[top_idx]
            short_returns = return_values[bottom_idx]

            # 等权平均
            long_mean = np.nanmean(long_returns) if len(long_returns) > 0 else 0.0
            short_mean = np.nanmean(short_returns) if len(short_returns) > 0 else 0.0

            # 将 ret_step 期的收益平均分配为单个 frequency 期的收益
            long_mean_per_period = (long_mean - fee) / ret_step
            short_mean_per_period = (-short_mean - fee) / ret_step

            # 多头收益：做多高因子值标的
            long_return = long_mean_per_period
            # 空头收益：做空低因子值标的
            short_return = short_mean_per_period
            # 多空组合收益：多头50% + 空头50%
            long_short_return = (long_return + short_return) / 2

            long_top_returns.append(long_return)
            short_bottom_returns.append(short_return)
            long_short_returns.append(long_short_return)

    # 转换为 pandas Series
    rankic_series = pd.Series(rankic_values, index=index)
    ic_series = pd.Series(ic_values, index=index)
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


def evaluate_cs_factor_for_interval(
    symbols_df: pd.DataFrame,
    expression: str,
    input_columns: list[str],
    month: str,
    ret_frequency: str,
    frequency: str,
    delay_month: int = 0,
) -> dict:
    """
    对每个symbol单独计算其因子值，最后统一计算IC。
    """
    # 根据月份获取符合条件的symbols
    symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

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

        # 过滤掉NaN值
        valid_mask = ~(np.isnan(factor_row) | np.isnan(return_row))
        if valid_mask.sum() < 100:  # 至少需要100个有效样本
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

    # 计算多空收益，返回pd.Series，index为时间戳
    long_short_returns = []
    long_top_returns = []
    short_bottom_returns = []
    n_top = 20
    n_bottom = 20
    fee = 0.000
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
        # 将 ret_step 期的收益平均仓位为单个 frequency 期的收益
        # 比如如果 ret_step=48（1天），那么除以48得到每30分钟的收益
        long_mean_per_period = (long_mean - fee) / ret_step
        short_mean_per_period = (-short_mean - fee) / ret_step
        # 多头收益：做多高因子值标的
        long_return = long_mean_per_period
        # 空头收益：做空低因子值标的
        short_return = short_mean_per_period
        # 多空组合收益：多头50% + 空头50%，所以总收益要除以2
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
                    evaluate_cs_factor_for_interval,
                    kwds=dict(
                        symbols_df=symbols_df,
                        expression=expression,
                        input_columns=input_columns,
                        ret_frequency=ret_frequency,
                        frequency=frequency,
                        month=month,
                        delay_month=delay_month,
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
                    symbols_df=symbols_df,
                    expression=expression,
                    input_columns=input_columns,
                    ret_frequency=ret_frequency,
                    frequency=frequency,
                    month=month,
                    delay_month=delay_month,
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
    symbols_file_path: str,
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    delay_month: int = 3,
    force_bt: bool = False,
    parallel: bool = False,
    if_draw: bool = False,
) -> dict:
    """
    按照 interval_days 分段回测，计算 IC、IR等指标。

    参数:
        symbols_file_path: symbols.csv文件路径
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        reason: 因子逻辑说明
        start_month: 回测开始日期，例如 "202301"
        end_month: 回测结束日期，例如 "202312"
        frequency: 时间频率，例如 "5m"
        ret_frequency: 收益频率，例如 "1d"
        delay_month: 上市延迟月数，只回测上市超过delay_month之后的数据 (默认: 0)
        force_bt: 是否强制回测
        parallel: 是否并行处理
        if_draw: 是否绘图

    返回:
        dict: 包含 IC、IR等指标的字典
    """

    start_ts = time.perf_counter()
    # logger.info(f"Testing performance of expression: {expression}")

    # 加载symbols及其上市日期
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

    # 检查是否已经回测过
    if not force_bt:
        try:
            df = pd.read_csv(config.saved_factors_cs)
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
        symbols_df=symbols_df,
        expression=expression,
        input_columns=input_columns,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        delay_month=delay_month,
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
    long_top_mean = np.nanmean(long_top_returns)
    short_bottom_mean = np.nanmean(short_bottom_returns)
    long_short_std = np.nanstd(long_short_returns)

    elapse = time.perf_counter() - start_ts
    logger.info(
        f"Total time taken for backtest cs factor {expression}: {elapse:.2f} seconds"
    )

    # 计算 BTC 的收益率用于对比
    # Plot comprehensive analysis charts
    if if_draw and sharpe_ratio > 1.5:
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
            origin_expression=origin_expression,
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
            "symbol_num": len(symbols_df),  # 总的交易对数量
            "expression": expression,
            "origin_expression": origin_expression,
            "reason": reason,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "ret_frequency": ret_frequency,
            "delay_month": delay_month,
        },
    }

    # 序列化并保存结果
    metric = serialize_for_json(metric, decimals=6)

    # 保存到 JSON 文件
    with open(
        os.path.join(base_output_dir, "metrics.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metric, f, indent=4, ensure_ascii=False)

    logger.info(f"Results saved to {base_output_dir}")

    return metric


if __name__ == "__main__":

    # 选项1: 保存因子
    # save_factors(
    #     high_value_file=config.saved_factors_cs,
    #     all_file=config.all_factors_cs,
    #     clean_file=True,
    # )

    # 选项2: 重新运行保存的因子（negative sharpe）
    # rerun_saved_factors(
    #     high_value_file=config.saved_factors_cs,
    #     symbols=config.cs_symbols_240501_full,
    #     only_negative_sharpe=True,
    #     parallel=True,
    #     if_draw=True,
    #     force_bt=True,
    # )

    # 选项3: 更新保存的因子（用取反后的结果替换 negative sharpe 因子）
    # update_saved_factors_with_negative_sharpe_results(
    #     saved_factors_file=config.saved_factors_cs,
    # )

    # 选项4: 运行单个因子
    result = evaluate_cs_factor(
        symbols_file_path=config.symbols_file_path,
        delay_month=3,
        expression=config.expression,
        reason=config.reason,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
        force_bt=True,
        parallel=True,  # 默认使用并行处理
        if_draw=True,
    )
    if "error" in result:
        logger.error(f"测试结果: {result['error']}")
        exit(1)
    logger.info(f"测试结果: {result}")
