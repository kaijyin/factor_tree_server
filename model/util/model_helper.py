import os
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import logging
import sys
import glob
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# 将上层目录添加到模块搜索路径
sys.path.append("/home/yin/code/agent/factor_tree_server")
import config

logger = logging.getLogger(__name__)


def analyze_confidence_accuracy2(df, output_dir=None):
    """
    分析模型在不同置信度区间的信号(-1 or 1)的平均正确率
    按照信号数量等分为10个区间，每个区间包含10%的信号

    Args:
        df: 预测结果DataFrame，需包含predicted、actual、prob_class_0、prob_class_2列
        output_dir: 输出目录，如果指定则保存结果和图表

    Returns:
        DataFrame: 包含各置信度区间分析数据
    """

    # 检查必要的列是否存在
    required_cols = ["predicted", "actual", "prob_class_0", "prob_class_2"]
    if not all(col in df.columns for col in required_cols):
        logger.error(f"数据缺少必要列: {required_cols}")
        return None

    # 只选择有信号(-1或1)的行
    signal_df = df[df["predicted"].isin([-1, 1])].copy()

    #  根据预测信号选择对应的置信度
    signal_df["confidence"] = signal_df.apply(
        lambda row: (
            row["prob_class_0"] if row["predicted"] == -1 else row["prob_class_2"]
        ),
        axis=1,
    )

    # 添加是否预测正确的列
    signal_df["is_correct"] = signal_df["predicted"] == signal_df["actual"]

    # 分别处理多头和空头信号
    long_signals = signal_df[signal_df["predicted"] == 1].copy()
    short_signals = signal_df[signal_df["predicted"] == -1].copy()

    def analyze_signal_direction(signals_df, direction_name):
        """分析单个方向的信号"""
        if len(signals_df) == 0:
            return pd.DataFrame()

        # 按置信度排序
        signals_df = signals_df.sort_values("confidence")

        # 计算每个区间的大小（10%的信号数量）
        total_signals = len(signals_df)
        bin_size = total_signals // 100

        stats = []
        for i in range(100):
            start_idx = i * bin_size
            if i == 99:  # 最后一个区间包含所有剩余信号
                end_idx = total_signals
            else:
                end_idx = (i + 1) * bin_size

            bin_df = signals_df.iloc[start_idx:end_idx]

            if len(bin_df) == 0:
                continue

            # 计算区间的置信度范围
            min_conf = bin_df["confidence"].min()
            max_conf = bin_df["confidence"].max()
            avg_conf = bin_df["confidence"].mean()

            # 计算正确率
            correct_count = bin_df["is_correct"].sum()
            total_count = len(bin_df)
            accuracy = correct_count / total_count if total_count > 0 else 0

            stats.append(
                {
                    "区间": f"第{i+1}组",
                    "置信度范围": f"{min_conf:.3f}-{max_conf:.3f}",
                    "平均置信度": avg_conf,
                    "信号总数": total_count,
                    "正确数": correct_count,
                    "正确率": accuracy,
                    "方向": direction_name,
                }
            )

        return pd.DataFrame(stats)

    # 分析多头和空头信号
    long_stats = analyze_signal_direction(long_signals, "多头")
    short_stats = analyze_signal_direction(short_signals, "空头")

    # 合并结果
    all_stats = []
    if not long_stats.empty:
        all_stats.append(long_stats)
    if not short_stats.empty:
        all_stats.append(short_stats)

    if not all_stats:
        logger.warning("没有足够的信号数据进行分析")
        return None

    result_df = pd.concat(all_stats, ignore_index=True)

    # 打印结果
    logger.info("\n置信度分组分析结果:")
    for direction in ["多头", "空头"]:
        direction_stats = result_df[result_df["方向"] == direction]
        if not direction_stats.empty:
            logger.info(f"\n{direction}信号分析:")
            for _, row in direction_stats.iterrows():
                logger.info(
                    f"{row['区间']}: 置信度{row['置信度范围']}, "
                    f"平均置信度{row['平均置信度']:.3f}, "
                    f"信号数{row['信号总数']}, "
                    f"正确率{row['正确率']:.2%}"
                )

    # 如果指定了输出目录，绘制图表
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 保存CSV结果
        csv_path = os.path.join(output_dir, "confidence_accuracy_by_deciles.csv")
        result_df.to_csv(csv_path, index=False)

        # 创建可视化图表
        from matplotlib import rcParams

        rcParams["font.family"] = "sans-serif"
        rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "Microsoft YaHei",
        ]

        # 创建上下两个子图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

        # 多头信号图表
        if not long_stats.empty:
            bars1 = ax1.bar(
                range(len(long_stats)),
                long_stats["正确率"],
                alpha=0.7,
                color="green",
                label="多头信号正确率",
            )

            # 添加数据标签
            for i, (bar, row) in enumerate(zip(bars1, long_stats.itertuples())):
                height = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.02,
                    f"{height:.2f}\n({row.信号总数}个)\n{row.平均置信度:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

            ax1.set_title("多头信号在不同置信度组的预测准确率", fontsize=14)
            ax1.set_xlabel("置信度分组 (按信号数量等分)", fontsize=12)
            ax1.set_ylabel("正确率", fontsize=12)
            ax1.set_xticks(range(len(long_stats)))
            ax1.set_xticklabels([f"第{i+1}组\n(低→高)" for i in range(len(long_stats))])
            ax1.set_ylim(0, 1.05)
            ax1.axhline(
                y=0.5, color="gray", linestyle="--", alpha=0.7, label="随机基准(50%)"
            )
            ax1.grid(True, linestyle="--", alpha=0.6)
            ax1.legend()

        # 空头信号图表
        if not short_stats.empty:
            bars2 = ax2.bar(
                range(len(short_stats)),
                short_stats["正确率"],
                alpha=0.7,
                color="red",
                label="空头信号正确率",
            )

            # 添加数据标签
            for i, (bar, row) in enumerate(zip(bars2, short_stats.itertuples())):
                height = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.02,
                    f"{height:.2f}\n({row.信号总数}个)\n{row.平均置信度:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

            ax2.set_title("空头信号在不同置信度组的预测准确率", fontsize=14)
            ax2.set_xlabel("置信度分组 (按信号数量等分)", fontsize=12)
            ax2.set_ylabel("正确率", fontsize=12)
            ax2.set_xticks(range(len(short_stats)))
            ax2.set_xticklabels(
                [f"第{i+1}组\n(低→高)" for i in range(len(short_stats))]
            )
            ax2.set_ylim(0, 1.05)
            ax2.axhline(
                y=0.5, color="gray", linestyle="--", alpha=0.7, label="随机基准(50%)"
            )
            ax2.grid(True, linestyle="--", alpha=0.6)
            ax2.legend()

        plt.tight_layout()

        # 保存图表
        plt.savefig(
            os.path.join(output_dir, "confidence_accuracy_deciles.png"), dpi=300
        )
        plt.close()

        logger.info(f"置信度分组分析结果已保存到: {output_dir}")

    return result_df


def process_single_day_binary2(day_df, transaction_cost=0.0005):
    """
    处理单天的二分类交易数据，信号为1表示多头，信号为0表示空头
    置信度超过阈值就朝预测方向开仓，持仓30分钟自动平仓，不设置止盈止损

    新增限制条件：
    1. 开仓时间间隔要超过min_signal_interval
    2. 加仓要求当前持仓盈利大于min_additional_return

    Args:
        day_df: 单天的DataFrame数据
        transaction_cost: 交易成本（单边）

    Returns:
        处理后的当天结果DataFrame和交易统计信息
    """
    # 复制DataFrame以避免修改原始数据
    df = day_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.reset_index(drop=True)

    # 初始化列
    df["active_positions"] = 0  # 活跃仓位数量
    df["trade_return"] = 0.0  # 该时间点的交易收益率
    df["trade_cost"] = 0.0  # 该时间点的交易成本
    df["signal_confidence"] = 0.0  # 信号置信度

    # 活跃仓位列表，每个仓位是一个字典
    active_positions = []

    # 用于统计的变量
    total_closed_positions = 0
    total_winning_trades = 0
    total_losing_trades = 0
    winning_returns = []
    losing_returns = []

    long_signals = 0  # 做多信号计数
    short_signals = 0  # 做空信号计数

    trade_entries = []  # 记录交易记录: (时间, 价格, 信号方向, 动作, 收益率)

    # 新增：记录最后一次交易时间，用于控制开仓间隔
    last_trade_time = None

    # 遍历时间点模拟交易
    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        signal = df.iloc[i]["predicted"]  # 1=做多, 0=做空

        # 统计信号
        if signal == 1:
            long_signals += 1
        elif signal == 0:
            short_signals += 1

        # 检查置信度是否达到阈值
        has_confidence = True
        current_confidence = 0.0

        if "prob_negative" in df.columns and "prob_positive" in df.columns:
            prob_negative = df.iloc[i]["prob_negative"]  # 做空概率
            prob_positive = df.iloc[i]["prob_positive"]  # 做多概率

            if signal == 0:  # 做空信号
                current_confidence = prob_negative
                if (
                    prob_negative < config.min_probability
                    or prob_negative > config.max_probability
                ):
                    has_confidence = False
            else:  # 做多信号
                current_confidence = prob_positive
                if (
                    prob_positive < config.min_probability
                    or prob_positive > config.max_probability
                ):
                    has_confidence = False

            df.loc[i, "signal_confidence"] = current_confidence

        # 1. 检查信号是否可以开仓
        if has_confidence:
            # 根据信号方向确定仓位方向
            position_direction = 1 if signal == 1 else -1

            # 检查是否已有相同方向的仓位
            same_direction_positions = [
                pos
                for pos in active_positions
                if pos["direction"] == position_direction
            ]

            should_open_position = False

            if not same_direction_positions:
                # 没有相同方向的仓位，检查开仓时间间隔
                if (
                    last_trade_time is None
                    or (current_time - last_trade_time).total_seconds() / 60
                    >= config.min_signal_interval
                ):
                    should_open_position = True
            else:
                # 已有相同方向的仓位，检查加仓条件
                # 计算现有仓位的平均盈利
                total_profit = 0
                for pos in same_direction_positions:
                    if pos["direction"] == 1:  # 多头
                        profit = (current_price / pos["entry_price"]) - 1
                    else:  # 空头
                        profit = 1 - (current_price / pos["entry_price"])
                    total_profit += profit

                avg_profit = total_profit / len(same_direction_positions)

                # 检查加仓条件：平均盈利大于阈值且距离最后一次开仓时间足够
                if avg_profit > config.min_additional_return:
                    # 找到最后一次同方向开仓时间
                    last_same_direction_time = max(
                        pos["entry_time"] for pos in same_direction_positions
                    )

                    if (
                        current_time - last_same_direction_time
                    ).total_seconds() / 60 >= config.min_signal_interval:
                        should_open_position = True

            # 执行开仓
            if should_open_position:
                new_position = {
                    "direction": position_direction,  # 1=多头, -1=空头
                    "entry_price": current_price,
                    "entry_time": current_time,
                    "confidence": current_confidence,
                    "position_id": len(active_positions),  # 唯一标识符
                }
                active_positions.append(new_position)

                # 记录交易成本
                df.loc[i, "trade_cost"] += transaction_cost
                # 记录实际开仓信号
                trade_entries.append(
                    (current_time, current_price, position_direction, "open", 0)
                )
                # 更新最后交易时间
                last_trade_time = current_time

        # 2. 更新仓位计数
        df.loc[i, "active_positions"] = len(active_positions)

        # 3. 检查每个活跃仓位是否需要平仓（30分钟自动平仓）
        closed_positions = []

        for pos_idx, position in enumerate(active_positions):
            # 计算持仓时间（分钟）
            holding_time = (current_time - position["entry_time"]).total_seconds() / 60

            # 检查平仓条件
            close_position = False
            reason = ""

            # a. 持仓30分钟自动平仓
            if holding_time >= 30:
                close_position = True
                reason = "30分钟自动平仓"

            # b. 强制日内平仓 - 当前时点是当天最后一个时间点
            elif i == len(df) - 1:
                close_position = True
                reason = "日内强制平仓"

            # 执行平仓
            if close_position:
                # 计算收益率
                if position["direction"] == 1:  # 多头
                    price_return = (current_price / position["entry_price"]) - 1
                else:  # 空头
                    price_return = 1 - (current_price / position["entry_price"])

                # 计算交易收益和成本
                trade_return = price_return - transaction_cost

                # 记录平仓信号，添加收益率信息
                trade_entries.append(
                    (
                        current_time,
                        current_price,
                        position["direction"],
                        "close",
                        trade_return,
                    )
                )

                # 记录交易结果
                position["exit_price"] = current_price
                position["exit_time"] = current_time
                position["return"] = trade_return
                position["reason"] = reason

                # 更新统计数据
                total_closed_positions += 1
                if trade_return > 0:
                    total_winning_trades += 1
                    winning_returns.append(trade_return)
                else:
                    total_losing_trades += 1
                    losing_returns.append(trade_return)

                # 记录平仓信息
                df.loc[i, "trade_return"] += trade_return
                df.loc[i, "trade_cost"] += transaction_cost

                # 标记要删除的位置
                closed_positions.append(pos_idx)

                # 更新最后交易时间
                last_trade_time = current_time

        # 从活跃仓位中移除已平仓的位置（从大到小排序，避免索引问题）
        for idx in sorted(closed_positions, reverse=True):
            del active_positions[idx]

    total_trades = total_closed_positions

    # 计算当天累积收益
    df["strategy_return"] = df["trade_return"]
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1

    # 计算基准收益（买入持有）
    df["period_return"] = df["actual_close"].pct_change(fill_method=None).fillna(0)
    df["cum_actual"] = (1 + df["period_return"]).cumprod() - 1

    # 计算当天交易统计
    stats = {
        "long_signals": long_signals,
        "short_signals": short_signals,
        "date": df["timestamp"].dt.date.iloc[0],
        "total_trades": total_trades,
        "win_trades": total_winning_trades,
        "loss_trades": total_losing_trades,
        "avg_win": np.mean(winning_returns) if winning_returns else 0,
        "avg_loss": np.mean(losing_returns) if losing_returns else 0,
        "daily_return": df["cum_strategy"].iloc[-1] if len(df) > 0 else 0,
        "benchmark_return": df["cum_actual"].iloc[-1] if len(df) > 0 else 0,
        "max_positions": df["active_positions"].max(),
        "trade_entries": trade_entries,
        "reason_30分钟自动平仓": sum(
            1 for entry in trade_entries if len(entry) > 4 and entry[3] == "close"
        ),
    }

    return df, stats


def analyze_binary_confidence_accuracy(df, output_dir=None):
    """
    分析二分类模型在不同置信度区间的信号准确率和平均收益率
    模型输出：1=做多信号，0=做空信号

    Args:
        df: 预测结果DataFrame，需包含predicted、actual、actual_return、prob_negative、prob_positive列
        output_dir: 输出目录，如果指定则保存结果和图表

    Returns:
        DataFrame: 包含各置信度区间分析数据
    """

    # 检查必要的列是否存在
    required_cols = [
        "predicted",
        "actual",
        "actual_return",
        "prob_negative",
        "prob_positive",
    ]
    if not all(col in df.columns for col in required_cols):
        logger.error(f"数据缺少必要列: {required_cols}")
        return None

    # 创建副本避免修改原始数据
    signal_df = df.copy()

    # 添加置信度列 - 根据预测信号选择对应的置信度
    signal_df["confidence"] = signal_df.apply(
        lambda row: (
            row["prob_negative"] if row["predicted"] == 0 else row["prob_positive"]
        ),
        axis=1,
    )

    # 修改正确率计算逻辑（二分类版本）
    def calculate_correct_prediction(row):
        """
        计算预测是否正确（二分类版本）
        规则：
        1. 预测信号 = 实际信号：正确
        2. 预测信号 != 实际信号：通过actual_return判断
           - 预测做多(1)且actual_return > 0：正确
           - 预测做空(0)且actual_return < 0：正确
           - 其他情况：错误
        """
        predicted = row["predicted"]
        actual = row["actual"]

        # 直接匹配
        if predicted == actual:
            return True

        return False

    # 计算模拟收益率的逻辑（二分类版本）
    def calculate_simulated_return(row):
        """
        计算模拟收益率（二分类版本）
        """
        predicted = row["predicted"]
        actual_return = (
            row["actual_return"] if predicted == 1 else -row["actual_return"]
        )

        return actual_return

    # 新增：计算预测结果分类（二分类版本）
    def classify_prediction_result(row):
        """
        分类预测结果（二分类版本）：
        1. correct: 预测正确
        2. opposite: 预测错误
        """
        is_correct = calculate_correct_prediction(row)
        return "correct" if is_correct else "opposite"

    # 应用计算函数
    signal_df["is_correct"] = signal_df.apply(calculate_correct_prediction, axis=1)
    signal_df["simulated_return"] = signal_df.apply(calculate_simulated_return, axis=1)
    signal_df["prediction_result"] = signal_df.apply(classify_prediction_result, axis=1)

    # 分别处理做多和做空信号
    long_signals = signal_df[signal_df["predicted"] == 1].copy()
    short_signals = signal_df[signal_df["predicted"] == 0].copy()

    # 定义100个置信度区间，每个区间1%
    bins = np.linspace(0, 1, 501)  # [0, 0.01, 0.02, ..., 1.0]
    labels = [
        f"{int(500*low)}-{int(500*high)}%" for low, high in zip(bins[:-1], bins[1:])
    ]

    def analyze_signal_direction(signals_df, direction_name):
        """分析单个方向的信号"""
        if len(signals_df) == 0:
            return pd.DataFrame()

        # 给每行数据分配置信度区间
        signals_df["conf_bin"] = pd.cut(
            signals_df["confidence"], bins=bins, labels=labels, include_lowest=True
        )

        # 按区间统计结果
        stats = []
        for conf_bin in labels:
            bin_df = signals_df[signals_df["conf_bin"] == conf_bin]
            total_count = len(bin_df)

            if total_count == 0:
                stats.append(
                    {
                        "置信度区间": conf_bin,
                        "信号总数": 0,
                        "正确率": float("nan"),
                        "平均收益率": float("nan"),
                        "实际正确比例": float("nan"),
                        "预测错误比例": float("nan"),
                        "方向": direction_name,
                    }
                )
                continue

            # 计算正确率
            correct_count = bin_df["is_correct"].sum()
            accuracy = correct_count / total_count

            # 计算平均收益率
            avg_return = bin_df["simulated_return"].mean()

            # 计算预测结果的比例（二分类只有正确和错误两种）
            result_counts = bin_df["prediction_result"].value_counts()
            correct_ratio = result_counts.get("correct", 0) / total_count
            opposite_ratio = result_counts.get("opposite", 0) / total_count

            stats.append(
                {
                    "置信度区间": conf_bin,
                    "信号总数": total_count,
                    "正确数": correct_count,
                    "正确率": accuracy,
                    "平均收益率": avg_return,
                    "实际正确比例": correct_ratio,
                    "预测错误比例": opposite_ratio,
                    "方向": direction_name,
                }
            )

        return pd.DataFrame(stats)

    # 分析做多和做空信号
    long_stats = analyze_signal_direction(long_signals, "做多")
    short_stats = analyze_signal_direction(short_signals, "做空")

    # 合并结果
    all_stats = []
    if not long_stats.empty:
        all_stats.append(long_stats)
    if not short_stats.empty:
        all_stats.append(short_stats)

    if not all_stats:
        logger.warning("没有足够的信号数据进行分析")
        return None

    result_df = pd.concat(all_stats, ignore_index=True)

    # 打印结果
    logger.info("\n二分类置信度区间分析结果:")
    for direction in ["做多", "做空"]:
        direction_stats = result_df[result_df["方向"] == direction]
        if not direction_stats.empty:
            logger.info(f"\n{direction}信号分析:")
            for _, row in direction_stats.iterrows():
                if np.isnan(row["正确率"]):
                    logger.info(f"{row['置信度区间']}: 无信号")
                    continue
                logger.info(
                    f"{row['置信度区间']}: 总数={row['信号总数']}, "
                    f"正确率={row['正确率']:.2%}, "
                    f"平均收益率={row['平均收益率']:.4f}, "
                    f"实际正确={row['实际正确比例']:.2%}, "
                    f"预测错误={row['预测错误比例']:.2%}"
                )

    # 如果指定了输出目录，绘制图表
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 保存CSV结果
        csv_path = os.path.join(output_dir, "binary_confidence_accuracy.csv")
        result_df.to_csv(csv_path, index=False)

        # 创建可视化图表
        from matplotlib import rcParams

        rcParams["font.family"] = "sans-serif"
        rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "Microsoft YaHei",
        ]

        # 创建做多信号图表
        if not long_stats.empty:
            # 过滤掉没有信号的区间
            long_data = long_stats[long_stats["信号总数"] > 0].copy()

            if not long_data.empty:
                # 创建做多信号的3个子图
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8))

                # 正确率图表
                bars1 = ax1.bar(
                    range(len(long_data)),
                    long_data["正确率"],
                    alpha=0.7,
                    color="green",
                    label="做多信号正确率",
                )

                for i, (bar, row) in enumerate(zip(bars1, long_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax1.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.02,
                            f"{height:.2f}\n({row.信号总数}个)",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax1.set_title("做多信号在不同置信度区间的预测准确率", fontsize=14)
                ax1.set_xlabel("置信度区间", fontsize=12)
                ax1.set_ylabel("正确率", fontsize=12)
                ax1.set_xticks(range(len(long_data)))
                ax1.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax1.set_ylim(0, 1.05)
                ax1.axhline(
                    y=0.5,
                    color="gray",
                    linestyle="--",
                    alpha=0.7,
                    label="随机基准(50%)",
                )
                ax1.grid(True, linestyle="--", alpha=0.6)
                ax1.legend()

                # 平均收益率图表
                bars2 = ax2.bar(
                    range(len(long_data)),
                    long_data["平均收益率"],
                    alpha=0.7,
                    color="darkgreen",
                    label="做多信号平均收益率",
                )

                for i, (bar, row) in enumerate(zip(bars2, long_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax2.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.001,
                            f"{height:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax2.set_title("做多信号在不同置信度区间的平均收益率", fontsize=14)
                ax2.set_xlabel("置信度区间", fontsize=12)
                ax2.set_ylabel("平均收益率", fontsize=12)
                ax2.set_xticks(range(len(long_data)))
                ax2.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax2.axhline(
                    y=0, color="gray", linestyle="--", alpha=0.7, label="盈亏平衡"
                )
                ax2.grid(True, linestyle="--", alpha=0.6)
                ax2.legend()

                # 预测结果分布图表
                x = np.arange(len(long_data))
                width = 0.35

                bars3_1 = ax3.bar(
                    x - width / 2,
                    long_data["实际正确比例"],
                    width,
                    alpha=0.7,
                    color="green",
                    label="预测正确",
                )
                bars3_2 = ax3.bar(
                    x + width / 2,
                    long_data["预测错误比例"],
                    width,
                    alpha=0.7,
                    color="red",
                    label="预测错误",
                )

                # 添加数据标签
                for bars in [bars3_1, bars3_2]:
                    for bar in bars:
                        height = bar.get_height()
                        if not np.isnan(height) and height > 0.05:
                            ax3.text(
                                bar.get_x() + bar.get_width() / 2,
                                height + 0.01,
                                f"{height:.2f}",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                            )

                ax3.set_title("做多信号预测结果分布", fontsize=14)
                ax3.set_xlabel("置信度区间", fontsize=12)
                ax3.set_ylabel("比例", fontsize=12)
                ax3.set_xticks(x)
                ax3.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax3.set_ylim(0, 1.05)
                ax3.grid(True, linestyle="--", alpha=0.6)
                ax3.legend()

                plt.tight_layout()
                plt.savefig(
                    os.path.join(output_dir, "binary_confidence_accuracy_long.png"),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close()

        # 创建做空信号图表
        if not short_stats.empty:
            # 过滤掉没有信号的区间
            short_data = short_stats[short_stats["信号总数"] > 0].copy()

            if not short_data.empty:
                # 创建做空信号的3个子图
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8))

                # 正确率图表
                bars1 = ax1.bar(
                    range(len(short_data)),
                    short_data["正确率"],
                    alpha=0.7,
                    color="red",
                    label="做空信号正确率",
                )

                for i, (bar, row) in enumerate(zip(bars1, short_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax1.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.02,
                            f"{height:.2f}\n({row.信号总数}个)",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax1.set_title("做空信号在不同置信度区间的预测准确率", fontsize=14)
                ax1.set_xlabel("置信度区间", fontsize=12)
                ax1.set_ylabel("正确率", fontsize=12)
                ax1.set_xticks(range(len(short_data)))
                ax1.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax1.set_ylim(0, 1.05)
                ax1.axhline(
                    y=0.5,
                    color="gray",
                    linestyle="--",
                    alpha=0.7,
                    label="随机基准(50%)",
                )
                ax1.grid(True, linestyle="--", alpha=0.6)
                ax1.legend()

                # 平均收益率图表
                bars2 = ax2.bar(
                    range(len(short_data)),
                    short_data["平均收益率"],
                    alpha=0.7,
                    color="darkred",
                    label="做空信号平均收益率",
                )

                for i, (bar, row) in enumerate(zip(bars2, short_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax2.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.001,
                            f"{height:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax2.set_title("做空信号在不同置信度区间的平均收益率", fontsize=14)
                ax2.set_xlabel("置信度区间", fontsize=12)
                ax2.set_ylabel("平均收益率", fontsize=12)
                ax2.set_xticks(range(len(short_data)))
                ax2.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax2.axhline(
                    y=0, color="gray", linestyle="--", alpha=0.7, label="盈亏平衡"
                )
                ax2.grid(True, linestyle="--", alpha=0.6)
                ax2.legend()

                # 预测结果分布图表
                x = np.arange(len(short_data))
                width = 0.35

                bars3_1 = ax3.bar(
                    x - width / 2,
                    short_data["实际正确比例"],
                    width,
                    alpha=0.7,
                    color="green",
                    label="预测正确",
                )
                bars3_2 = ax3.bar(
                    x + width / 2,
                    short_data["预测错误比例"],
                    width,
                    alpha=0.7,
                    color="red",
                    label="预测错误",
                )

                # 添加数据标签
                for bars in [bars3_1, bars3_2]:
                    for bar in bars:
                        height = bar.get_height()
                        if not np.isnan(height) and height > 0.05:
                            ax3.text(
                                bar.get_x() + bar.get_width() / 2,
                                height + 0.01,
                                f"{height:.2f}",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                            )

                ax3.set_title("做空信号预测结果分布", fontsize=14)
                ax3.set_xlabel("置信度区间", fontsize=12)
                ax3.set_ylabel("比例", fontsize=12)
                ax3.set_xticks(x)
                ax3.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax3.set_ylim(0, 1.05)
                ax3.grid(True, linestyle="--", alpha=0.6)
                ax3.legend()

                plt.tight_layout()
                plt.savefig(
                    os.path.join(output_dir, "binary_confidence_accuracy_short.png"),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close()

        # 创建综合对比图表
        if not long_stats.empty and not short_stats.empty:
            long_data = long_stats[long_stats["信号总数"] > 0].copy()
            short_data = short_stats[short_stats["信号总数"] > 0].copy()

            if not long_data.empty and not short_data.empty:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

                # 正确率对比
                x_long = np.arange(len(long_data))
                x_short = np.arange(len(short_data))

                ax1.bar(
                    x_long - 0.2,
                    long_data["正确率"],
                    0.4,
                    alpha=0.7,
                    color="green",
                    label="做多信号",
                )
                ax1.bar(
                    x_short + 0.2,
                    short_data["正确率"],
                    0.4,
                    alpha=0.7,
                    color="red",
                    label="做空信号",
                )

                ax1.set_title("做多vs做空信号正确率对比", fontsize=14)
                ax1.set_xlabel("置信度区间", fontsize=12)
                ax1.set_ylabel("正确率", fontsize=12)
                ax1.axhline(
                    y=0.5,
                    color="gray",
                    linestyle="--",
                    alpha=0.7,
                    label="随机基准(50%)",
                )
                ax1.grid(True, linestyle="--", alpha=0.6)
                ax1.legend()

                # 平均收益率对比
                ax2.bar(
                    x_long - 0.2,
                    long_data["平均收益率"],
                    0.4,
                    alpha=0.7,
                    color="darkgreen",
                    label="做多信号",
                )
                ax2.bar(
                    x_short + 0.2,
                    short_data["平均收益率"],
                    0.4,
                    alpha=0.7,
                    color="darkred",
                    label="做空信号",
                )

                ax2.set_title("做多vs做空信号平均收益率对比", fontsize=14)
                ax2.set_xlabel("置信度区间", fontsize=12)
                ax2.set_ylabel("平均收益率", fontsize=12)
                ax2.axhline(
                    y=0, color="gray", linestyle="--", alpha=0.7, label="盈亏平衡"
                )
                ax2.grid(True, linestyle="--", alpha=0.6)
                ax2.legend()

                plt.tight_layout()
                plt.savefig(
                    os.path.join(
                        output_dir, "binary_confidence_accuracy_comparison.png"
                    ),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close()

        logger.info(f"二分类置信度区间分析结果已保存到: {output_dir}")

    return result_df


def analyze_confidence_accuracy(df, output_dir=None):
    """
    分析模型在不同置信度区间的信号(-1 or 1)的平均正确率和平均收益率
    空头和多头信号分别保存为独立的图表
    新增：在每个置信度下分析预测信号的实际正确比例、预测为0的比例、预测相反的比例

    Args:
        df: 预测结果DataFrame，需包含predicted、actual、prob_class_0、prob_class_2列
        output_dir: 输出目录，如果指定则保存结果和图表

    Returns:
        DataFrame: 包含各置信度区间分析数据
    """

    # 检查必要的列是否存在
    required_cols = [
        "predicted",
        "actual",
        "actual_return",
        "prob_class_0",
        "prob_class_2",
    ]
    if not all(col in df.columns for col in required_cols):
        logger.error(f"数据缺少必要列: {required_cols}")
        return None

    # 只选择有信号(-1或1)的行
    signal_df = df[df["predicted"].isin([-1, 1])].copy()

    # 添加置信度列 - 根据预测信号选择对应的置信度
    signal_df["confidence"] = signal_df.apply(
        lambda row: (
            row["prob_class_0"] if row["predicted"] == -1 else row["prob_class_2"]
        ),
        axis=1,
    )

    # 修改正确率计算逻辑
    def calculate_correct_prediction(row):
        """
        计算预测是否正确
        规则：
        1. 预测信号 = 实际信号：正确
        2. 预测信号 != 实际信号且实际信号 = 0：
           - 预测多头(1)且actual_return > 0：正确
           - 预测空头(-1)且actual_return < 0：正确
           - 其他情况：错误
        3. 预测信号 != 实际信号且实际信号 != 0：错误
        """
        predicted = row["predicted"]
        actual = row["actual"]
        actual_return = row["actual_return"]

        # 直接匹配
        if predicted == actual:
            return True

        # 实际信号为0时，通过收益率判断
        if actual == 0:
            if predicted == 1 and actual_return > 0:  # 预测多头，实际有正收益
                return True
            elif predicted == -1 and actual_return < 0:  # 预测空头，实际有负收益
                return True

        # 其他情况都是错误
        return False

    # 计算模拟收益率的逻辑
    def calculate_simulated_return(row):
        """
        计算模拟收益率
        规则：
        1. 预测信号 = 实际信号：收益率 = config.take_profit
        2. 预测信号 != 实际信号且实际信号 = 0：收益率 = actual_return
        3. 预测信号 != 实际信号且实际信号 != 0：收益率 = -config.max_drawdown
        """
        predicted = row["predicted"]
        actual = row["actual"]
        actual_return = row["actual_return"]

        # 直接匹配：止盈
        if predicted == actual:
            return config.take_profit

        # 实际信号为0：按实际收益率
        if actual == 0:
            if predicted == 1:
                return actual_return
            elif predicted == -1:
                return -actual_return

        # 其他情况：止损
        return -config.max_drawdown

    # 新增：计算预测结果分类
    def classify_prediction_result(row):
        """
        分类预测结果：
        1. correct: 预测正确
        2. neutral: 实际为0（中性）
        3. opposite: 预测相反
        """
        predicted = row["predicted"]
        actual = row["actual"]

        if predicted == actual:
            return "correct"
        elif actual == 0:
            return "neutral"
        else:
            return "opposite"

    # 应用计算函数
    signal_df["is_correct"] = signal_df.apply(calculate_correct_prediction, axis=1)
    signal_df["simulated_return"] = signal_df.apply(calculate_simulated_return, axis=1)
    signal_df["prediction_result"] = signal_df.apply(classify_prediction_result, axis=1)

    # 分别处理多头和空头信号
    long_signals = signal_df[signal_df["predicted"] == 1].copy()
    short_signals = signal_df[signal_df["predicted"] == -1].copy()

    # 定义100个置信度区间，每个区间1%
    bins = np.linspace(0, 1, 101)  # [0, 0.01, 0.02, ..., 1.0]
    labels = [
        f"{int(100*low)}-{int(100*high)}%" for low, high in zip(bins[:-1], bins[1:])
    ]

    def analyze_signal_direction(signals_df, direction_name):
        """分析单个方向的信号"""
        if len(signals_df) == 0:
            return pd.DataFrame()

        # 给每行数据分配置信度区间
        signals_df["conf_bin"] = pd.cut(
            signals_df["confidence"], bins=bins, labels=labels, include_lowest=True
        )

        # 按区间统计结果
        stats = []
        for conf_bin in labels:
            bin_df = signals_df[signals_df["conf_bin"] == conf_bin]
            total_count = len(bin_df)

            if total_count == 0:
                stats.append(
                    {
                        "置信度区间": conf_bin,
                        "信号总数": 0,
                        "正确率": float("nan"),
                        "平均收益率": float("nan"),
                        "实际正确比例": float("nan"),
                        "预测为0比例": float("nan"),
                        "预测相反比例": float("nan"),
                        "方向": direction_name,
                    }
                )
                continue

            # 计算正确率
            correct_count = bin_df["is_correct"].sum()
            accuracy = correct_count / total_count

            # 计算平均收益率
            avg_return = bin_df["simulated_return"].mean()

            # 新增：计算三种预测结果的比例
            result_counts = bin_df["prediction_result"].value_counts()
            correct_ratio = result_counts.get("correct", 0) / total_count
            neutral_ratio = result_counts.get("neutral", 0) / total_count
            opposite_ratio = result_counts.get("opposite", 0) / total_count

            stats.append(
                {
                    "置信度区间": conf_bin,
                    "信号总数": total_count,
                    "正确数": correct_count,
                    "正确率": accuracy,
                    "平均收益率": avg_return,
                    "实际正确比例": correct_ratio,
                    "预测为0比例": neutral_ratio,
                    "预测相反比例": opposite_ratio,
                    "方向": direction_name,
                }
            )

        return pd.DataFrame(stats)

    # 分析多头和空头信号
    long_stats = analyze_signal_direction(long_signals, "多头")
    short_stats = analyze_signal_direction(short_signals, "空头")

    # 合并结果
    all_stats = []
    if not long_stats.empty:
        all_stats.append(long_stats)
    if not short_stats.empty:
        all_stats.append(short_stats)

    if not all_stats:
        logger.warning("没有足够的信号数据进行分析")
        return None

    result_df = pd.concat(all_stats, ignore_index=True)

    # 打印结果
    logger.info("\n置信度区间分析结果:")
    for direction in ["多头", "空头"]:
        direction_stats = result_df[result_df["方向"] == direction]
        if not direction_stats.empty:
            logger.info(f"\n{direction}信号分析:")
            for _, row in direction_stats.iterrows():
                if np.isnan(row["正确率"]):
                    logger.info(f"{row['置信度区间']}: 无信号")
                    continue
                logger.info(
                    f"{row['置信度区间']}: 总数={row['信号总数']}, "
                    f"正确率={row['正确率']:.2%}, "
                    f"平均收益率={row['平均收益率']:.4f}, "
                    f"实际正确={row['实际正确比例']:.2%}, "
                    f"预测为0={row['预测为0比例']:.2%}, "
                    f"预测相反={row['预测相反比例']:.2%}"
                )

    # 如果指定了输出目录，绘制图表
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 保存CSV结果
        csv_path = os.path.join(output_dir, "confidence_accuracy_separate.csv")
        result_df.to_csv(csv_path, index=False)

        # 创建可视化图表
        from matplotlib import rcParams

        rcParams["font.family"] = "sans-serif"
        rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "Microsoft YaHei",
        ]

        # 创建多头信号图表
        if not long_stats.empty:
            # 过滤掉没有信号的区间
            long_data = long_stats[long_stats["信号总数"] > 0].copy()

            if not long_data.empty:
                # 创建多头信号的4个子图
                fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))

                # 正确率图表
                bars1 = ax1.bar(
                    range(len(long_data)),
                    long_data["正确率"],
                    alpha=0.7,
                    color="green",
                    label="多头信号正确率",
                )

                for i, (bar, row) in enumerate(zip(bars1, long_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax1.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.02,
                            f"{height:.2f}\n({row.信号总数}个)",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax1.set_title("多头信号在不同置信度区间的预测准确率", fontsize=14)
                ax1.set_xlabel("置信度区间", fontsize=12)
                ax1.set_ylabel("正确率", fontsize=12)
                ax1.set_xticks(range(len(long_data)))
                ax1.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax1.set_ylim(0, 1.05)
                ax1.axhline(
                    y=0.5,
                    color="gray",
                    linestyle="--",
                    alpha=0.7,
                    label="随机基准(50%)",
                )
                ax1.grid(True, linestyle="--", alpha=0.6)
                ax1.legend()

                # 平均收益率图表
                bars2 = ax2.bar(
                    range(len(long_data)),
                    long_data["平均收益率"],
                    alpha=0.7,
                    color="darkgreen",
                    label="多头信号平均收益率",
                )

                for i, (bar, row) in enumerate(zip(bars2, long_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax2.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.001,
                            f"{height:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax2.set_title("多头信号在不同置信度区间的平均收益率", fontsize=14)
                ax2.set_xlabel("置信度区间", fontsize=12)
                ax2.set_ylabel("平均收益率", fontsize=12)
                ax2.set_xticks(range(len(long_data)))
                ax2.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax2.axhline(
                    y=0, color="gray", linestyle="--", alpha=0.7, label="盈亏平衡"
                )
                ax2.grid(True, linestyle="--", alpha=0.6)
                ax2.legend()

                # 预测结果分布图表
                x = np.arange(len(long_data))
                width = 0.25

                bars3_1 = ax3.bar(
                    x - width,
                    long_data["实际正确比例"],
                    width,
                    alpha=0.7,
                    color="green",
                    label="实际正确",
                )
                bars3_2 = ax3.bar(
                    x,
                    long_data["预测为0比例"],
                    width,
                    alpha=0.7,
                    color="gray",
                    label="预测为0",
                )
                bars3_3 = ax3.bar(
                    x + width,
                    long_data["预测相反比例"],
                    width,
                    alpha=0.7,
                    color="red",
                    label="预测相反",
                )

                # 添加数据标签
                for bars in [bars3_1, bars3_2, bars3_3]:
                    for bar in bars:
                        height = bar.get_height()
                        if not np.isnan(height) and height > 0.05:
                            ax3.text(
                                bar.get_x() + bar.get_width() / 2,
                                height + 0.01,
                                f"{height:.2f}",
                                ha="center",
                                va="bottom",
                                fontsize=7,
                            )

                ax3.set_title("多头信号预测结果分布", fontsize=14)
                ax3.set_xlabel("置信度区间", fontsize=12)
                ax3.set_ylabel("比例", fontsize=12)
                ax3.set_xticks(x)
                ax3.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax3.set_ylim(0, 1.05)
                ax3.grid(True, linestyle="--", alpha=0.6)
                ax3.legend()

                # 预测结果堆叠图
                bottom1 = np.zeros(len(long_data))
                bottom2 = long_data["实际正确比例"].values
                bottom3 = bottom2 + long_data["预测为0比例"].values

                ax4.bar(
                    range(len(long_data)),
                    long_data["实际正确比例"],
                    alpha=0.7,
                    color="green",
                    label="实际正确",
                )
                ax4.bar(
                    range(len(long_data)),
                    long_data["预测为0比例"],
                    bottom=bottom2,
                    alpha=0.7,
                    color="gray",
                    label="预测为0",
                )
                ax4.bar(
                    range(len(long_data)),
                    long_data["预测相反比例"],
                    bottom=bottom3,
                    alpha=0.7,
                    color="red",
                    label="预测相反",
                )

                ax4.set_title("多头信号预测结果堆叠分布", fontsize=14)
                ax4.set_xlabel("置信度区间", fontsize=12)
                ax4.set_ylabel("累积比例", fontsize=12)
                ax4.set_xticks(range(len(long_data)))
                ax4.set_xticklabels(long_data["置信度区间"], rotation=45, ha="right")
                ax4.set_ylim(0, 1.05)
                ax4.grid(True, linestyle="--", alpha=0.6)
                ax4.legend()

                plt.tight_layout()
                plt.savefig(
                    os.path.join(output_dir, "confidence_accuracy_separate_long.png"),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close()

        # 创建空头信号图表
        if not short_stats.empty:
            # 过滤掉没有信号的区间
            short_data = short_stats[short_stats["信号总数"] > 0].copy()

            if not short_data.empty:
                # 创建空头信号的4个子图
                fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))

                # 正确率图表
                bars1 = ax1.bar(
                    range(len(short_data)),
                    short_data["正确率"],
                    alpha=0.7,
                    color="red",
                    label="空头信号正确率",
                )

                for i, (bar, row) in enumerate(zip(bars1, short_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax1.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.02,
                            f"{height:.2f}\n({row.信号总数}个)",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax1.set_title("空头信号在不同置信度区间的预测准确率", fontsize=14)
                ax1.set_xlabel("置信度区间", fontsize=12)
                ax1.set_ylabel("正确率", fontsize=12)
                ax1.set_xticks(range(len(short_data)))
                ax1.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax1.set_ylim(0, 1.05)
                ax1.axhline(
                    y=0.5,
                    color="gray",
                    linestyle="--",
                    alpha=0.7,
                    label="随机基准(50%)",
                )
                ax1.grid(True, linestyle="--", alpha=0.6)
                ax1.legend()

                # 平均收益率图表
                bars2 = ax2.bar(
                    range(len(short_data)),
                    short_data["平均收益率"],
                    alpha=0.7,
                    color="darkred",
                    label="空头信号平均收益率",
                )

                for i, (bar, row) in enumerate(zip(bars2, short_data.itertuples())):
                    height = bar.get_height()
                    if not np.isnan(height):
                        ax2.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.001,
                            f"{height:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax2.set_title("空头信号在不同置信度区间的平均收益率", fontsize=14)
                ax2.set_xlabel("置信度区间", fontsize=12)
                ax2.set_ylabel("平均收益率", fontsize=12)
                ax2.set_xticks(range(len(short_data)))
                ax2.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax2.axhline(
                    y=0, color="gray", linestyle="--", alpha=0.7, label="盈亏平衡"
                )
                ax2.grid(True, linestyle="--", alpha=0.6)
                ax2.legend()

                # 预测结果分布图表
                x = np.arange(len(short_data))
                width = 0.25

                bars3_1 = ax3.bar(
                    x - width,
                    short_data["实际正确比例"],
                    width,
                    alpha=0.7,
                    color="green",
                    label="实际正确",
                )
                bars3_2 = ax3.bar(
                    x,
                    short_data["预测为0比例"],
                    width,
                    alpha=0.7,
                    color="gray",
                    label="预测为0",
                )
                bars3_3 = ax3.bar(
                    x + width,
                    short_data["预测相反比例"],
                    width,
                    alpha=0.7,
                    color="red",
                    label="预测相反",
                )

                # 添加数据标签
                for bars in [bars3_1, bars3_2, bars3_3]:
                    for bar in bars:
                        height = bar.get_height()
                        if not np.isnan(height) and height > 0.05:
                            ax3.text(
                                bar.get_x() + bar.get_width() / 2,
                                height + 0.01,
                                f"{height:.2f}",
                                ha="center",
                                va="bottom",
                                fontsize=7,
                            )

                ax3.set_title("空头信号预测结果分布", fontsize=14)
                ax3.set_xlabel("置信度区间", fontsize=12)
                ax3.set_ylabel("比例", fontsize=12)
                ax3.set_xticks(x)
                ax3.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax3.set_ylim(0, 1.05)
                ax3.grid(True, linestyle="--", alpha=0.6)
                ax3.legend()

                # 预测结果堆叠图
                bottom1 = np.zeros(len(short_data))
                bottom2 = short_data["实际正确比例"].values
                bottom3 = bottom2 + short_data["预测为0比例"].values

                ax4.bar(
                    range(len(short_data)),
                    short_data["实际正确比例"],
                    alpha=0.7,
                    color="green",
                    label="实际正确",
                )
                ax4.bar(
                    range(len(short_data)),
                    short_data["预测为0比例"],
                    bottom=bottom2,
                    alpha=0.7,
                    color="gray",
                    label="预测为0",
                )
                ax4.bar(
                    range(len(short_data)),
                    short_data["预测相反比例"],
                    bottom=bottom3,
                    alpha=0.7,
                    color="red",
                    label="预测相反",
                )

                ax4.set_title("空头信号预测结果堆叠分布", fontsize=14)
                ax4.set_xlabel("置信度区间", fontsize=12)
                ax4.set_ylabel("累积比例", fontsize=12)
                ax4.set_xticks(range(len(short_data)))
                ax4.set_xticklabels(short_data["置信度区间"], rotation=45, ha="right")
                ax4.set_ylim(0, 1.05)
                ax4.grid(True, linestyle="--", alpha=0.6)
                ax4.legend()

                plt.tight_layout()
                plt.savefig(
                    os.path.join(output_dir, "confidence_accuracy_separate_short.png"),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close()

        logger.info(f"置信度区间分析结果已保存到: {output_dir}")

    return result_df


def analyze_feature_importance(
    model,
    feature_names=None,
    top_n=20,
    output_dir=None,
    model_name="model",
    feature_expressions=None,
    importance_type="gain",
    figsize=(14, 10),
    dpi=300,
):
    """
    通用的特征重要性分析和可视化函数

    Args:
        model: 训练好的模型（支持LightGBM、DoubleEnsemble等）
        feature_names: 特征名称列表（如果为None，尝试从模型中获取）
        top_n: 显示前N个最重要特征
        output_dir: 输出目录（如果为None，则不保存文件）
        model_name: 模型名称，用于生成输出文件名
        feature_expressions: 特征名到表达式的映射字典（可选）
        importance_type: 重要性类型，对于LightGBM可以是'gain'或'split'
        figsize: 图形大小
        dpi: 图像DPI

    Returns:
        特征重要性DataFrame
    """
    # 获取特征重要性（处理不同类型的模型）
    if hasattr(model, "feature_importance_"):
        # DoubleEnsemble模型或自定义模型
        if isinstance(model.feature_importance_, pd.Series):
            importances = model.feature_importance_.copy()
            if feature_names is None:
                feature_names = importances.index.tolist()
        else:
            raise ValueError("模型的feature_importance_属性格式不受支持")
    elif hasattr(model, "feature_importance") and callable(model.feature_importance):
        # LightGBM模型
        importances = model.feature_importance(importance_type=importance_type)
        if feature_names is None:
            if hasattr(model, "feature_name") and callable(model.feature_name):
                feature_names = model.feature_name()
            else:
                raise ValueError("未提供特征名称，且无法从模型中获取")
    else:
        # 尝试其他常见模型类型（如sklearn的树模型）
        try:
            importances = model.feature_importances_
            if feature_names is None and hasattr(model, "feature_names_in_"):
                feature_names = model.feature_names_in_
        except AttributeError:
            raise ValueError("不支持的模型类型，无法提取特征重要性")

    # 确保有特征名称
    if feature_names is None:
        raise ValueError("未提供特征名称，且无法从模型中获取")

    # 确保特征名称和重要性长度匹配
    if len(feature_names) != len(importances):
        raise ValueError(
            f"特征名称数量({len(feature_names)})与重要性数量({len(importances)})不匹配"
        )

    # 创建特征重要性DataFrame
    data = {"Feature": feature_names, "Importance": importances}

    # 添加表达式（如果提供）
    if feature_expressions:
        data["Expression"] = [
            feature_expressions.get(feat, "") for feat in feature_names
        ]

    feature_importance = pd.DataFrame(data).sort_values("Importance", ascending=False)

    # 生成可视化
    plt.figure(figsize=figsize)

    # 准备可视化数据 - 只展示前top_n个特征
    vis_data = feature_importance.head(top_n).copy()
    bar_plot = sns.barplot(x="Importance", y="Feature", data=vis_data)
    plt.title(f"Top {top_n} Feature Importance")
    plt.tight_layout()

    # 如果有表达式，在条形图右侧添加表达式说明
    if "Expression" in vis_data.columns:
        max_imp = vis_data["Importance"].max()
        for i, row in enumerate(vis_data.itertuples()):
            if row.Expression:
                # 截断过长的表达式
                expr = (
                    row.Expression
                    if len(row.Expression) < 40
                    else row.Expression[:37] + "..."
                )
                plt.text(row.Importance + max_imp * 0.05, i, expr, va="center")

    # 保存结果（如果提供了输出目录）
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 保存图表
        plt.savefig(
            os.path.join(output_dir, f"{model_name}_feature_importance.png"),
            dpi=dpi,
            bbox_inches="tight",
        )

        # 保存CSV
        feature_importance.to_csv(
            os.path.join(output_dir, f"{model_name}_feature_importance.csv"),
            index=False,
        )

        # 如果有表达式，保存详细版本
        if "Expression" in feature_importance.columns:
            # 创建一个只包含有表达式的特征的数据框
            expr_details = feature_importance[
                feature_importance["Expression"] != ""
            ].copy()
            if not expr_details.empty:
                expr_details.insert(0, "Rank", range(1, len(expr_details) + 1))
                expr_details.to_csv(
                    os.path.join(output_dir, f"{model_name}_feature_expressions.csv"),
                    index=False,
                )

    plt.close()

    # 打印前几个最重要的特征
    logger.info(f"Top {min(top_n, len(feature_importance))} 特征重要性:")
    for i, (_, row) in enumerate(feature_importance.head(top_n).iterrows(), 1):
        msg = f"{i}. {row['Feature']}: {row['Importance']:.6f}"
        if "Expression" in row and row["Expression"]:
            msg += f" - {row['Expression']}"
        logger.info(msg)

    return feature_importance


def plot_strategy_performance(
    stats_df, output_dir, filename_prefix="daily_classification"
):
    """
    绘制交易策略的累积收益图表并保存结果

    Args:
        stats_df: 包含交易统计数据的DataFrame (需包含daily_return和benchmark_return列)
        output_dir: 结果保存目录
        filename_prefix: 保存文件名前缀
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(14, 8))

    # 确保日期正确排序
    stats_df = stats_df.sort_values("date")

    # 重新计算累积收益以确保连续性
    cumulative_strategy_returns = (1 + stats_df["daily_return"]).cumprod() - 1
    cumulative_benchmark_returns = (1 + stats_df["benchmark_return"]).cumprod() - 1

    # 绘制收益曲线，使用更粗的线条和清晰的颜色
    plt.plot(
        stats_df["date"],
        cumulative_benchmark_returns,
        color="#1f77b4",
        linewidth=2.5,
        label="Benchmark (Buy & Hold)",
    )
    plt.plot(
        stats_df["date"],
        cumulative_strategy_returns,
        color="#ff7f0e",
        linewidth=2.5,
        label="Strategy",
    )

    # 添加网格线提高可读性
    plt.grid(True, linestyle="--", alpha=0.7)

    # 改进标签和标题
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Cumulative Return", fontsize=12)
    plt.title("Daily Trading Strategy Performance", fontsize=16, fontweight="bold")
    plt.legend(fontsize=12)

    # 改进日期格式
    plt.gcf().autofmt_xdate()
    from matplotlib.dates import DateFormatter

    plt.gca().xaxis.set_major_formatter(DateFormatter("%Y-%m-%d"))

    # 添加最终收益标注
    final_strategy = cumulative_strategy_returns.iloc[-1]
    final_benchmark = cumulative_benchmark_returns.iloc[-1]
    plt.annotate(
        f"Strategy: {final_strategy:.2%}",
        xy=(stats_df["date"].iloc[-1], final_strategy),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=11,
        color="#ff7f0e",
    )
    plt.annotate(
        f"Benchmark: {final_benchmark:.2%}",
        xy=(stats_df["date"].iloc[-1], final_benchmark),
        xytext=(10, -15),
        textcoords="offset points",
        fontsize=11,
        color="#1f77b4",
    )

    # 优化图表布局
    plt.tight_layout()

    # 保存高质量图形
    plt.savefig(
        os.path.join(output_dir, f"{filename_prefix}_trading_strategy.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 保存交易结果和每日统计结果
    stats_df.to_csv(
        os.path.join(output_dir, f"{filename_prefix}_stats.csv"), index=False
    )

    return {
        "final_strategy_return": final_strategy,
        "final_benchmark_return": final_benchmark,
        "outperformance": final_strategy - final_benchmark,
    }


def process_single_day_hybrid(day_df, transaction_cost=0.0005):
    """
    处理单天的交易数据，具有独立仓位管理和特定的加仓条件。
    - 每个仓位独立止盈止损。
    - 加仓时，考虑已持仓位是否达到最小盈利，且满足开仓间隔。
    """
    df = day_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.reset_index(drop=True)

    # 检查是否所有预测都为0，如果是则跳过
    if (df["predicted"] == 0).all():
        logger.info(f"跳过日期 {df['timestamp'].dt.date.iloc[0]}：所有预测都为0")

        # 初始化输出列
        df["active_positions_count"] = 0
        df["long_positions_count"] = 0
        df["short_positions_count"] = 0
        df["pnl_at_t"] = 0.0
        df["cost_at_t"] = 0.0

        # 计算基准收益
        df["period_return_benchmark"] = (
            df["actual_close"].pct_change(fill_method=None).fillna(0)
        )
        df["cum_actual_benchmark"] = (1 + df["period_return_benchmark"]).cumprod() - 1
        benchmark_return_for_day = (
            df["cum_actual_benchmark"].iloc[-1] if len(df) > 0 else 0
        )

        # 返回空交易统计
        stats = {
            "date": df["timestamp"].dt.date.iloc[0],
            "total_trades": 0,
            "win_trades": 0,
            "loss_trades": 0,
            "avg_win": 0,
            "avg_loss": 0,
            "daily_return": 0,
            "benchmark_return": benchmark_return_for_day,
            "trade_entries": [],
            "signal_0_count": len(df),
            "signal_1_count": 0,
            "signal_2_count": 0,
            "max_positions": 0,
            "max_long_positions": 0,
            "max_short_positions": 0,
            "avg_correct_signal_confidence": 0.0,
            "avg_signal_confidence": 0.0,
            "correct_confidence_ratio": 0.0,
        }

        return df, stats
    # 初始化输出列
    df["active_positions_count"] = 0
    df["long_positions_count"] = 0
    df["short_positions_count"] = 0
    df["pnl_at_t"] = 0.0  # Net PnL from trades closed at this timestamp
    df["cost_at_t"] = 0.0  # Cost incurred from trades (open/close) at this timestamp

    # 替换原有的 active_positions = []
    active_positions = {}  # 使用字典，key为position_id，value为position信息
    next_position_id = 0

    # 辅助索引，用于快速按方向查找
    long_positions = set()  # 存储多头仓位的ID
    short_positions = set()  # 存储空头仓位的ID

    # 交易记录和统计用
    daily_trade_entries_log = []  # (time, price, direction, action, pnl_if_close)
    closed_trades_details_log = (
        []
    )  # {entry_price, exit_price, direction, entry_time, exit_time, pnl, reason, entry_confidence}

    # 信号连续性
    df["signal_same"] = (df["predicted"] == df["predicted"].shift(1)).astype(int)
    df["signal_group"] = (~df["signal_same"]).cumsum()
    df["signal_streak"] = df.groupby("signal_group")["signal_same"].cumsum() + 1

    last_overall_trade_action_time = None  # Timestamp of the last open or close action

    # 方向控制
    can_go_long = config.only_direct == "long" or config.only_direct == "both"
    can_go_short = config.only_direct == "short" or config.only_direct == "both"

    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        current_signal_val = df.iloc[i]["predicted"]
        current_signal_streak = df.iloc[i]["signal_streak"]

        current_t_pnl = 0.0
        current_t_cost = 0.0

        # 置信度检查
        current_signal_confidence = 0.0
        signal_has_confidence = True
        if (
            "prob_class_0" in df.columns
            and "prob_class_1" in df.columns
            and "prob_class_2" in df.columns
        ):
            prob_short = df.iloc[i]["prob_class_0"]
            prob_long = df.iloc[i]["prob_class_2"]
            prob_neutral = df.iloc[i]["prob_class_1"]

            if current_signal_val == -1:  # Attempting short
                current_signal_confidence = prob_short
                if (
                    not can_go_short
                    or prob_short < config.min_probability
                    or prob_short > config.max_probability
                ):
                    signal_has_confidence = False
            elif current_signal_val == 1:  # Attempting long
                current_signal_confidence = prob_long
                if (
                    not can_go_long
                    or prob_long < config.min_probability
                    or prob_long > config.max_probability
                ):
                    signal_has_confidence = False
            else:  # Neutral signal
                current_signal_confidence = prob_neutral
                # Neutral signals typically don't open positions, so confidence check might be moot

        # 1. 检查现有持仓的平仓条件
        positions_to_close = []
        for pos_id, pos in active_positions.items():
            holding_time = (current_time - pos["entry_time"]).total_seconds() / 60

            if pos["direction"] == 1:  # Long
                gross_individual_return_rate = (current_price / pos["entry_price"]) - 1
            else:  # Short
                gross_individual_return_rate = 1 - (current_price / pos["entry_price"])

            close_this_position = False
            close_reason = ""

            if gross_individual_return_rate >= config.take_profit:
                close_this_position = True
                close_reason = "止盈"
            elif gross_individual_return_rate <= -config.max_drawdown:
                close_this_position = True
                close_reason = "止损"
            elif holding_time >= config.max_hold_time:
                close_this_position = True
                close_reason = "到期平仓"
            elif (
                current_signal_val == -pos["direction"]
                and current_signal_streak >= config.min_signal_count
                and signal_has_confidence
            ):
                close_this_position = True
                close_reason = "反向信号"
            elif i == len(df) - 1:  # End of day
                close_this_position = True
                close_reason = "日内强制平仓"

            if close_this_position:
                positions_to_close.append(pos_id)

                net_pnl_for_trade = gross_individual_return_rate - (
                    2 * transaction_cost
                )  # Costs for open and close

                current_t_pnl += net_pnl_for_trade
                current_t_cost += transaction_cost  # Cost for closing this position

                daily_trade_entries_log.append(
                    (
                        current_time,
                        current_price,
                        pos["direction"],
                        "close",
                        net_pnl_for_trade,
                    )
                )
                closed_trades_details_log.append(
                    {
                        "id": pos["id"],
                        "entry_price": pos["entry_price"],
                        "exit_price": current_price,
                        "direction": pos["direction"],
                        "entry_time": pos["entry_time"],
                        "exit_time": current_time,
                        "pnl": net_pnl_for_trade,
                        "reason": close_reason,
                        "entry_confidence": pos["confidence"],
                    }
                )
                last_overall_trade_action_time = current_time

        for pos_id in positions_to_close:
            pos = active_positions.pop(pos_id)  # O(1) 删除
            # 从方向索引中删除
            if pos["direction"] == 1:
                long_positions.discard(pos_id)
            else:
                short_positions.discard(pos_id)

        # 2. 考虑开新仓（或加仓）
        attempt_open_new_trade = False
        if (
            current_signal_val != 0
            and signal_has_confidence
            and current_signal_streak >= config.min_signal_count
        ):
            target_direction = current_signal_val

            # Filter active positions for the target_direction
            positions_in_target_dir_ids = (
                long_positions if target_direction == 1 else short_positions
            )

            if (
                not positions_in_target_dir_ids
            ):  # No existing positions in target direction: Opening a new line
                if (
                    last_overall_trade_action_time is None
                    or (current_time - last_overall_trade_action_time).total_seconds()
                    / 60
                    >= config.min_signal_interval
                ):
                    attempt_open_new_trade = True
            else:  # Existing positions in target direction: Potentially adding (加仓)
                collective_entry_price_sum = sum(
                    active_positions[pos_id]["entry_price"]
                    for pos_id in positions_in_target_dir_ids
                )
                collective_avg_entry_price = collective_entry_price_sum / len(
                    positions_in_target_dir_ids
                )

                if target_direction == 1:  # Long
                    collective_current_gross_return_rate = (
                        current_price / collective_avg_entry_price
                    ) - 1
                else:  # Short
                    collective_current_gross_return_rate = 1 - (
                        current_price / collective_avg_entry_price
                    )

                if collective_current_gross_return_rate > config.min_additional_return:
                    last_entry_time_in_target_dir = max(
                        active_positions[pos_id]["entry_time"]
                        for pos_id in positions_in_target_dir_ids
                    )
                    if (
                        current_time - last_entry_time_in_target_dir
                    ).total_seconds() / 60 >= config.min_signal_interval:
                        attempt_open_new_trade = True

        if attempt_open_new_trade:
            # Final check on direction based on config (already partially handled by signal_has_confidence)
            can_open_this_direction = False
            if target_direction == 1 and can_go_long:
                can_open_this_direction = True
            elif target_direction == -1 and can_go_short:
                can_open_this_direction = True

            if can_open_this_direction:
                new_pos = {
                    "id": next_position_id,
                    "direction": target_direction,
                    "entry_price": current_price,
                    "entry_time": current_time,
                    "confidence": current_signal_confidence,
                }
                # 添加到主字典和方向索引
                active_positions[next_position_id] = new_pos
                if target_direction == 1:
                    long_positions.add(next_position_id)
                else:
                    short_positions.add(next_position_id)
                next_position_id += 1

                current_t_cost += transaction_cost  # Cost for opening this position

                daily_trade_entries_log.append(
                    (current_time, current_price, target_direction, "open", 0)
                )
                last_overall_trade_action_time = current_time

        # 更新DataFrame的当前行信息
        df.loc[i, "active_positions_count"] = len(active_positions)
        df.loc[i, "long_positions_count"] = len(long_positions)
        df.loc[i, "short_positions_count"] = len(short_positions)
        df.loc[i, "pnl_at_t"] = current_t_pnl
        df.loc[i, "cost_at_t"] = current_t_cost

    # 3. 计算日终统计数据
    daily_net_pnl_sum = sum(t["pnl"] for t in closed_trades_details_log)

    # 基准收益
    df["period_return_benchmark"] = (
        df["actual_close"].pct_change(fill_method=None).fillna(0)
    )
    df["cum_actual_benchmark"] = (1 + df["period_return_benchmark"]).cumprod() - 1
    benchmark_return_for_day = df["cum_actual_benchmark"].iloc[-1] if len(df) > 0 else 0

    total_closed_trades = len(closed_trades_details_log)
    winning_closed_trades = sum(1 for t in closed_trades_details_log if t["pnl"] > 0)
    losing_closed_trades = sum(1 for t in closed_trades_details_log if t["pnl"] < 0)

    avg_win_pnl = (
        np.mean([t["pnl"] for t in closed_trades_details_log if t["pnl"] > 0])
        if winning_closed_trades > 0
        else 0
    )
    avg_loss_pnl = (
        np.mean([t["pnl"] for t in closed_trades_details_log if t["pnl"] < 0])
        if losing_closed_trades > 0
        else 0
    )

    stats = {
        "date": df["timestamp"].dt.date.iloc[0],
        "total_trades": total_closed_trades,
        "win_trades": winning_closed_trades,
        "loss_trades": losing_closed_trades,
        "avg_win": avg_win_pnl,
        "avg_loss": avg_loss_pnl,
        "daily_return": daily_net_pnl_sum,  # Sum of net PnLs for the day
        "benchmark_return": benchmark_return_for_day,
        "trade_entries": daily_trade_entries_log,
        "signal_0_count": df[df["predicted"] == -1].shape[0],
        "signal_1_count": df[df["predicted"] == 0].shape[0],
        "signal_2_count": df[df["predicted"] == 1].shape[0],
        "max_positions": df["active_positions_count"].max(),
        "max_long_positions": df["long_positions_count"].max(),
        "max_short_positions": df["short_positions_count"].max(),
    }

    reason_counts = {}
    for trade in closed_trades_details_log:
        reason = trade["reason"]
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    for reason, count in reason_counts.items():
        stats[f"reason_{reason}"] = count

    correct_entry_confidences = [
        t["entry_confidence"]
        for t in closed_trades_details_log
        if t["pnl"] > 0
        and "entry_confidence" in t
        and t["entry_confidence"] is not None
    ]
    all_entry_confidences = [
        t["entry_confidence"]
        for t in closed_trades_details_log
        if "entry_confidence" in t and t["entry_confidence"] is not None
    ]

    stats["avg_correct_signal_confidence"] = (
        np.mean(correct_entry_confidences) if correct_entry_confidences else 0.0
    )
    stats["avg_signal_confidence"] = (
        np.mean(all_entry_confidences) if all_entry_confidences else 0.0
    )
    stats["correct_confidence_ratio"] = (
        len(correct_entry_confidences) / len(all_entry_confidences)
        if all_entry_confidences
        else 0.0
    )

    return df, stats


def process_single_day(day_df, transaction_cost=0.0005):
    """
    处理单天的交易数据，只在当天开仓和平仓，不跨天持仓
    实现加仓和全仓位平仓的交易策略，并可选生成实际开仓信号图表

    Args:
        day_df: 单天的DataFrame数据
        transaction_cost: 交易成本（单边）
        plot_signals: 是否绘制实际开仓信号图表
        output_dir: 保存信号图表的目录

    Returns:
        处理后的当天结果DataFrame和交易统计信息
    """
    # 复制DataFrame以避免修改原始数据
    df = day_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # 重置索引,从0开始
    df = df.reset_index(drop=True)

    # 初始化列
    df["position"] = 0  # 当前持仓：1=多头，-1=空头，0=不持仓
    df["position_count"] = 0  # 当前持仓次数
    df["entry_price"] = 0.0  # 开仓价格(加权平均)
    df["entry_time"] = pd.NaT  # 首次开仓时间
    df["last_entry_time"] = pd.NaT  # 最后一次加仓时间
    df["exit_price"] = 0.0  # 平仓价格
    df["exit_time"] = pd.NaT  # 平仓时间
    df["trade_return"] = 0.0  # 交易收益率
    df["trade_cost"] = 0.0  # 交易成本
    df["reason"] = ""  # 平仓原因
    df["signal_confidence"] = 0.0  # 添加信号置信度列

    # 添加连续信号计数
    df["signal_same"] = (df["predicted"] == df["predicted"].shift(1)).astype(int)
    df["signal_group"] = (~df["signal_same"]).cumsum()
    df["signal_streak"] = df.groupby("signal_group")["signal_same"].cumsum() + 1

    # 当前持仓信息
    position = 0  # 持仓方向
    position_count = 0  # 持仓次数
    entries = []  # 记录每次开仓/加仓的[价格, 时间]
    entry_time = None  # 首次开仓时间
    last_entry_time = None  # 最后一次加仓时间
    last_trade_time = None  # 用于交易间隔控制
    signal_0 = 0
    signal_1 = 0
    signal_2 = 0

    # 用于跟踪预测正确的开仓信号置信度
    correct_signals_confidence = []
    trade_confidences = []  # 记录每笔交易的置信度
    trade_results = []  # 记录每笔交易的结果

    only_long = config.only_direct == "long"
    only_short = config.only_direct == "short"
    trade_entries = []  # 每个元素为 (时间, 价格, 信号方向)
    # 遍历时间点模拟交易
    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        signal = df.iloc[i]["predicted"]
        signal_streak = df.iloc[i]["signal_streak"]
        if signal == -1:
            signal_0 += 1
        elif signal == 0:
            signal_1 += 1
        elif signal == 1:
            signal_2 += 1

        # 检查是否有足够的置信度
        has_confidence = True
        current_confidence = 0.0
        if (
            "prob_class_0" in df.columns
            and "prob_class_1" in df.columns
            and "prob_class_2" in df.columns
        ):
            prob_short = df.iloc[i]["prob_class_0"]  # 做空概率
            prob_long = df.iloc[i]["prob_class_2"]  # 做多概率

            if signal == -1 and (
                prob_short < config.min_probability
                or prob_short > config.max_probability
                or only_long
            ):
                has_confidence = False
            elif signal == 1 and (
                prob_long < config.min_probability
                or prob_long > config.max_probability
                or only_short
            ):
                has_confidence = False

            # 记录当前信号的置信度
            current_confidence = (
                prob_short
                if signal == -1
                else prob_long if signal == 1 else df.iloc[i]["prob_class_1"]
            )
            df.loc[i, "signal_confidence"] = current_confidence

        # 未持仓时考虑开仓
        if position == 0:
            # 检查开仓条件：信号非零，连续次数达到要求，置信度足够
            if (
                signal != 0
                and signal_streak >= config.min_signal_count
                and has_confidence
            ):
                # 检查交易间隔
                if (
                    # last_trade_time is None
                    # or (current_time - last_trade_time).total_seconds() / 60
                    # >= config.min_signal_interval
                    True
                ):
                    # 开仓
                    position = signal
                    position_count = 1
                    entries = [
                        [current_price, current_time, current_confidence]
                    ]  # 添加置信度到记录
                    entry_time = current_time
                    last_entry_time = current_time

                    # 记录开仓信息
                    df.loc[i, "position"] = position
                    df.loc[i, "position_count"] = position_count
                    df.loc[i, "entry_price"] = current_price
                    df.loc[i, "entry_time"] = entry_time
                    df.loc[i, "last_entry_time"] = last_entry_time
                    df.loc[i, "trade_cost"] = transaction_cost
                    # 记录实际开仓信号
                    trade_entries.append(
                        (current_time, current_price, position, "open", 0)
                    )

        # 已持仓时考虑加仓或平仓
        elif position != 0:
            # 计算当前持仓时间（分钟）- 从最后一次加仓开始计算
            holding_time = (current_time - last_entry_time).total_seconds() / 60
            # 2. 计算当前总体收益率（考虑做多和做空）
            avg_entry_price = sum(entry[0] for entry in entries) / len(entries)
            if position == 1:  # 多头
                current_return = (current_price / avg_entry_price) - 1
                current_loss = current_return * position_count
            else:  # 空头
                current_return = 1 - (current_price / avg_entry_price)
                current_loss = current_return * position_count

            # 1. 检查是否为相同方向的信号(加仓条件)
            if (
                signal == position  # 信号方向与持仓方向一致
                and current_return
                > config.min_additional_return  # 当前收益率大于最小额外收益
                and signal_streak >= config.min_signal_count  # 连续信号次数满足要求
                and has_confidence  # 置信度足够
                and (current_time - last_entry_time).total_seconds() / 60
                >= config.min_signal_interval  # 距离上次加仓时间足够
            ):
                # 执行加仓
                position_count += 1
                entries.append(
                    [current_price, current_time, current_confidence]
                )  # 添加置信度到记录
                last_entry_time = current_time

                # 计算加权平均持仓价格
                avg_entry_price = sum(entry[0] for entry in entries) / len(entries)

                # 更新记录
                df.loc[i, "position"] = position
                df.loc[i, "position_count"] = position_count
                df.loc[i, "entry_price"] = avg_entry_price
                df.loc[i, "last_entry_time"] = last_entry_time
                df.loc[i, "trade_cost"] += transaction_cost  # 加仓也产生交易成本
                trade_entries.append((current_time, current_price, position, "open", 0))

            else:
                # 3. 检查平仓条件
                close_position = False
                reason = ""

                # a. 止盈
                if current_return >= config.take_profit:
                    close_position = True
                    reason = "止盈"

                # b. 止损
                elif current_loss <= -config.max_drawdown:
                    close_position = True
                    reason = "止损"

                # c. 最大持仓时间 - 从最后一次加仓开始计算
                elif holding_time >= config.max_hold_time:
                    close_position = True
                    reason = "到期平仓"

                # d. 反向信号（如果信号与当前持仓方向相反且满足条件）
                elif (
                    signal == -position
                    and signal_streak >= config.min_signal_count
                    and has_confidence
                ):
                    close_position = True
                    reason = "反向信号"

                # e. 强制日内平仓 - 当前时点是当天最后一个时间点
                elif i == len(df) - 1:
                    close_position = True
                    reason = "日内强制平仓"

                # 执行平仓
                if close_position:
                    # 记录平仓信息
                    df.loc[i, "position"] = 0
                    df.loc[i, "position_count"] = 0
                    df.loc[i, "exit_price"] = current_price
                    df.loc[i, "exit_time"] = current_time
                    df.loc[i, "trade_cost"] += (
                        transaction_cost * position_count
                    )  # 每个仓位都产生平仓成本
                    df.loc[i, "reason"] = reason
                    # 计算总交易收益 - 考虑所有仓位
                    trade_return = 0
                    if position == 1:  # 多头平仓
                        trade_return = (
                            (current_price / avg_entry_price)
                            - 1
                            - df.loc[i, "trade_cost"]
                        ) * position_count  # 按仓位数量缩放收益
                    else:  # 空头平仓
                        trade_return = (
                            1
                            - (current_price / avg_entry_price)
                            - df.loc[i, "trade_cost"]
                        ) * position_count  # 按仓位数量缩放收益

                    df.loc[i, "trade_return"] = trade_return
                    # 记录平仓信号，添加收益率信息
                    trade_entries.append(
                        (current_time, current_price, position, "close", trade_return)
                    )
                    # 记录交易置信度和结果，用于计算平均正确预测置信度
                    avg_confidence = sum(entry[2] for entry in entries) / len(entries)
                    trade_confidences.append(avg_confidence)
                    trade_results.append(trade_return > 0)

                    # 如果交易有盈利，则记录开仓信号的置信度
                    if trade_return > 0:
                        # 添加所有参与交易的信号置信度
                        correct_signals_confidence.extend(
                            [entry[2] for entry in entries]
                        )

                    # 更新交易状态
                    position = 0
                    position_count = 0
                    entries = []
                    last_trade_time = current_time
                else:
                    # 如果不平仓，则继续持有
                    df.loc[i, "position"] = position
                    df.loc[i, "position_count"] = position_count

    # 计算当天交易统计
    trades = df[df["trade_return"] != 0].copy()
    total_trades = len(trades)

    # 计算当天累积收益
    df["strategy_return"] = np.zeros(len(df))
    df.loc[trades.index, "strategy_return"] = trades["trade_return"]
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1

    # 计算基准收益（买入持有）
    df["period_return"] = df["actual_close"].pct_change(fill_method=None).fillna(0)
    df["cum_actual"] = (1 + df["period_return"]).cumprod() - 1

    # 计算预测正确的开仓信号的平均置信度
    avg_correct_signal_confidence = 0.0
    if correct_signals_confidence:
        avg_correct_signal_confidence = sum(correct_signals_confidence) / len(
            correct_signals_confidence
        )

    # 计算所有信号的平均置信度，用于比较
    avg_signal_confidence = 0.0
    if trade_confidences:
        avg_signal_confidence = sum(trade_confidences) / len(trade_confidences)

    # 计算当天交易统计
    stats = {
        "signal_0": signal_0,
        "signal_1": signal_1,
        "signal_2": signal_2,
        "date": df["timestamp"].dt.date.iloc[0],
        "total_trades": total_trades,
        "win_trades": (
            len(trades[trades["trade_return"] > 0]) if total_trades > 0 else 0
        ),
        "loss_trades": (
            len(trades[trades["trade_return"] < 0]) if total_trades > 0 else 0
        ),
        "avg_win": (
            trades[trades["trade_return"] > 0]["trade_return"].mean()
            if total_trades > 0 and len(trades[trades["trade_return"] > 0]) > 0
            else 0
        ),
        "avg_loss": (
            trades[trades["trade_return"] < 0]["trade_return"].mean()
            if total_trades > 0 and len(trades[trades["trade_return"] < 0]) > 0
            else 0
        ),
        "daily_return": df["cum_strategy"].iloc[-1] if len(df) > 0 else 0,
        "benchmark_return": df["cum_actual"].iloc[-1] if len(df) > 0 else 0,
        "avg_correct_signal_confidence": avg_correct_signal_confidence,  # 新增：正确预测的平均置信度
        "avg_signal_confidence": avg_signal_confidence,  # 新增：所有信号的平均置信度
        "correct_confidence_ratio": (
            len(correct_signals_confidence) / len(trade_confidences)
            if trade_confidences
            else 0
        ),  # 新增：正确预测的信号比例
        "trade_entries": trade_entries,
    }

    # 添加平仓原因统计
    if total_trades > 0:
        reason_counts = trades["reason"].value_counts()
        for reason, count in reason_counts.items():
            stats[f"reason_{reason}"] = count

    return df, stats


def process_single_day2(day_df, transaction_cost=0.0005):
    """
    处理单天的交易数据，只在当天开仓和平仓，不跨天持仓
    实现独立仓位管理，每个仓位有自己的止盈止损条件，并可选生成实际开仓信号图表

    Args:
        day_df: 单天的DataFrame数据
        transaction_cost: 交易成本（单边）

    Returns:
        处理后的当天结果DataFrame和交易统计信息
    """
    # 复制DataFrame以避免修改原始数据
    df = day_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # 重置索引,从0开始
    df = df.reset_index(drop=True)

    # 初始化列
    df["position_count"] = 0  # 活跃仓位数量
    df["long_positions"] = 0  # 多头仓位数量
    df["short_positions"] = 0  # 空头仓位数量
    df["trade_return"] = 0.0  # 该时间点的交易收益率
    df["trade_cost"] = 0.0  # 该时间点的交易成本
    df["close_count"] = 0  # 该时间点平仓的仓位数量
    df["reason"] = ""  # 平仓原因(多个原因用逗号分隔)

    # 活跃仓位列表，每个仓位是一个字典
    active_positions = []

    # 用于统计的变量
    signal_0 = 0
    signal_1 = 0
    signal_2 = 0
    total_closed_positions = 0
    total_winning_trades = 0
    total_losing_trades = 0
    winning_returns = []
    losing_returns = []
    reasons = {}

    # 用于跟踪预测正确的开仓信号置信度
    correct_signals_confidence = []
    trade_confidences = []  # 记录每笔交易的置信度
    trade_results = []  # 记录每笔交易的结果

    only_long = config.only_direct == "long"
    only_short = config.only_direct == "short"
    trade_entries = []  # 每个元素为 (时间, 价格, 信号方向)

    # 遍历时间点模拟交易
    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        signal = df.iloc[i]["predicted"]

        # 统计信号
        if signal == -1:
            signal_0 += 1
        elif signal == 0:
            signal_1 += 1
        elif signal == 1:
            signal_2 += 1

        # 检查是否有足够的置信度
        has_confidence = True
        current_confidence = 0.0
        if (
            "prob_class_0" in df.columns
            and "prob_class_1" in df.columns
            and "prob_class_2" in df.columns
        ):
            prob_short = df.iloc[i]["prob_class_0"]  # 做空概率
            prob_long = df.iloc[i]["prob_class_2"]  # 做多概率

            if signal == -1 and (
                prob_short < config.min_probability
                or prob_short > config.max_probability
                or only_long
            ):
                has_confidence = False
            elif signal == 1 and (
                prob_long < config.min_probability
                or prob_long > config.max_probability
                or only_short
            ):
                has_confidence = False

            # 记录当前信号的置信度
            current_confidence = (
                prob_short
                if signal == -1
                else prob_long if signal == 1 else df.iloc[i]["prob_class_1"]
            )

        # 1. 检查信号是否可以开仓
        if signal != 0 and has_confidence:
            # 开仓
            new_position = {
                "direction": signal,  # 1=多头, -1=空头
                "entry_price": current_price,
                "entry_time": current_time,
                "confidence": current_confidence,
                "position_id": len(active_positions),  # 唯一标识符
            }
            active_positions.append(new_position)

            # 记录交易成本
            df.loc[i, "trade_cost"] += transaction_cost
            # 记录实际开仓信号
            trade_entries.append((current_time, current_price, signal, "open", 0))

        # 2. 更新仓位计数
        long_count = sum(1 for pos in active_positions if pos["direction"] == 1)
        short_count = sum(1 for pos in active_positions if pos["direction"] == -1)
        df.loc[i, "position_count"] = len(active_positions)
        df.loc[i, "long_positions"] = long_count
        df.loc[i, "short_positions"] = short_count

        # 3. 检查每个活跃仓位是否需要平仓
        closed_positions = []
        time_closed = []
        profit_closed = []
        loss_closed = []
        reasons_list = []

        for pos_idx, position in enumerate(active_positions):
            # 计算持仓时间（分钟）
            holding_time = (current_time - position["entry_time"]).total_seconds() / 60

            # 计算当前收益率
            if position["direction"] == 1:  # 多头
                current_return = (current_price / position["entry_price"]) - 1
            else:  # 空头
                current_return = 1 - (current_price / position["entry_price"])

            # 检查平仓条件
            close_position = False
            reason = ""

            # a. 止盈
            if current_return >= config.take_profit:
                close_position = True
                reason = "止盈"

            # b. 止损
            elif current_return <= -config.max_drawdown:
                close_position = True
                reason = "止损"

            # c. 最大持仓时间
            elif holding_time >= config.max_hold_time:
                close_position = True
                reason = "到期平仓"

            # d. 强制日内平仓 - 当前时点是当天最后一个时间点
            elif i == len(df) - 1:
                close_position = True
                reason = "日内强制平仓"

            # 执行平仓
            if close_position:

                # 计算交易收益和成本
                trade_return = current_return - transaction_cost
                # 记录平仓信号，添加收益率信息
                trade_entries.append(
                    (
                        current_time,
                        current_price,
                        position["direction"],
                        "close",
                        trade_return,
                    )
                )
                # 记录交易结果
                position["exit_price"] = current_price
                position["exit_time"] = current_time
                position["return"] = trade_return
                position["reason"] = reason

                # 更新统计数据
                total_closed_positions += 1
                if trade_return > 0:
                    total_winning_trades += 1
                    winning_returns.append(trade_return)
                else:
                    total_losing_trades += 1
                    losing_returns.append(trade_return)

                # 更新原因统计
                if reason in reasons:
                    reasons[reason] += 1
                else:
                    reasons[reason] = 1

                # 记录平仓信息
                df.loc[i, "trade_return"] += trade_return
                df.loc[i, "trade_cost"] += transaction_cost

                # 记录交易置信度和结果
                trade_confidences.append(position["confidence"])
                trade_results.append(trade_return > 0)

                # 如果交易有盈利，则记录开仓信号的置信度
                if trade_return > 0:
                    correct_signals_confidence.append(position["confidence"])

                # 标记要删除的位置
                closed_positions.append(pos_idx)
                time_closed.append(holding_time)
                if trade_return > 0:
                    profit_closed.append(trade_return)
                else:
                    loss_closed.append(trade_return)
                reasons_list.append(reason)

        # 从活跃仓位中移除已平仓的位置（从大到小排序，避免索引问题）
        for idx in sorted(closed_positions, reverse=True):
            del active_positions[idx]

        # 更新平仓统计
        if closed_positions:
            df.loc[i, "close_count"] = len(closed_positions)
            df.loc[i, "reason"] = ", ".join(reasons_list)

    total_trades = total_closed_positions

    # 计算当天累积收益
    df["strategy_return"] = df["trade_return"]
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1

    # 计算基准收益（买入持有）
    df["period_return"] = df["actual_close"].pct_change(fill_method=None).fillna(0)
    df["cum_actual"] = (1 + df["period_return"]).cumprod() - 1

    # 计算预测正确的开仓信号的平均置信度
    avg_correct_signal_confidence = 0.0
    if correct_signals_confidence:
        avg_correct_signal_confidence = sum(correct_signals_confidence) / len(
            correct_signals_confidence
        )

    # 计算所有信号的平均置信度，用于比较
    avg_signal_confidence = 0.0
    if trade_confidences:
        avg_signal_confidence = sum(trade_confidences) / len(trade_confidences)

    # 计算当天交易统计
    stats = {
        "signal_0": signal_0,
        "signal_1": signal_1,
        "signal_2": signal_2,
        "date": df["timestamp"].dt.date.iloc[0],
        "total_trades": total_trades,
        "win_trades": total_winning_trades,
        "loss_trades": total_losing_trades,
        "avg_win": np.mean(winning_returns) if winning_returns else 0,
        "avg_loss": np.mean(losing_returns) if losing_returns else 0,
        "daily_return": df["cum_strategy"].iloc[-1] if len(df) > 0 else 0,
        "benchmark_return": df["cum_actual"].iloc[-1] if len(df) > 0 else 0,
        "avg_correct_signal_confidence": avg_correct_signal_confidence,
        "avg_signal_confidence": avg_signal_confidence,
        "correct_confidence_ratio": (
            len(correct_signals_confidence) / len(trade_confidences)
            if trade_confidences
            else 0
        ),
        "max_positions": df["position_count"].max(),
        "max_long_positions": df["long_positions"].max(),
        "max_short_positions": df["short_positions"].max(),
        "trade_entries": trade_entries,
    }

    # 平仓原因统计
    for reason, count in reasons.items():
        stats[f"reason_{reason}"] = count

    return df, stats


def plot_daily_signals(df, output_dir="signal_days"):
    """
    为每一天绘制模型发出的信号图表，只处理有信号的日期

    Args:
        df: 包含预测结果的DataFrame，需包含timestamp, predicted, actual_close列
        output_dir: 保存图表的目录
    """

    from matplotlib import rcParams

    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
    ]

    # 确保时间戳是datetime类型
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 只保留信号为-1或1的行
    signal_df = df[df["predicted"].isin([-1, 1])].copy()
    signal_df["date"] = signal_df["timestamp"].dt.date

    # 如果没有信号，直接返回
    if signal_df.empty:
        logger.warning("没有找到任何-1或1的预测信号")
        return

    # 获取有信号的日期列表
    signal_dates = signal_df["date"].unique()
    logger.info(f"找到{len(signal_dates)}天有非零信号")

    # 创建保存图片的目录
    os.makedirs(output_dir, exist_ok=True)
    old_files = glob.glob(f"{output_dir}/signal_*.png")
    for file in old_files:
        os.remove(file)
    # 按天分组处理
    for date in signal_dates:
        # 获取当天所有数据(包括无信号的时间点)
        day_df = df[df["timestamp"].dt.date == date].copy()

        # 获取当天的信号数据
        day_signals = signal_df[signal_df["date"] == date]

        # 统计当天信号
        signal_count = day_signals["predicted"].value_counts()
        neg_signals = signal_count.get(-1, 0)
        pos_signals = signal_count.get(1, 0)

        # 创建图表
        plt.figure(figsize=(14, 6))

        # 绘制价格线
        plt.plot(
            day_df["timestamp"],
            day_df["actual_close"],
            color="gray",
            alpha=0.7,
            linewidth=1.5,
            label="价格",
        )

        # 绘制信号点
        for sig_val, color, marker in [(-1, "red", "v"), (1, "green", "^")]:
            sig_points = day_signals[day_signals["predicted"] == sig_val]
            if not sig_points.empty:
                plt.scatter(
                    sig_points["timestamp"],
                    sig_points["actual_close"],
                    color=color,
                    s=80,
                    marker=marker,
                    label=f"信号 {sig_val}",
                    alpha=0.8,
                    edgecolors="black",
                )

        # 设置标题和标签
        date_str = date.strftime("%Y-%m-%d")
        plt.title(
            f"信号分布 ({date_str}): 做多信号={pos_signals}, 做空信号={neg_signals}",
            fontsize=14,
        )
        plt.xlabel("时间", fontsize=12)
        plt.ylabel("价格", fontsize=12)

        # 设置x轴时间格式
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        plt.gca().xaxis.set_major_locator(mdates.HourLocator(interval=2))

        # 添加网格和图例
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="best")

        # 优化布局
        plt.tight_layout()

        # 保存图表
        plt.savefig(f"{output_dir}/signal_{date_str}.png", dpi=300)
        plt.close()

    logger.info(f"已生成{len(signal_dates)}张信号分布图，保存在{output_dir}目录")


def plot_daily_trades(stats_df, prediction_df, output_dir="trade_days"):
    """
    为有交易记录的日期绘制交易图表，显示开仓和平仓点以及交易统计信息

    Args:
        stats_df: 包含每日交易统计和交易记录的DataFrame
        prediction_df: 包含预测和价格数据的DataFrame
        output_dir: 保存图表的目录
    """

    from matplotlib import rcParams

    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Microsoft YaHei",
        "SimHei",
    ]

    # 确保时间戳是datetime类型
    prediction_df["timestamp"] = pd.to_datetime(prediction_df["timestamp"])
    prediction_df["date"] = prediction_df["timestamp"].dt.date

    # 创建保存图片的目录
    os.makedirs(output_dir, exist_ok=True)
    old_files = glob.glob(f"{output_dir}/trades_*.png")
    for file in old_files:
        os.remove(file)

    # 统计生成的图表数量
    chart_count = 0

    # 遍历每一天的统计数据
    for _, day_stats in stats_df.iterrows():
        date = day_stats["date"]
        trade_entries = day_stats.get("trade_entries", [])

        # 如果当天没有交易，跳过
        if not trade_entries or len(trade_entries) == 0:
            continue

        # 获取当天所有数据
        day_df = prediction_df[prediction_df["date"] == date].copy()

        # 如果没有数据，跳过
        if day_df.empty:
            continue

        # 创建图表
        plt.figure(figsize=(14, 8))

        # 绘制价格线
        plt.plot(
            day_df["timestamp"],
            day_df["actual_close"],
            color="darkblue",
            alpha=0.7,
            linewidth=1.5,
            label="价格",
        )

        # 分离开仓和平仓记录
        opens = []
        closes = []
        for entry in trade_entries:
            if len(entry) >= 5:  # 确保条目格式正确
                timestamp, price, direction, action, return_value = entry
                if action == "open":
                    opens.append((timestamp, price, direction))
                else:  # action == "close"
                    closes.append((timestamp, price, direction, return_value))

        # 绘制开仓点
        for timestamp, price, direction in opens:
            marker = "^" if direction == 1 else "v"
            color = "green" if direction == 1 else "red"
            plt.scatter(
                timestamp,
                price,
                color=color,
                s=100,
                marker=marker,
                alpha=0.8,
                edgecolors="black",
                zorder=3,
            )

        # 绘制平仓点
        for timestamp, price, direction, return_value in closes:
            color = "lime" if return_value > 0 else "tomato"
            plt.scatter(
                timestamp,
                price,
                color=color,
                s=100,
                marker="s",
                alpha=0.8,
                edgecolors="black",
                zorder=4,
            )

        # 计算交易统计
        total_trades = day_stats["total_trades"]
        win_trades = day_stats["win_trades"]
        loss_trades = day_stats["loss_trades"]
        win_ratio = (win_trades / total_trades * 100) if total_trades > 0 else 0

        # 计算盈亏比
        avg_win = (
            day_stats["avg_win"]
            if "avg_win" in day_stats and not pd.isna(day_stats["avg_win"])
            else 0
        )
        avg_loss = (
            day_stats["avg_loss"]
            if "avg_loss" in day_stats
            and not pd.isna(day_stats["avg_loss"])
            and day_stats["avg_loss"] != 0
            else -0.001
        )
        profit_loss_ratio = (
            abs(avg_win / avg_loss) if abs(avg_loss) > 0 else float("inf")
        )

        daily_return = day_stats["daily_return"] * 100  # 转换为百分比

        # 设置图表标题和标签
        date_str = pd.to_datetime(date).strftime("%Y-%m-%d")
        plt.title(f"交易记录 ({date_str})", fontsize=16, fontweight="bold")
        plt.xlabel("时间", fontsize=12)
        plt.ylabel("价格", fontsize=12)

        # 添加文本框显示统计信息
        info_text = (
            f"日收益率: {daily_return:.2f}%\n"
            f"交易次数: {total_trades}次\n"
            f"胜率: {win_ratio:.1f}%({win_trades}/{total_trades})\n"
            f"盈亏比: {profit_loss_ratio:.2f}\n"
            f"平均盈利: {avg_win*100:.2f}%\n"
            f"平均亏损: {abs(avg_loss)*100:.2f}%"
        )

        plt.figtext(
            0.02,
            0.02,
            info_text,
            bbox=dict(facecolor="white", alpha=0.8, boxstyle="round,pad=0.5"),
            fontsize=12,
        )

        # 设置x轴时间格式
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        plt.gca().xaxis.set_major_locator(mdates.HourLocator(interval=1))
        plt.xticks(rotation=45)

        # 添加图例
        from matplotlib.lines import Line2D

        custom_lines = [
            Line2D(
                [0],
                [0],
                marker="^",
                color="w",
                markerfacecolor="green",
                markersize=10,
                label="多头开仓",
            ),
            Line2D(
                [0],
                [0],
                marker="v",
                color="w",
                markerfacecolor="red",
                markersize=10,
                label="空头开仓",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor="lime",
                markersize=10,
                label="盈利平仓",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor="tomato",
                markersize=10,
                label="亏损平仓",
            ),
        ]
        plt.legend(handles=custom_lines, loc="best")

        # 添加网格
        plt.grid(True, linestyle="--", alpha=0.6)

        # 优化布局
        plt.tight_layout()

        # 保存图表
        plt.savefig(f"{output_dir}/trades_{date_str}.png", dpi=300, bbox_inches="tight")
        plt.close()

        chart_count += 1

    logger.info(f"已生成{chart_count}张交易记录图表，保存在{output_dir}目录")

    return chart_count


def evaluate_daily_binary_classification_trading_strategy(
    prediction_df,
    outputdir,
    transaction_cost=0.0005,
    plot_daily_trade=True,
    plot_trade_performance=True,
):
    """
    按天评估二分类模型的交易策略，每天独立计算，不跨天持仓
    信号为1表示多头，信号为0表示空头
    置信度超过阈值就朝预测方向开仓，持仓30分钟自动平仓，不设置止盈止损

    Args:
        prediction_df: 包含预测结果的DataFrame，需包含timestamp, predicted, actual_return, actual_close列
        outputdir: 输出目录
        transaction_cost: 交易成本（单边）
        plot_daily_trade: 是否绘制每日交易图表
        plot_trade_performance: 是否绘制策略表现图表

    Returns:
        包含策略表现指标的字典
    """
    logger.info("开始按天评估二分类模型交易策略...")

    # 复制DataFrame以避免修改原始数据
    df = prediction_df.copy()

    # 分析不同置信度的准确率
    analyze_binary_confidence_accuracy(
        df, output_dir=os.path.join(outputdir, "confidence_analysis")
    )

    # 确保时间戳是datetime类型
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 添加日期列，按日期分组
    df["date"] = df["timestamp"].dt.date

    # 获取所有日期
    all_dates = df["date"].unique()
    logger.info(f"共有 {len(all_dates)} 个交易日需要处理")

    # 使用并行处理加速计算
    all_results = []
    all_stats = []

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有日期的计算任务
        future_to_date = {
            executor.submit(
                process_single_day_binary2, df[df["date"] == date], transaction_cost
            ): date
            for date in all_dates
        }

        # 收集结果
        for future in tqdm(
            as_completed(future_to_date), total=len(all_dates), desc="处理交易日"
        ):
            date = future_to_date[future]
            try:
                day_result, day_stats = future.result()
                all_results.append(day_result)
                all_stats.append(day_stats)
            except Exception as exc:
                logger.error(f"日期 {date} 处理出错: {exc}")

    # 合并所有结果
    if all_results:
        result_df = pd.concat(all_results, ignore_index=True)
    else:
        logger.warning("没有有效的处理结果")
        return None

    # 创建每日统计数据框
    stats_df = pd.DataFrame(all_stats)

    # 计算整体策略统计
    total_trades = stats_df["total_trades"].sum()
    win_trades = stats_df["win_trades"].sum()
    win_ratio = (win_trades / total_trades * 100) if total_trades > 0 else 0

    # 计算平均盈亏（考虑交易次数加权）
    avg_win = (
        (stats_df["avg_win"] * stats_df["win_trades"]).sum() / win_trades
        if win_trades > 0
        else 0
    )
    avg_loss = (
        (stats_df["avg_loss"] * stats_df["loss_trades"]).sum()
        / (total_trades - win_trades)
        if (total_trades - win_trades) > 0
        else 0
    )

    # 计算盈亏比
    profit_factor = (
        abs(avg_win * win_trades / (avg_loss * (total_trades - win_trades)))
        if avg_loss != 0 and (total_trades - win_trades) > 0
        else float("inf")
    )

    # 计算累积收益
    daily_returns = stats_df["daily_return"] + 1  # 转换为收益率因子
    cumulative_return = daily_returns.prod() - 1  # 累积收益率

    # 计算年化收益率
    start_time = df["timestamp"].min()
    end_time = df["timestamp"].max()
    years = (end_time - start_time).days / 365.0
    annualized_return = (1 + cumulative_return) ** (1 / years) - 1 if years > 0 else 0

    # 计算夏普比率
    daily_returns_series = stats_df["daily_return"]
    mean_daily_return = daily_returns_series.mean()
    std_daily_return = daily_returns_series.std()
    trading_days_per_year = 365  # 加密货币全年交易

    sharpe_ratio = (
        (mean_daily_return / std_daily_return * np.sqrt(trading_days_per_year))
        if std_daily_return > 0
        else 0
    )

    # 计算最大回撤
    def calculate_max_drawdown(returns):
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns / running_max) - 1
        return drawdown.min()

    max_drawdown = calculate_max_drawdown(daily_returns_series)

    # 计算最大资金收益和亏损
    cum_returns = (1 + daily_returns_series).cumprod()
    max_capital_gain = cum_returns.max() - 1
    max_capital_loss = (cum_returns.min() - 1) if cum_returns.min() < 1 else 0

    # 打印交易统计
    logger.info(f"总交易次数: {total_trades}")
    logger.info(f"胜率: {win_ratio:.2f}%")
    logger.info(f"平均盈利: {avg_win:.4f}")
    logger.info(f"平均亏损: {avg_loss:.4f}")
    logger.info(f"盈亏比: {profit_factor:.2f}")
    logger.info(f"年化收益率: {annualized_return:.4f}")
    logger.info(f"夏普比率: {sharpe_ratio:.4f}")
    logger.info(f"最大回撤: {max_drawdown:.4f}")
    logger.info(f"实际最大资金亏损: {max_capital_loss:.4f}")
    logger.info(f"实际最大资金收益率: {max_capital_gain:.4f}")
    logger.info(f"实际最终收益率: {cumulative_return:.4f}")

    # 绘制策略表现图表
    if plot_trade_performance:
        plot_strategy_performance(stats_df, outputdir, "binary_classification")

    # 绘制所有开仓记录图表
    if plot_daily_trade:
        plot_daily_trades(
            stats_df=stats_df,
            prediction_df=prediction_df,
            output_dir=os.path.join(outputdir, "daily_binary_trades"),
        )

    # 保存交易结果
    result_df.to_csv(
        os.path.join(outputdir, "binary_classification_trading_results.csv"),
        index=False,
    )

    # 保存每日统计结果
    stats_df.to_csv(
        os.path.join(outputdir, "binary_classification_stats.csv"), index=False
    )

    # 返回结果
    return {
        "total_trades": total_trades,
        "win_ratio": win_ratio,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "strategy_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "max_capital_loss": max_capital_loss,
        "max_capital_gain": max_capital_gain,
        "cumulative_return": cumulative_return,
        "results_df": result_df,
        "stats_df": stats_df,
    }


def process_single_day_binary(day_df, transaction_cost=0.0005):
    """
    处理单天的二分类交易数据，信号为1表示多头，信号为0表示空头
    置信度超过阈值就朝预测方向开仓，持仓30分钟自动平仓，不设置止盈止损

    Args:
        day_df: 单天的DataFrame数据
        transaction_cost: 交易成本（单边）

    Returns:
        处理后的当天结果DataFrame和交易统计信息
    """
    # 复制DataFrame以避免修改原始数据
    df = day_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.reset_index(drop=True)

    # 初始化列
    df["active_positions"] = 0  # 活跃仓位数量
    df["trade_return"] = 0.0  # 该时间点的交易收益率
    df["trade_cost"] = 0.0  # 该时间点的交易成本
    df["signal_confidence"] = 0.0  # 信号置信度

    # 活跃仓位列表，每个仓位是一个字典
    active_positions = []

    # 用于统计的变量
    total_closed_positions = 0
    total_winning_trades = 0
    total_losing_trades = 0
    winning_returns = []
    losing_returns = []

    long_signals = 0  # 做多信号计数
    short_signals = 0  # 做空信号计数

    trade_entries = []  # 记录交易记录: (时间, 价格, 信号方向, 动作, 收益率)

    # 遍历时间点模拟交易
    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        signal = df.iloc[i]["predicted"]  # 1=做多, 0=做空

        # 统计信号
        if signal == 1:
            long_signals += 1
        elif signal == 0:
            short_signals += 1

        # 检查置信度是否达到阈值
        has_confidence = True
        current_confidence = 0.0

        if "prob_negative" in df.columns and "prob_positive" in df.columns:
            prob_negative = df.iloc[i]["prob_negative"]  # 做空概率
            prob_positive = df.iloc[i]["prob_positive"]  # 做多概率

            if signal == 0:  # 做空信号
                current_confidence = prob_negative
                if (
                    prob_negative < config.min_probability
                    or prob_negative > config.max_probability
                ):
                    has_confidence = False
            else:  # 做多信号
                current_confidence = prob_positive
                if (
                    prob_positive < config.min_probability
                    or prob_positive > config.max_probability
                ):
                    has_confidence = False

            df.loc[i, "signal_confidence"] = current_confidence

        # 1. 检查信号是否可以开仓
        if has_confidence:
            # 根据信号方向确定仓位方向
            position_direction = 1 if signal == 1 else -1

            # 开仓
            new_position = {
                "direction": position_direction,  # 1=多头, -1=空头
                "entry_price": current_price,
                "entry_time": current_time,
                "confidence": current_confidence,
                "position_id": len(active_positions),  # 唯一标识符
            }
            active_positions.append(new_position)

            # 记录交易成本
            df.loc[i, "trade_cost"] += transaction_cost
            # 记录实际开仓信号
            trade_entries.append(
                (current_time, current_price, position_direction, "open", 0)
            )

        # 2. 更新仓位计数
        df.loc[i, "active_positions"] = len(active_positions)

        # 3. 检查每个活跃仓位是否需要平仓（30分钟自动平仓）
        closed_positions = []

        for pos_idx, position in enumerate(active_positions):
            # 计算持仓时间（分钟）
            holding_time = (current_time - position["entry_time"]).total_seconds() / 60

            # 检查平仓条件
            close_position = False
            reason = ""

            # a. 持仓30分钟自动平仓
            if holding_time >= 30:
                close_position = True
                reason = "30分钟自动平仓"

            # b. 强制日内平仓 - 当前时点是当天最后一个时间点
            elif i == len(df) - 1:
                close_position = True
                reason = "日内强制平仓"

            # 执行平仓
            if close_position:
                # 计算收益率
                if position["direction"] == 1:  # 多头
                    price_return = (current_price / position["entry_price"]) - 1
                else:  # 空头
                    price_return = 1 - (current_price / position["entry_price"])

                # 计算交易收益和成本
                trade_return = price_return - transaction_cost

                # 记录平仓信号，添加收益率信息
                trade_entries.append(
                    (
                        current_time,
                        current_price,
                        position["direction"],
                        "close",
                        trade_return,
                    )
                )

                # 记录交易结果
                position["exit_price"] = current_price
                position["exit_time"] = current_time
                position["return"] = trade_return
                position["reason"] = reason

                # 更新统计数据
                total_closed_positions += 1
                if trade_return > 0:
                    total_winning_trades += 1
                    winning_returns.append(trade_return)
                else:
                    total_losing_trades += 1
                    losing_returns.append(trade_return)

                # 记录平仓信息
                df.loc[i, "trade_return"] += trade_return
                df.loc[i, "trade_cost"] += transaction_cost

                # 标记要删除的位置
                closed_positions.append(pos_idx)

        # 从活跃仓位中移除已平仓的位置（从大到小排序，避免索引问题）
        for idx in sorted(closed_positions, reverse=True):
            del active_positions[idx]

    total_trades = total_closed_positions

    # 计算当天累积收益
    df["strategy_return"] = df["trade_return"]
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1

    # 计算基准收益（买入持有）
    df["period_return"] = df["actual_close"].pct_change(fill_method=None).fillna(0)
    df["cum_actual"] = (1 + df["period_return"]).cumprod() - 1

    # 计算当天交易统计
    stats = {
        "long_signals": long_signals,
        "short_signals": short_signals,
        "date": df["timestamp"].dt.date.iloc[0],
        "total_trades": total_trades,
        "win_trades": total_winning_trades,
        "loss_trades": total_losing_trades,
        "avg_win": np.mean(winning_returns) if winning_returns else 0,
        "avg_loss": np.mean(losing_returns) if losing_returns else 0,
        "daily_return": df["cum_strategy"].iloc[-1] if len(df) > 0 else 0,
        "benchmark_return": df["cum_actual"].iloc[-1] if len(df) > 0 else 0,
        "max_positions": df["active_positions"].max(),
        "trade_entries": trade_entries,
        "reason_30分钟自动平仓": sum(
            1 for entry in trade_entries if len(entry) > 4 and entry[3] == "close"
        ),
    }

    return df, stats


def evaluate_daily_classification_trading_strategy(
    prediction_df,
    outputdir,
    transaction_cost=0.0005,
    plot_daily_trade=True,
    plot_trade_performance=True,
):
    """
    按天评估分类模型的交易策略，每天独立计算，不跨天持仓

    Args:
        prediction_df: 包含预测结果的DataFrame，需包含timestamp, predicted, actual_return, actual_close列
        transaction_cost: 交易成本（单边）

    Returns:
        包含策略表现指标的字典和完整的结果DataFrame
    """
    logger.info("开始按天评估分类模型交易策略...")

    # 复制DataFrame以避免修改原始数据
    df = prediction_df.copy()

    # 分析不同置信度的准确率
    analyze_confidence_accuracy(
        df, output_dir=os.path.join(outputdir, "confidence_analysis")
    )
    # analyze_confidence_accuracy2(
    #     df, output_dir=os.path.join(outputdir, "confidence_analysis")
    # )

    # 确保时间戳是datetime类型
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 添加日期列，按日期分组
    df["date"] = df["timestamp"].dt.date

    # 获取所有日期
    all_dates = df["date"].unique()
    logger.info(f"共有 {len(all_dates)} 个交易日需要处理")

    # 使用并行处理加速计算
    all_results = []
    all_stats = []

    if config.use_strategy == "s1":
        func = process_single_day
    elif config.use_strategy == "s2":
        func = process_single_day2
    elif config.use_strategy == "s3":
        func = process_single_day_hybrid

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有日期的计算任务
        future_to_date = {
            executor.submit(func, df[df["date"] == date], transaction_cost): date
            for date in all_dates
        }

        # 收集结果
        for future in tqdm(
            as_completed(future_to_date), total=len(all_dates), desc="处理交易日"
        ):
            date = future_to_date[future]
            try:
                day_result, day_stats = future.result()
                all_results.append(day_result)
                all_stats.append(day_stats)
            except Exception as exc:
                logger.error(f"日期 {date} 处理出错: {exc}")

    # 合并所有结果
    if all_results:
        result_df = pd.concat(all_results, ignore_index=True)
    else:
        logger.warning("没有有效的处理结果")
        return None, None

    # 创建每日统计数据框
    stats_df = pd.DataFrame(all_stats)

    avg_correct_signal_confidence = (stats_df["avg_correct_signal_confidence"]).mean()
    avg_signal_confidence = (stats_df["avg_signal_confidence"]).mean()
    correct_confidence_ratio = (
        (stats_df["correct_confidence_ratio"] * stats_df["total_trades"]).sum()
        / stats_df["total_trades"].sum()
        if stats_df["total_trades"].sum() > 0
        else 0
    )
    logger.info(
        f"平均正确信号置信度: {avg_correct_signal_confidence:.4f}, "
        f"平均信号置信度: {avg_signal_confidence:.4f}, "
        f"正确置信度比例: {correct_confidence_ratio:.4f}"
    )

    # 计算整体策略统计
    total_trades = stats_df["total_trades"].sum()
    win_trades = stats_df["win_trades"].sum()
    win_ratio = (win_trades / total_trades * 100) if total_trades > 0 else 0

    # 计算平均盈亏（考虑交易次数加权）
    avg_win = (
        (stats_df["avg_win"] * stats_df["win_trades"]).sum() / win_trades
        if win_trades > 0
        else 0
    )
    avg_loss = (
        (stats_df["avg_loss"] * stats_df["loss_trades"]).sum()
        / (total_trades - win_trades)
        if (total_trades - win_trades) > 0
        else 0
    )

    # 计算盈亏比
    profit_factor = (
        abs(avg_win * win_trades / (avg_loss * (total_trades - win_trades)))
        if avg_loss != 0 and (total_trades - win_trades) > 0
        else float("inf")
    )

    # 计算累积收益
    daily_returns = stats_df["daily_return"] + 1  # 转换为收益率因子
    cumulative_return = daily_returns.prod() - 1  # 累积收益率

    # 计算年化收益率
    start_time = df["timestamp"].min()
    end_time = df["timestamp"].max()
    years = (end_time - start_time).days / 365.0
    annualized_return = (1 + cumulative_return) ** (1 / years) - 1 if years > 0 else 0

    # 计算夏普比率
    daily_returns_series = stats_df["daily_return"]
    mean_daily_return = daily_returns_series.mean()
    std_daily_return = daily_returns_series.std()
    trading_days_per_year = 365  # 加密货币全年交易

    sharpe_ratio = (
        (mean_daily_return / std_daily_return * np.sqrt(trading_days_per_year))
        if std_daily_return > 0
        else 0
    )

    # 计算最大回撤
    def calculate_max_drawdown(returns):
        # 将日收益率转换为累积收益率曲线
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns / running_max) - 1
        return drawdown.min()

    max_drawdown = calculate_max_drawdown(daily_returns_series)

    # 计算最大资金收益和亏损
    cum_returns = (1 + daily_returns_series).cumprod()
    max_capital_gain = cum_returns.max() - 1
    max_capital_loss = (cum_returns.min() - 1) if cum_returns.min() < 1 else 0

    # 统计平仓原因（整体）
    reason_columns = [col for col in stats_df.columns if col.startswith("reason_")]
    reason_stats = {}
    for col in reason_columns:
        reason = col.replace("reason_", "")
        reason_count = stats_df[col].sum()
        reason_stats[reason] = {
            "count": reason_count,
            "percentage": (
                (reason_count / total_trades * 100) if total_trades > 0 else 0
            ),
        }

    # 打印交易统计
    logger.info(f"总交易次数: {total_trades}")
    logger.info(f"胜率: {win_ratio:.2f}%")
    logger.info(f"平均盈利: {avg_win:.4f}")
    logger.info(f"平均亏损: {avg_loss:.4f}")
    logger.info(f"盈亏比: {profit_factor:.2f}")
    logger.info(f"年化收益率: {annualized_return:.4f}")
    logger.info(f"夏普比率: {sharpe_ratio:.4f}")
    logger.info(f"最大回撤: {max_drawdown:.4f}")
    logger.info(f"实际最大资金亏损: {max_capital_loss:.4f}")
    logger.info(f"实际最大资金收益率: {max_capital_gain:.4f}")
    logger.info(f"实际最终收益率: {cumulative_return:.4f}")

    # 打印平仓原因统计
    if total_trades > 0:
        logger.info("\n平仓原因统计:")
        for reason, stats in reason_stats.items():
            logger.info(f"{reason}: {stats['count']} 次 ({stats['percentage']:.1f}%)")

    # 绘制策略表现图表
    if plot_trade_performance:
        _ = plot_strategy_performance(stats_df, outputdir)
    # 绘制所有开仓记录图表
    if plot_daily_trade:
        _ = plot_daily_trades(
            stats_df=stats_df,
            prediction_df=prediction_df,
            output_dir=os.path.join(outputdir, "daily_trades"),
        )

    # 保存交易结果
    result_df.to_csv(
        os.path.join(outputdir, "daily_classification_trading_results.csv"),
        index=False,
    )

    # 保存每日统计结果
    stats_df.to_csv(
        os.path.join(outputdir, "daily_classification_stats.csv"), index=False
    )

    # 返回结果
    return {
        "total_trades": total_trades,
        "win_ratio": win_ratio,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "strategy_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "max_capital_loss": max_capital_loss,
        "max_capital_gain": max_capital_gain,
        "cumulative_return": cumulative_return,
        "results_df": result_df,
        "stats_df": stats_df,
    }


def evaluate_daily_regression_trading_strategy(prediction_df, transaction_cost=0.0005):
    """
    按天评估回归模型的交易策略，每天独立计算，不跨天持仓
    开仓条件：预期收益率达到min_return
    加仓条件：预期收益率达到min_additional_return后相同方向预测

    Args:
        prediction_df: 包含预测结果的DataFrame，需包含timestamp, predicted, actual_return, actual_close列
        transaction_cost: 交易成本（单边）

    Returns:
        包含策略表现指标的字典和完整的结果DataFrame
    """
    logger.info("开始按天评估回归模型交易策略...")

    # 复制DataFrame以避免修改原始数据
    df = prediction_df.copy()

    # 确保时间戳是datetime类型
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 添加日期列，按日期分组
    df["date"] = df["timestamp"].dt.date

    # 获取所有日期
    all_dates = df["date"].unique()
    logger.info(f"共有 {len(all_dates)} 个交易日需要处理")

    # 使用并行处理加速计算
    all_results = []
    all_stats = []

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有日期的计算任务
        future_to_date = {
            executor.submit(
                process_single_day_regression, df[df["date"] == date], transaction_cost
            ): date
            for date in all_dates
        }

        # 收集结果
        for future in tqdm(
            as_completed(future_to_date), total=len(all_dates), desc="处理交易日"
        ):
            date = future_to_date[future]
            try:
                day_result, day_stats = future.result()
                all_results.append(day_result)
                all_stats.append(day_stats)
            except Exception as exc:
                logger.error(f"日期 {date} 处理出错: {exc}")

    # 合并所有结果
    if all_results:
        result_df = pd.concat(all_results, ignore_index=True)
    else:
        logger.warning("没有有效的处理结果")
        return None, None

    # 创建每日统计数据框
    stats_df = pd.DataFrame(all_stats)

    # 计算信号统计
    total_long_signals = stats_df["long_signals"].sum()
    total_short_signals = stats_df["short_signals"].sum()
    total_neutral_signals = stats_df["neutral_signals"].sum()
    logger.info(
        f"信号统计: 做多: {total_long_signals}, 做空: {total_short_signals}, 中性: {total_neutral_signals}"
    )

    # 计算整体策略统计
    total_trades = stats_df["total_trades"].sum()
    win_trades = stats_df["win_trades"].sum()
    win_ratio = (win_trades / total_trades * 100) if total_trades > 0 else 0

    # 计算平均盈亏（考虑交易次数加权）
    avg_win = (
        (stats_df["avg_win"] * stats_df["win_trades"]).sum() / win_trades
        if win_trades > 0
        else 0
    )
    avg_loss = (
        (stats_df["avg_loss"] * stats_df["loss_trades"]).sum()
        / (total_trades - win_trades)
        if (total_trades - win_trades) > 0
        else 0
    )

    # 计算盈亏比
    profit_factor = (
        abs(avg_win * win_trades / (avg_loss * (total_trades - win_trades)))
        if avg_loss != 0 and (total_trades - win_trades) > 0
        else float("inf")
    )

    # 计算累积收益
    daily_returns = stats_df["daily_return"] + 1  # 转换为收益率因子
    cumulative_return = daily_returns.prod() - 1  # 累积收益率

    # 计算年化收益率
    start_time = df["timestamp"].min()
    end_time = df["timestamp"].max()
    years = (end_time - start_time).days / 365.0
    annualized_return = (1 + cumulative_return) ** (1 / years) - 1 if years > 0 else 0

    # 计算夏普比率
    daily_returns_series = stats_df["daily_return"]
    mean_daily_return = daily_returns_series.mean()
    std_daily_return = daily_returns_series.std()
    trading_days_per_year = 365  # 加密货币全年交易

    sharpe_ratio = (
        (mean_daily_return / std_daily_return * np.sqrt(trading_days_per_year))
        if std_daily_return > 0
        else 0
    )

    # 计算最大回撤
    def calculate_max_drawdown(returns):
        # 将日收益率转换为累积收益率曲线
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns / running_max) - 1
        return drawdown.min()

    max_drawdown = calculate_max_drawdown(daily_returns_series)

    # 计算最大资金收益和亏损
    cum_returns = (1 + daily_returns_series).cumprod()
    max_capital_gain = cum_returns.max() - 1
    max_capital_loss = (cum_returns.min() - 1) if cum_returns.min() < 1 else 0

    # 统计平仓原因（整体）
    reason_columns = [col for col in stats_df.columns if col.startswith("reason_")]
    reason_stats = {}
    for col in reason_columns:
        reason = col.replace("reason_", "")
        reason_count = stats_df[col].sum()
        reason_stats[reason] = {
            "count": reason_count,
            "percentage": (
                (reason_count / total_trades * 100) if total_trades > 0 else 0
            ),
        }

    # 打印交易统计
    logger.info(f"总交易次数: {total_trades}")
    logger.info(f"胜率: {win_ratio:.2f}%")
    logger.info(f"平均盈利: {avg_win:.4f}")
    logger.info(f"平均亏损: {avg_loss:.4f}")
    logger.info(f"盈亏比: {profit_factor:.2f}")
    logger.info(f"年化收益率: {annualized_return:.4f}")
    logger.info(f"夏普比率: {sharpe_ratio:.4f}")
    logger.info(f"最大回撤: {max_drawdown:.4f}")
    logger.info(f"实际最大资金亏损: {max_capital_loss:.4f}")
    logger.info(f"实际最大资金收益率: {max_capital_gain:.4f}")
    logger.info(f"实际最终收益率: {cumulative_return:.4f}")

    # 打印平仓原因统计
    if total_trades > 0:
        logger.info("\n平仓原因统计:")
        for reason, stats in reason_stats.items():
            logger.info(f"{reason}: {stats['count']} 次 ({stats['percentage']:.1f}%)")

    # 绘制策略表现图表
    _ = plot_strategy_performance(stats_df, config.modeldir, "daily_regression")

    # 绘制所有开仓记录图表
    _ = plot_daily_trades(
        stats_df=stats_df,
        prediction_df=prediction_df,
        output_dir=os.path.join(config.modeldir, "daily_regression_trades"),
    )

    # 保存交易结果
    result_df.to_csv(
        os.path.join(config.modeldir, "daily_regression_trading_results.csv"),
        index=False,
    )

    # 保存每日统计结果
    stats_df.to_csv(
        os.path.join(config.modeldir, "daily_regression_stats.csv"), index=False
    )

    # 返回结果
    return {
        "total_trades": total_trades,
        "win_ratio": win_ratio,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "strategy_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "max_capital_loss": max_capital_loss,
        "max_capital_gain": max_capital_gain,
        "cumulative_return": cumulative_return,
        "results_df": result_df,
        "stats_df": stats_df,
    }


def process_single_day_regression(day_df, transaction_cost=0.0005):
    """
    处理单天的回归模型交易数据，只在当天开仓和平仓，不跨天持仓
    实现加仓和全仓位平仓的交易策略，类似分类策略但使用回归模型的开仓条件
    开仓条件：预期收益率达到min_return
    加仓条件：预期收益率达到min_additional_return后相同方向预测

    Args:
        day_df: 单天的DataFrame数据
        transaction_cost: 交易成本（单边）

    Returns:
        处理后的当天结果DataFrame和交易统计信息
    """
    # 复制DataFrame以避免修改原始数据
    df = day_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # 重置索引,从0开始
    df = df.reset_index(drop=True)

    # 初始化列
    df["position"] = 0  # 当前持仓：1=多头，-1=空头，0=不持仓
    df["position_count"] = 0  # 当前持仓次数
    df["entry_price"] = 0.0  # 开仓价格(加权平均)
    df["entry_time"] = pd.NaT  # 首次开仓时间
    df["last_entry_time"] = pd.NaT  # 最后一次加仓时间
    df["exit_price"] = 0.0  # 平仓价格
    df["exit_time"] = pd.NaT  # 平仓时间
    df["trade_return"] = 0.0  # 交易收益率
    df["trade_cost"] = 0.0  # 交易成本
    df["reason"] = ""  # 平仓原因

    # 当前持仓信息
    position = 0  # 持仓方向
    position_count = 0  # 持仓次数
    entries = []  # 记录每次开仓/加仓的[价格, 时间, 预测收益率]
    entry_time = None  # 首次开仓时间
    last_entry_time = None  # 最后一次加仓时间
    last_trade_time = None  # 用于交易间隔控制

    # 用于统计的变量
    long_signals = 0
    short_signals = 0
    neutral_signals = 0

    only_long = config.only_direct == "long"
    only_short = config.only_direct == "short"
    trade_entries = []  # 记录交易记录: (时间, 价格, 信号方向, 动作, 收益率)

    # 遍历时间点模拟交易
    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        predicted_return = df.iloc[i]["predicted"]  # 回归模型预测的收益率

        # 统计信号类型
        if predicted_return >= config.min_return:
            long_signals += 1
            signal_direction = 1
        elif predicted_return <= -config.min_return:
            short_signals += 1
            signal_direction = -1
        else:
            neutral_signals += 1
            signal_direction = 0

        # 未持仓时考虑开仓
        if position == 0:
            # 检查开仓条件：预期收益率达到阈值
            open_new_position = False
            new_direction = 0

            # 检查做多条件
            if predicted_return >= config.min_return and not only_short:
                open_new_position = True
                new_direction = 1

            # 检查做空条件
            elif predicted_return <= -config.min_return and not only_long:
                open_new_position = True
                new_direction = -1

            # 执行开仓
            if open_new_position:
                # 检查交易间隔
                if (
                    last_trade_time is None
                    or (current_time - last_trade_time).total_seconds() / 60
                    >= config.min_signal_interval
                ):

                    # 开仓
                    position = new_direction
                    position_count = 1
                    entries = [[current_price, current_time, predicted_return]]
                    entry_time = current_time
                    last_entry_time = current_time

                    # 记录开仓信息
                    df.loc[i, "position"] = position
                    df.loc[i, "position_count"] = position_count
                    df.loc[i, "entry_price"] = current_price
                    df.loc[i, "entry_time"] = entry_time
                    df.loc[i, "last_entry_time"] = last_entry_time
                    df.loc[i, "trade_cost"] = transaction_cost
                    # 记录实际开仓信号
                    trade_entries.append(
                        (current_time, current_price, position, "open", 0)
                    )

        # 已持仓时考虑加仓或平仓
        elif position != 0:
            # 计算当前持仓时间（分钟）- 从最后一次加仓开始计算
            holding_time = (current_time - last_entry_time).total_seconds() / 60

            # 计算当前总体收益率（考虑做多和做空）
            avg_entry_price = sum(entry[0] for entry in entries) / len(entries)
            if position == 1:  # 多头
                current_return = (current_price / avg_entry_price) - 1
                current_loss = current_return * position_count
            else:  # 空头
                current_return = 1 - (current_price / avg_entry_price)
                current_loss = current_return * position_count

            # 1. 检查是否为相同方向的信号(加仓条件)
            should_add_position = False

            if (
                position == 1
                and predicted_return >= config.min_return  # 多头加仓条件
                and current_return > config.min_additional_return
                and (current_time - last_entry_time).total_seconds() / 60
                >= config.min_signal_interval
            ):
                should_add_position = True

            elif (
                position == -1
                and predicted_return <= -config.min_return  # 空头加仓条件
                and current_return > config.min_additional_return
                and (current_time - last_entry_time).total_seconds() / 60
                >= config.min_signal_interval
            ):
                should_add_position = True

            if should_add_position:
                # 执行加仓
                position_count += 1
                entries.append([current_price, current_time, predicted_return])
                last_entry_time = current_time

                # 计算加权平均持仓价格
                avg_entry_price = sum(entry[0] for entry in entries) / len(entries)

                # 更新记录
                df.loc[i, "position"] = position
                df.loc[i, "position_count"] = position_count
                df.loc[i, "entry_price"] = avg_entry_price
                df.loc[i, "last_entry_time"] = last_entry_time
                df.loc[i, "trade_cost"] += transaction_cost  # 加仓也产生交易成本
                trade_entries.append((current_time, current_price, position, "open", 0))

            else:
                # 2. 检查平仓条件
                close_position = False
                reason = ""

                # a. 止盈
                if current_return >= config.take_profit:
                    close_position = True
                    reason = "止盈"

                # b. 止损
                elif current_loss <= -config.max_drawdown:
                    close_position = True
                    reason = "止损"

                # c. 最大持仓时间 - 从最后一次加仓开始计算
                elif holding_time >= config.max_hold_time:
                    close_position = True
                    reason = "到期平仓"

                # d. 反向信号（如果预测收益率与当前持仓方向相反且达到开仓阈值）
                elif (position == 1 and predicted_return <= -config.min_return) or (
                    position == -1 and predicted_return >= config.min_return
                ):
                    close_position = True
                    reason = "反向信号"

                # e. 强制日内平仓 - 当前时点是当天最后一个时间点
                elif i == len(df) - 1:
                    close_position = True
                    reason = "日内强制平仓"

                # 执行平仓
                if close_position:
                    # 记录平仓信息
                    df.loc[i, "position"] = 0
                    df.loc[i, "position_count"] = 0
                    df.loc[i, "exit_price"] = current_price
                    df.loc[i, "exit_time"] = current_time
                    df.loc[i, "trade_cost"] += (
                        transaction_cost * position_count
                    )  # 每个仓位都产生平仓成本
                    df.loc[i, "reason"] = reason

                    # 计算总交易收益 - 考虑所有仓位
                    trade_return = 0
                    if position == 1:  # 多头平仓
                        trade_return = (
                            (current_price / avg_entry_price)
                            - 1
                            - df.loc[i, "trade_cost"]
                        ) * position_count
                    else:  # 空头平仓
                        trade_return = (
                            1
                            - (current_price / avg_entry_price)
                            - df.loc[i, "trade_cost"]
                        ) * position_count

                    df.loc[i, "trade_return"] = trade_return
                    # 记录平仓信号，添加收益率信息
                    trade_entries.append(
                        (current_time, current_price, position, "close", trade_return)
                    )

                    # 更新交易状态
                    position = 0
                    position_count = 0
                    entries = []
                    last_trade_time = current_time
                else:
                    # 如果不平仓，则继续持有
                    df.loc[i, "position"] = position
                    df.loc[i, "position_count"] = position_count

    # 计算当天交易统计
    trades = df[df["trade_return"] != 0].copy()
    total_trades = len(trades)

    # 计算当天累积收益
    df["strategy_return"] = np.zeros(len(df))
    df.loc[trades.index, "strategy_return"] = trades["trade_return"]
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1

    # 计算基准收益（买入持有）
    df["period_return"] = df["actual_close"].pct_change(fill_method=None).fillna(0)
    df["cum_actual"] = (1 + df["period_return"]).cumprod() - 1

    # 计算当天交易统计
    stats = {
        "long_signals": long_signals,
        "short_signals": short_signals,
        "neutral_signals": neutral_signals,
        "date": df["timestamp"].dt.date.iloc[0],
        "total_trades": total_trades,
        "win_trades": (
            len(trades[trades["trade_return"] > 0]) if total_trades > 0 else 0
        ),
        "loss_trades": (
            len(trades[trades["trade_return"] < 0]) if total_trades > 0 else 0
        ),
        "avg_win": (
            trades[trades["trade_return"] > 0]["trade_return"].mean()
            if total_trades > 0 and len(trades[trades["trade_return"] > 0]) > 0
            else 0
        ),
        "avg_loss": (
            trades[trades["trade_return"] < 0]["trade_return"].mean()
            if total_trades > 0 and len(trades[trades["trade_return"] < 0]) > 0
            else 0
        ),
        "daily_return": df["cum_strategy"].iloc[-1] if len(df) > 0 else 0,
        "benchmark_return": df["cum_actual"].iloc[-1] if len(df) > 0 else 0,
        "trade_entries": trade_entries,
    }

    # 添加平仓原因统计
    if total_trades > 0:
        reason_counts = trades["reason"].value_counts()
        for reason, count in reason_counts.items():
            stats[f"reason_{reason}"] = count

    return df, stats
