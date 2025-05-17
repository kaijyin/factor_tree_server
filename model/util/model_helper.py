import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import List
import sys
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# 将上层目录添加到模块搜索路径
sys.path.append("/home/yin/code/agent/factor_tree_server")
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lgbm_model_training.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def analyze_confidence_accuracy(df, output_dir=None):
    """
    分析模型在不同置信度区间的信号(-1 or 1)的平均正确率

    Args:
        df: 预测结果DataFrame，需包含predicted、actual、prob_class_0、prob_class_2列
        output_dir: 输出目录，如果指定则保存结果和图表

    Returns:
        DataFrame: 包含各置信度区间分析数据
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import os

    # 检查必要的列是否存在
    required_cols = ["predicted", "actual", "prob_class_0", "prob_class_2"]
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

    # 添加是否预测正确的列
    signal_df["is_correct"] = signal_df["predicted"] == signal_df["actual"]

    # 定义20个置信度区间，每个区间5%
    bins = np.linspace(0, 1, 21)  # [0, 0.05, 0.1, ..., 1.0]
    labels = [
        f"{int(100*low)}-{int(100*high)}%" for low, high in zip(bins[:-1], bins[1:])
    ]

    # 给每行数据分配置信度区间
    signal_df["conf_bin"] = pd.cut(
        signal_df["confidence"], bins=bins, labels=labels, include_lowest=True
    )

    # 按区间统计结果
    stats = []

    # 遍历每个置信度区间
    for conf_bin in labels:
        bin_df = signal_df[signal_df["conf_bin"] == conf_bin]
        total_count = len(bin_df)

        if total_count == 0:
            stats.append(
                {
                    "置信度区间": conf_bin,
                    "信号总数": 0,
                    "正确率": float("nan"),
                    "多头信号数": 0,
                    "多头正确率": float("nan"),
                    "空头信号数": 0,
                    "空头正确率": float("nan"),
                }
            )
            continue

        # 总体统计
        correct_count = bin_df["is_correct"].sum()
        accuracy = correct_count / total_count

        # 多头信号统计
        long_df = bin_df[bin_df["predicted"] == 1]
        long_count = len(long_df)
        long_accuracy = long_df["is_correct"].mean() if long_count > 0 else float("nan")

        # 空头信号统计
        short_df = bin_df[bin_df["predicted"] == -1]
        short_count = len(short_df)
        short_accuracy = (
            short_df["is_correct"].mean() if short_count > 0 else float("nan")
        )

        stats.append(
            {
                "置信度区间": conf_bin,
                "信号总数": total_count,
                "正确率": accuracy,
                "多头信号数": long_count,
                "多头正确率": long_accuracy,
                "空头信号数": short_count,
                "空头正确率": short_accuracy,
            }
        )

    # 创建结果数据框
    result_df = pd.DataFrame(stats)
    result_df = result_df.set_index("置信度区间")

    # 打印表格结果
    logger.info("\n不同置信度区间的信号准确率分析:")
    for idx, row in result_df.iterrows():
        if np.isnan(row["正确率"]):
            logger.info(f"{idx}: 无信号")
            continue

        logger.info(
            f"{idx}: 总数={row['信号总数']}, 正确率={row['正确率']:.2%} "
            f"(多头={row['多头信号数']}个, 正确率={row['多头正确率']:.2%}; "
            f"空头={row['空头信号数']}个, 正确率={row['空头正确率']:.2%})"
        )

    # 如果指定了输出目录，绘制图表
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 保存CSV结果
        csv_path = os.path.join(output_dir, "confidence_accuracy.csv")
        result_df.to_csv(csv_path)

        # 创建可视化图表
        from matplotlib import rcParams

        rcParams["font.family"] = "sans-serif"
        rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "Microsoft YaHei",
        ]

        plt.figure(figsize=(14, 8))

        # 绘制柱状图
        ax = plt.subplot(111)
        bars = ax.bar(
            result_df.index,
            result_df["正确率"],
            alpha=0.7,
            color="#1f77b4",
            label="总体正确率",
        )

        # 添加多空信号正确率曲线
        ax.plot(
            result_df.index,
            result_df["多头正确率"],
            "go-",
            linewidth=2,
            label="多头信号正确率",
        )
        ax.plot(
            result_df.index,
            result_df["空头正确率"],
            "ro-",
            linewidth=2,
            label="空头信号正确率",
        )

        # 添加随机基准线
        ax.axhline(
            y=0.5, color="gray", linestyle="--", alpha=0.7, label="随机基准(50%)"
        )

        # 添加数据标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if not np.isnan(height):
                count = result_df["信号总数"].iloc[i]
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.02,
                    f"{height:.2f}\n({count}个)",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        # 设置图表样式
        plt.title("不同置信度区间的信号预测准确率", fontsize=15)
        plt.xlabel("置信度区间", fontsize=12)
        plt.ylabel("正确率", fontsize=12)
        plt.xticks(rotation=45)
        plt.ylim(0, 1.05)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="best")
        plt.tight_layout()

        # 保存图表
        plt.savefig(os.path.join(output_dir, "confidence_accuracy.png"), dpi=300)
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


def process_single_day(day_df, transaction_cost=0.0005):
    """
    处理单天的交易数据，只在当天开仓和平仓，不跨天持仓
    实现加仓和全仓位平仓的交易策略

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
    only_short = config.only_direct != "long"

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
                    last_trade_time is None
                    or (current_time - last_trade_time).total_seconds() / 60
                    >= config.min_signal_interval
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
    实现独立仓位管理，每个仓位有自己的止盈止损条件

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
    only_short = config.only_direct != "long"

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

    # 计算当天交易统计
    trades = df[df["trade_return"] != 0].copy()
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
    }

    # 添加平仓原因统计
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
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import glob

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


def evaluate_daily_classification_trading_strategy(
    prediction_df, transaction_cost=0.0005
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

    if config.use_strategy == "all":
        func = process_single_day2
    else:
        func = process_single_day

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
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
    singnal_0 = stats_df["signal_0"].sum()
    singnal_1 = stats_df["signal_1"].sum()
    singnal_2 = stats_df["signal_2"].sum()
    logger.info(f"信号统计: 0: {singnal_0}, 1: {singnal_1}, 2: {singnal_2}")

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

    # 计算基准收益
    benchmark_cumulative_return = (stats_df["benchmark_return"] + 1).prod() - 1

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

    # 可视化策略收益（替换原有代码）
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
        os.path.join(config.modeldir, "daily_classification_trading_strategy.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 保存交易结果
    result_df.to_csv(
        os.path.join(config.modeldir, "daily_classification_trading_results.csv"),
        index=False,
    )

    # 保存每日统计结果
    stats_df.to_csv(
        os.path.join(config.modeldir, "daily_classification_stats.csv"), index=False
    )

    plot_daily_signals(df, output_dir=os.path.join(config.modeldir, "signal_days"))
    #  在模型评估后调用
    analyze_confidence_accuracy(
        df, output_dir=os.path.join(config.modeldir, "confidence_analysis")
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


def evaluate_classification_trading_strategy(
    prediction_df: pd.DataFrame,
    transaction_cost: float = 0.0005,
):
    """
    评估分类模型的交易策略，包含完整的开平仓逻辑、止盈止损和最大持仓时间限制

    Args:
        prediction_df: 包含预测结果的DataFrame，需包含timestamp, predicted, actual_return, actual_close列
        transaction_cost: 交易成本（单边）

    Returns:
        包含策略表现指标的字典
    """
    logger.info("开始评估分类模型交易策略...")

    # 复制DataFrame以避免修改原始数据
    df = prediction_df.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 初始化列
    df["position"] = 0  # 当前持仓：1=多头，-1=空头，0=不持仓
    df["entry_price"] = 0.0  # 开仓价格
    df["entry_time"] = pd.NaT  # 开仓时间
    df["exit_price"] = 0.0  # 平仓价格
    df["exit_time"] = pd.NaT  # 平仓时间
    df["trade_return"] = 0.0  # 交易收益率
    df["trade_cost"] = 0.0  # 交易成本
    df["reason"] = ""  # 平仓原因

    # 添加连续信号计数
    df["signal_same"] = (df["predicted"] == df["predicted"].shift(1)).astype(int)
    df["signal_group"] = (~df["signal_same"]).cumsum()
    df["signal_streak"] = df.groupby("signal_group")["signal_same"].cumsum() + 1

    # 当前持仓信息
    position = 0
    entry_price = 0.0
    entry_time = None
    last_trade_time = None

    # 遍历时间点模拟交易
    for i in range(len(df)):
        current_time = df.iloc[i]["timestamp"]
        current_price = df.iloc[i]["actual_close"]
        signal = df.iloc[i]["predicted"]
        signal_streak = df.iloc[i]["signal_streak"]

        # 检查是否有足够的置信度
        has_confidence = True
        if (
            "prob_class_0" in df.columns
            and "prob_class_1" in df.columns
            and "prob_class_2" in df.columns
        ):
            prob_short = df.iloc[i]["prob_class_0"]  # 做空概率
            prob_long = df.iloc[i]["prob_class_2"]  # 做多概率

            if signal == -1 and prob_short < config.min_probability:
                has_confidence = False
            elif signal == 1 and prob_long < config.min_probability:
                has_confidence = False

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
                    last_trade_time is None
                    or (current_time - last_trade_time).total_seconds() / 60
                    >= config.min_signal_interval
                ):
                    # 开仓
                    position = signal
                    entry_price = current_price
                    entry_time = current_time

                    # 记录开仓信息
                    df.loc[i, "position"] = position
                    df.loc[i, "entry_price"] = entry_price
                    df.loc[i, "entry_time"] = entry_time
                    df.loc[i, "trade_cost"] = transaction_cost

        # 已持仓时考虑平仓
        elif position != 0:
            # 计算当前持仓时间（分钟）
            holding_time = (current_time - entry_time).total_seconds() / 60

            # 计算当前收益率（考虑做多和做空）
            if position == 1:  # 多头
                current_return = (current_price / entry_price) - 1
            else:  # 空头
                current_return = 1 - (current_price / entry_price)

            # 检查平仓条件
            close_position = False
            reason = ""

            # 1. 止盈
            if current_return >= config.take_profit:
                close_position = True
                reason = "止盈"

            # 2. 止损
            elif current_return <= -config.max_drawdown:
                close_position = True
                reason = "止损"

            # 3. 最大持仓时间
            elif holding_time >= config.max_hold_time:
                close_position = True
                reason = "到期平仓"

            # 4. 反向信号（如果信号与当前持仓方向相反且满足条件）
            elif (
                signal == -position
                and signal_streak >= config.min_signal_count
                and has_confidence
            ):
                close_position = True
                reason = "反向信号"

            # 执行平仓
            if close_position:
                # 记录平仓信息
                df.loc[i, "position"] = 0
                df.loc[i, "exit_price"] = current_price
                df.loc[i, "exit_time"] = current_time
                df.loc[i, "trade_cost"] += transaction_cost  # 加上平仓成本
                df.loc[i, "reason"] = reason

                # 计算交易收益
                if position == 1:  # 多头平仓
                    df.loc[i, "trade_return"] = (
                        (current_price / entry_price) - 1 - df.loc[i, "trade_cost"]
                    )
                else:  # 空头平仓
                    df.loc[i, "trade_return"] = (
                        1 - (current_price / entry_price) - df.loc[i, "trade_cost"]
                    )

                # 更新交易状态
                position = 0
                last_trade_time = current_time
            else:
                # 如果不平仓，则继续持有
                df.loc[i, "position"] = position

        # 更新每个时间点的持仓状态
        df.loc[i, "position"] = position

    # 如果结束时仍有持仓，按最后价格强制平仓
    if position != 0:
        last_idx = len(df) - 1
        last_price = df.iloc[last_idx]["actual_close"]

        df.loc[last_idx, "position"] = 0
        df.loc[last_idx, "exit_price"] = last_price
        df.loc[last_idx, "exit_time"] = df.iloc[last_idx]["timestamp"]
        df.loc[last_idx, "trade_cost"] += transaction_cost
        df.loc[last_idx, "reason"] = "结束平仓"

        if position == 1:  # 多头平仓
            df.loc[last_idx, "trade_return"] = (
                (last_price / entry_price) - 1 - df.loc[last_idx, "trade_cost"]
            )
        else:  # 空头平仓
            df.loc[last_idx, "trade_return"] = (
                1 - (last_price / entry_price) - df.loc[last_idx, "trade_cost"]
            )

    # 计算交易统计数据
    trades = df[df["trade_return"] != 0].copy()
    total_trades = len(trades)

    if total_trades > 0:
        win_trades = len(trades[trades["trade_return"] > 0])
        win_ratio = win_trades / total_trades * 100
        avg_win = (
            trades[trades["trade_return"] > 0]["trade_return"].mean()
            if win_trades > 0
            else 0
        )
        avg_loss = (
            trades[trades["trade_return"] < 0]["trade_return"].mean()
            if len(trades[trades["trade_return"] < 0]) > 0
            else 0
        )
        profit_factor = (
            abs(avg_win * win_trades / (avg_loss * (total_trades - win_trades)))
            if avg_loss != 0 and (total_trades - win_trades) > 0
            else float("inf")
        )

        # 计算累积收益
        df["strategy_return"] = np.zeros(len(df))
        df.loc[trades.index, "strategy_return"] = trades["trade_return"]
        df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1

        # 计算基准收益（买入持有）
        # 从actual_close计算每个时间点的实际收益率
        df["period_return"] = df["actual_close"].pct_change()

        # 填充第一个NaN值
        df["period_return"] = df["period_return"].fillna(0)

        # 计算买入持有策略的累积收益
        df["cum_actual"] = (1 + df["period_return"]).cumprod() - 1
        # 计算夏普比率
        trading_minutes_per_day = 1440  # 24小时交易
        trading_days_per_year = 365  # 全年交易天数
        prediction_horizon = 30  # 预测周期(分钟)
        annual_factor = (
            trading_minutes_per_day * trading_days_per_year
        ) / prediction_horizon

        strategy_mean = df["strategy_return"].mean()
        strategy_std = df["strategy_return"].std()
        sharpe_ratio = (
            strategy_mean / strategy_std * np.sqrt(annual_factor)
            if strategy_std > 0
            else 0
        )

        daily_returns = df.groupby(df["timestamp"].dt.date)["strategy_return"].sum()

        # 计算年化Sharpe比率
        mean_daily_return = daily_returns.mean()
        std_daily_return = daily_returns.std()

        # 根据回测天数确定合适的年化因子
        trading_days_per_year = 365  # 加密货币全年交易
        days_in_test = len(daily_returns)

        sharpe_ratio = (
            mean_daily_return / std_daily_return * np.sqrt(trading_days_per_year)
            if std_daily_return > 0
            else 0
        )

        # 计算最大回撤
        def calculate_max_drawdown(returns):
            cum_returns = (1 + returns).cumprod()
            running_max = cum_returns.cummax()
            drawdown = (cum_returns / running_max) - 1
            return drawdown.min()

        max_drawdown = calculate_max_drawdown(df["strategy_return"])

        # 计算实际最大亏损（整个回测过程中的最大资金损失百分比）
        initial_capital = 100  # 假设初始资金为100
        equity_curve = initial_capital * (1 + df["cum_strategy"])
        max_equity = equity_curve.max()
        min_equity = equity_curve.min()
        max_capital_loss = (min_equity - initial_capital) / initial_capital
        max_capital_gain = (max_equity - initial_capital) / initial_capital

        # 获取回测的开始和结束时间
        start_time = df["timestamp"].min()
        end_time = df["timestamp"].max()

        # 计算回测的年数
        years = (end_time - start_time).days / 365.0

        # 使用累计收益计算年化
        total_return = df["cum_strategy"].iloc[-1]  # 最终累计收益率
        annualized_return = (1 + total_return) ** (1 / years) - 1
    else:
        win_ratio = 0
        avg_win = 0
        avg_loss = 0
        profit_factor = 0
        sharpe_ratio = 0
        max_drawdown = 0
        max_capital_loss = 0
        max_capital_gain = 0

        annualized_return = 0
        df["cum_strategy"] = 0
        df["cum_actual"] = (1 + df["actual_return"]).cumprod() - 1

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
    logger.info(f"实际最终收益率: {total_return:.4f}")

    # 按平仓原因统计
    if total_trades > 0:
        reason_counts = trades["reason"].value_counts()
        logger.info("\n平仓原因统计:")
        for reason, count in reason_counts.items():
            logger.info(f"{reason}: {count} 次 ({count/total_trades*100:.1f}%)")

    # 可视化策略收益
    plt.figure(figsize=(12, 6))

    if "timestamp" in df.columns:
        plt.plot(df["timestamp"], df["cum_actual"], label="Benchmark (Buy & Hold)")
        plt.plot(df["timestamp"], df["cum_strategy"], label="Strategy")
        plt.gcf().autofmt_xdate()  # 自动格式化日期标签
    else:
        plt.plot(df.index, df["cum_actual"], label="Benchmark (Buy & Hold)")
        plt.plot(df.index, df["cum_strategy"], label="Strategy")

    plt.xlabel("Date/Time")
    plt.ylabel("Cumulative Return")
    plt.title("Trading Strategy Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.modeldir, "classification_trading_strategy.png"), dpi=300
    )
    plt.close()

    # 保存交易结果
    df.to_csv(
        os.path.join(config.modeldir, "classification_trading_results.csv"), index=False
    )

    # 如果有交易，保存详细交易记录
    if total_trades > 0:
        trade_details = df[
            (~df["entry_time"].isna()) | (~df["exit_time"].isna())
        ].copy()
        trade_details.to_csv(
            os.path.join(config.modeldir, "classification_trade_details.csv"),
            index=False,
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
        "max_capital_loss": max_capital_loss,  # 添加实际最大资金亏损到返回值
        "max_capital_gain": max_capital_gain,
        "total_return": total_return,
        "results_df": df,
    }


def evaluate_trading_strategy(
    prediction_df: pd.DataFrame,
    threshold: float = 0.0003,
    transaction_cost: float = 0.0005,
    prediction_type: str = "regression",
):
    """
    评估交易策略，同时支持分类和回归预测结果

    Args:
        prediction_df: 包含预测结果的DataFrame
        threshold: 回归模式下的信号阈值
        transaction_cost: 交易成本
        prediction_type: 可选的预测类型指定('classification'或'regression')
    """
    df = prediction_df.copy()

    # # 如果仍然没有时间戳，创建一个简单的序号作为替代
    # if not has_timestamp:
    #     raise ValueError("DataFrame必须包含'timestamp'列或索引为时间戳")

    # 检测预测类型
    is_classification = prediction_type == "classification"

    # 生成交易信号
    if is_classification:
        # 分类任务：直接使用预测结果作为原始信号
        logger.info("使用分类模型预测结果作为原始信号")
        df["raw_signal"] = df["predicted"]
        #     # 如果有概率列，计算预测的置信度
        if "prob_class_0" in df.columns and "prob_class_2" in df.columns:
            # 计算最可能类别的概率
            df["confidence"] = df.apply(
                lambda row: max(
                    row["prob_class_0"], row["prob_class_1"], row["prob_class_2"]
                ),
                axis=1,
            )
            logger.info(f"平均置信度: {df['confidence'].mean():.4f}")
    else:
        # 回归任务：根据预测收益率和阈值生成原始信号
        logger.info(f"使用回归模型预测结果生成原始信号 (阈值: {threshold})")
        df["raw_signal"] = 0
        df.loc[df["predicted"] > threshold, "raw_signal"] = 1
        df.loc[df["predicted"] < -threshold, "raw_signal"] = -1

    # 计算连续相同信号
    df["signal_same"] = (df["raw_signal"] == df["raw_signal"].shift(1)).astype(int)
    df["signal_group"] = (~df["signal_same"]).cumsum()
    df["signal_streak"] = df.groupby("signal_group")["signal_same"].cumsum() + 1

    # 初始化实际交易信号
    df["signal"] = 0

    # 应用交易规则 - 连续5个相同信号才下单
    df.loc[df["signal_streak"] >= 2, "qualified_signal"] = df["raw_signal"]
    df["qualified_signal"] = df["qualified_signal"].fillna(0)

    # 添加交易间隔规则 - 每5分钟只能交易一次
    last_trade_idx = -2  # 初始设为负值确保第一个有效信号可以交易
    for i in range(len(df)):
        if df.iloc[i]["qualified_signal"] != 0:  # 有合格信号
            if i - last_trade_idx >= 1:  # 满足时间间隔
                df.iloc[i, df.columns.get_loc("signal")] = df.iloc[i][
                    "qualified_signal"
                ]
                last_trade_idx = i  # 更新最后交易时间

    # 计算交易次数和交易成本
    df["signal_diff"] = df["signal"].diff().fillna(0)
    df["trade"] = (df["signal_diff"] != 0).astype(int)
    df["cost"] = df["trade"] * transaction_cost

    # 计算策略收益率
    target_col = "actual_return" if "actual_return" in df.columns else "actual"
    df["strategy_return"] = df["signal"] * df[target_col]
    df["strategy_return_net"] = df["strategy_return"] - df["cost"]

    # 计算累积收益
    df["cum_actual"] = (1 + df[target_col]).cumprod() - 1
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1
    df["cum_strategy_net"] = (1 + df["strategy_return_net"]).cumprod() - 1
    # 更精确的胜率计算
    trade_entries = df[df["trade"] == 1].copy()  # 只考虑交易发生的行

    # 添加这一行，计算总交易次数
    total_trades = len(trade_entries)  # 或使用 df["trade"].sum()

    # 计算胜率
    df["trade_profit"] = (df["trade"] > 0) & (df["strategy_return"] > 0)
    win_count = df["trade_profit"].sum()
    win_ratio = (win_count / total_trades * 100) if total_trades > 0 else 0

    # 高频交易参数设置
    trading_minutes_per_day = 1440  # 24小时交易
    trading_days_per_year = 365  # 全年交易天数

    # trading_minutes_per_day = 480  # 8小时交易
    # trading_days_per_year = 252  # 全年交易天数
    prediction_horizon = 30  # 预测周期(分钟)

    # 计算高频交易年化因子(线性时间比例)
    annual_factor_return = (
        trading_minutes_per_day * trading_days_per_year
    ) / prediction_horizon

    # 计算年化收益率
    strategy_return = df["strategy_return"].mean() * annual_factor_return
    strategy_return_net = df["strategy_return_net"].mean() * annual_factor_return

    # Sharpe比率计算 - 重要：不需要额外的标准差调整
    strategy_sharpe = (
        df["strategy_return"].mean()
        / df["strategy_return"].std()  # 不需要乘以sqrt(prediction_horizon)
        * np.sqrt(annual_factor_return)
        if df["strategy_return"].std() > 0
        else 0
    )
    # Sharpe比率计算 - 重要：不需要额外的标准差调整
    strategy_sharpe_net = (
        df["strategy_return_net"].mean()
        / df["strategy_return_net"].std()  # 不需要乘以sqrt(prediction_horizon)
        * np.sqrt(annual_factor_return)
        if df["strategy_return_net"].std() > 0
        else 0
    )

    # 计算最大回撤
    def calculate_max_drawdown(returns):
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns / running_max) - 1
        return drawdown.min()

    max_drawdown = calculate_max_drawdown(df["strategy_return_net"])

    # 打印结果
    logger.info(f"策略类型: {'分类' if is_classification else '回归'}")
    logger.info(f"总交易次数: {total_trades}")
    logger.info(f"胜率: {win_ratio:.4f}%")
    logger.info(f"年化策略收益率 (不考虑成本): {strategy_return:.6f}")
    logger.info(f"年化策略收益率 (考虑成本): {strategy_return_net:.6f}")
    logger.info(f"策略Sharpe比率 (不考虑成本): {strategy_sharpe:.4f}")
    logger.info(f"策略Sharpe比率 (考虑成本): {strategy_sharpe_net:.4f}")
    logger.info(f"最大回撤: {max_drawdown:.4f}")

    # 可视化策略收益
    plt.figure(figsize=(12, 6))

    # 确保timestamp是datetime类型并设置为索引（如果有timestamp列）
    if "timestamp" in df.columns:
        df_plot = df.copy()

        # 确保timestamp是datetime类型
        if not pd.api.types.is_datetime64_any_dtype(df_plot["timestamp"]):
            df_plot["timestamp"] = pd.to_datetime(df_plot["timestamp"])

        # 设置timestamp为索引用于绘图
        df_plot = df_plot.set_index("timestamp")

        # 绘制三条线
        plt.plot(df_plot.index, df_plot["cum_actual"], label="Benchmark (Buy & Hold)")
        plt.plot(
            df_plot.index, df_plot["cum_strategy"], label="Strategy (before costs)"
        )
        plt.plot(
            df_plot.index, df_plot["cum_strategy_net"], label="Strategy (after costs)"
        )

        # 格式化x轴日期
        plt.gcf().autofmt_xdate()  # 自动格式化日期标签

    else:
        # 如果没有timestamp列，使用原始方式绘图
        plt.plot(df.index, df["cum_actual"], label="Benchmark (Buy & Hold)")
        plt.plot(df.index, df["cum_strategy"], label="Strategy (before costs)")
        plt.plot(df.index, df["cum_strategy_net"], label="Strategy (after costs)")

    # 其余部分保持不变
    plt.xlabel("Date/Time")
    plt.ylabel("Cumulative Return")
    plt.title(
        f"Trading Strategy Performance ({'Classification' if is_classification else 'Regression'} Model)"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.logdir, "lgbm_trading_strategy_performance.png"), dpi=300
    )
    plt.close()

    # 保存交易结果
    df.to_csv(os.path.join(config.logdir, "lgbm_trading_results.csv"), index=False)

    return {
        "prediction_type": "classification" if is_classification else "regression",
        "total_trades": total_trades,
        "win_ratio": win_ratio,
        "strategy_return": strategy_return,
        "strategy_return_net": strategy_return_net,
        "strategy_sharpe": strategy_sharpe,
        "strategy_sharpe_net": strategy_sharpe_net,
        "max_drawdown": max_drawdown,
        "results_df": df,
    }


def plot_singnal(prediction_df: pd.DataFrame):
    """
    绘制时间序列价格和交易信号，将预测信号和实际信号分别绘制在上下子图中

    Args:
        prediction_df: 包含预测信号的DataFrame，需要包含timestamp, predicted, actual, actual_close列
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import numpy as np

    # 添加字体设置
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

    # 检查必要的列是否存在
    required_cols = ["timestamp", "predicted", "actual", "actual_close"]
    if not all(col in prediction_df.columns for col in required_cols):
        logger.error(f"预测数据缺少必要的列: {required_cols}")
        return

    # 确保时间戳是datetime类型
    df = prediction_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 按时间排序
    df = df.sort_values("timestamp")

    # 添加日期列，用于分组
    df["date"] = df["timestamp"].dt.date

    # 使用实际价格
    df["price_data"] = df["actual_close"]

    # 设置信号颜色映射
    signal_colors = {-1: "red", 0: "gray", 1: "green"}
    signal_labels = {-1: "做空信号", 0: "无信号", 1: "做多信号"}

    # 创建保存图表的目录
    signals_dir = os.path.join(config.logdir, "daily_signals")
    os.makedirs(signals_dir, exist_ok=True)

    max_date = 30
    start_date = None
    end_date = None

    # 按照日期分组生成图表
    for date, date_df in df.groupby("date"):
        if start_date is None:
            start_date = date

        date_str = date.strftime("%Y%m%d")
        max_date -= 1
        if max_date < 0:
            break
        end_date = date

        # 创建包含两个子图的图表（上下排列）
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

        # 上半部分：价格和预测信号
        ax1.plot(
            date_df["timestamp"],
            date_df["price_data"],
            color="gray",
            alpha=0.7,
            linewidth=1,
        )

        ax1.set_title(f"{date_str} - 预测信号", fontsize=14)

        # 添加预测信号标记到上半部分
        for signal in [-1, 1]:  # 只关注非零信号
            if signal == 1:  # 做多信号
                signal_points = date_df[
                    (date_df["predicted"] == signal)
                    & (date_df["prob_class_2"] > config.min_probability)
                ]
            else:  # 做空信号
                signal_points = date_df[
                    (date_df["predicted"] == signal)
                    & (date_df["prob_class_0"] > config.min_probability)
                ]

            if not signal_points.empty:
                ax1.scatter(
                    signal_points["timestamp"],
                    signal_points["price_data"],
                    color=signal_colors[signal],
                    s=60,
                    marker="^" if signal == 1 else "v",
                    label=f"预测{signal_labels[signal]}（置信度>{config.min_probability}）",
                    alpha=0.7,
                    edgecolors="black",
                    linewidth=1,
                )

        ax1.grid(True, linestyle="--", alpha=0.6)

        # 添加一个空的线条作为图例占位符（如果没有信号）
        handles, labels = ax1.get_legend_handles_labels()
        if not handles:
            # 添加一个空的线条作为占位符
            ax1.plot([], [], "s", color="none", label="无信号")
        ax1.legend(loc="best")

        # 下半部分：价格和实际信号
        ax2.plot(
            date_df["timestamp"],
            date_df["price_data"],
            color="gray",
            alpha=0.7,
            linewidth=1,
        )

        ax2.set_title(f"{date_str} - 实际信号", fontsize=14)

        # 添加实际信号标记到下半部分
        for signal in [-1, 1]:  # 只关注非零信号
            signal_points = date_df[date_df["actual"] == signal]
            if not signal_points.empty:
                ax2.scatter(
                    signal_points["timestamp"],
                    signal_points["price_data"],
                    color=signal_colors[signal],
                    s=60,
                    marker="o",
                    label=f"实际{signal_labels[signal]}",
                    alpha=0.7,
                    edgecolors="black",
                    linewidth=1,
                )

        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend(loc="best")

        # 格式化x轴时间（只需要在下方子图设置，因为共享x轴）
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax2.xaxis.set_major_locator(mdates.HourLocator(interval=2))

        # 设置标签
        ax2.set_xlabel("时间", fontsize=12)
        ax1.set_ylabel("价格", fontsize=12)
        ax2.set_ylabel("价格", fontsize=12)

        # 计算预测与实际信号的一致性（仅考虑非零信号）
        signal_rows = date_df[(date_df["predicted"] != 0) | (date_df["actual"] != 0)]
        if len(signal_rows) > 0:
            agreement = (signal_rows["predicted"] == signal_rows["actual"]).mean() * 100
            agreement_text = f"非零信号一致性: {agreement:.1f}%"
        else:
            agreement_text = "非零信号一致性: 无信号"

        # 添加统计信息
        pred_counts = date_df["predicted"].value_counts()
        actual_counts = date_df["actual"].value_counts()

        info_text = f"总样本: {len(date_df)}\n\n预测信号:\n"
        for signal in [-1, 1]:
            count = pred_counts.get(signal, 0)
            pct = count / len(date_df) * 100
            info_text += f"{signal_labels[signal]}: {count} ({pct:.1f}%)\n"

        info_text += f"\n实际信号:\n"
        for signal in [-1, 1]:
            count = actual_counts.get(signal, 0)
            pct = count / len(date_df) * 100
            info_text += f"{signal_labels[signal]}: {count} ({pct:.1f}%)\n"

        info_text += f"\n{agreement_text}"

        # 在图右上角添加统计信息文本框
        plt.figtext(
            0.92,
            0.9,
            info_text,
            horizontalalignment="right",
            bbox=dict(facecolor="white", alpha=0.8, boxstyle="round,pad=0.5"),
        )

        # 调整子图间距
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.1)  # 减少子图之间的空间

        # 保存图形
        filename = os.path.join(signals_dir, f"signal_comparison_{date_str}.png")
        plt.savefig(filename, dpi=300)
        plt.close()

    logger.info(f"起始日期: {start_date} 结束日期: {end_date}")
    logger.info(f"预测与实际信号对比图已保存到 {signals_dir} 目录")

    # 创建一个全局概览图（也使用上下分割子图）
    _plot_overall_signal_comparison_split(df, config.logdir)


def _plot_overall_signal_comparison_split(df, save_dir):
    """绘制整体时间段的预测与实际信号对比概览图，使用上下分割子图"""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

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
    signal_colors = {-1: "red", 0: "gray", 1: "green"}

    # 创建上下分割的子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), sharex=True)

    # 上半部分：价格和预测信号
    ax1.plot(df["timestamp"], df["price_data"], color="gray", alpha=0.7, linewidth=1)
    ax1.set_title("预测信号概览", fontsize=14)

    # 添加预测信号
    for signal in [-1, 1]:  # 只关注多空信号
        signal_points = df[df["predicted"] == signal]
        if not signal_points.empty:
            ax1.scatter(
                signal_points["timestamp"],
                signal_points["price_data"],
                color=signal_colors[signal] if signal in signal_colors else "blue",
                s=30,
                marker="^" if signal == 1 else "v",
                label=f"预测{'做多' if signal==1 else '做空'}",
                alpha=0.7,
                edgecolors="black",
                linewidth=0.5,
            )

    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="best")
    ax1.set_ylabel("价格", fontsize=12)

    # 下半部分：价格和实际信号
    ax2.plot(df["timestamp"], df["price_data"], color="gray", alpha=0.7, linewidth=1)
    ax2.set_title("实际信号概览", fontsize=14)

    # 添加实际信号
    for signal in [-1, 1]:
        signal_points = df[df["actual"] == signal]
        if not signal_points.empty:
            ax2.scatter(
                signal_points["timestamp"],
                signal_points["price_data"],
                color=signal_colors[signal] if signal in signal_colors else "blue",
                s=30,
                marker="o",
                label=f"实际{'做多' if signal==1 else '做空'}",
                alpha=0.7,
                edgecolors="black",
                linewidth=0.5,
            )

    # 格式化x轴日期
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()

    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="best")
    ax2.set_xlabel("日期", fontsize=12)
    ax2.set_ylabel("价格", fontsize=12)

    # 计算非零信号一致性
    signal_rows = df[(df["predicted"] != 0) | (df["actual"] != 0)]
    if len(signal_rows) > 0:
        agreement = (signal_rows["predicted"] == signal_rows["actual"]).mean() * 100
        info_text = f"非零信号预测一致性: {agreement:.1f}%"
    else:
        info_text = "非零信号预测一致性: 无信号"

    # 添加一致性统计
    plt.figtext(
        0.92,
        0.02,
        info_text,
        horizontalalignment="right",
        bbox=dict(facecolor="white", alpha=0.8, boxstyle="round,pad=0.5"),
    )

    # 调整子图间距
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.1)  # 减少子图之间的空间

    # 保存图形
    plt.savefig(os.path.join(save_dir, "signal_comparison_overview_split.png"), dpi=300)
    plt.close()
