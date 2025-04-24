import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import List
import sys

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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


def analyze_feature_importance(model, feature_names: List[str], top_n: int = 20):
    """
    分析和可视化特征重要性

    Args:
        model: 训练好的LightGBM模型
        feature_names: 特征名称列表
        top_n: 显示前N个最重要特征
    """
    # 获取特征重要性
    importance = model.feature_importance(importance_type="gain")

    # 创建特征重要性DataFrame
    feature_importance = pd.DataFrame(
        {"Feature": feature_names, "Importance": importance}
    ).sort_values("Importance", ascending=False)

    # 保存特征重要性
    feature_importance.to_csv(
        os.path.join(config.logdir, "lgbm_feature_importance.csv"), index=False
    )

    # 可视化特征重要性
    plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance", y="Feature", data=feature_importance.head(top_n))
    plt.title(f"Top {top_n} Feature Importance (Gain)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "lgbm_feature_importance.png"), dpi=300)
    plt.close()

    # 按原始因子分组的特征重要性
    factor_groups = {}

    for feature, importance_value in zip(feature_names, importance):
        # 提取原始因子名称（如果是衍生特征）
        parts = feature.split("_")
        if len(parts) > 2 and parts[-2] in ["ma", "std", "zscore", "mom", "rs"]:
            # 衍生特征，格式为：原始因子_特征类型_窗口大小
            base_name = "_".join(parts[:-2])
        else:
            # 原始特征
            base_name = feature

        if base_name not in factor_groups:
            factor_groups[base_name] = 0
        factor_groups[base_name] += importance_value

    # 创建因子组重要性DataFrame
    factor_group_importance = pd.DataFrame(
        {
            "Factor": list(factor_groups.keys()),
            "Importance": list(factor_groups.values()),
        }
    ).sort_values("Importance", ascending=False)

    # 保存因子组重要性
    factor_group_importance.to_csv(
        os.path.join(config.logdir, "lgbm_factor_group_importance.csv"), index=False
    )

    # 可视化因子组重要性
    plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance", y="Factor", data=factor_group_importance.head(top_n))
    plt.title(f"Top {top_n} Factor Group Importance")
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.logdir, "lgbm_factor_group_importance.png"), dpi=300
    )
    plt.close()

    return feature_importance, factor_group_importance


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
    绘制时间序列价格和交易信号，每天一个单独的图表文件

    Args:
        prediction_df: 包含预测信号的DataFrame，需要包含timestamp, predicted, actual_close列
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch

    # 添加中文支持
    # plt.rcParams["font.sans-serif"] = [
    #     "SimHei",
    #     "DejaVu Sans",
    #     "Arial Unicode MS",
    #     "sans-serif",
    # ]  # 用来正常显示中文

    # plt.rcParams["axes.unicode_minus"] = False  # 用来正常显示负号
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
    required_cols = ["timestamp", "predicted"]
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

    # 直接使用实际价格
    logger.info("使用实际价格(actual_close)绘制图表")
    df["price_data"] = df["actual_close"]

    # 设置信号颜色映射
    signal_colors = {-1: "red", 0: "gray", 1: "green"}
    signal_labels = {-1: "做空信号", 0: "无信号", 1: "做多信号"}

    # 创建保存图表的目录
    signals_dir = os.path.join(config.logdir, "daily_signals")
    os.makedirs(signals_dir, exist_ok=True)

    max_date = 10
    # 按照日期分组生成图表
    for date, date_df in df.groupby("date"):
        date_str = date.strftime("%Y%m%d")
        max_date -= 1
        if max_date < 0:
            break

        # 创建图形
        fig, ax = plt.subplots(figsize=(14, 7))

        # 绘制价格曲线
        ax.plot(
            date_df["timestamp"],
            date_df["price_data"],
            color="gray",
            alpha=0.7,
            linewidth=1,
        )

        # 添加信号标记
        for signal in [-1, 0, 1]:
            signal_points = date_df[date_df["predicted"] == signal]
            if not signal_points.empty:
                ax.scatter(
                    signal_points["timestamp"],
                    signal_points["price_data"],
                    color=signal_colors[signal],
                    s=50,
                    marker="^" if signal == 1 else ("o" if signal == 0 else "v"),
                    label=(signal_labels[signal] if signal != 0 else None),
                    alpha=0.7 if signal != 0 else 0.3,
                    edgecolors="black" if signal != 0 else None,
                    linewidth=1,
                )

        # 添加高置信度信号标记（如果有概率列）
        if all(col in date_df.columns for col in ["prob_class_0", "prob_class_2"]):
            high_conf_short = date_df[(date_df["predicted"] == -1)]
            if not high_conf_short.empty:
                ax.scatter(
                    high_conf_short["timestamp"],
                    high_conf_short["price_data"],
                    color=signal_colors[-1],
                    s=100,
                    marker="v",
                    alpha=0.9,
                    edgecolors="black",
                    linewidth=1.5,
                )

            high_conf_long = date_df[(date_df["predicted"] == 1)]
            if not high_conf_long.empty:
                ax.scatter(
                    high_conf_long["timestamp"],
                    high_conf_long["price_data"],
                    color=signal_colors[1],
                    s=100,
                    marker="^",
                    alpha=0.9,
                    edgecolors="black",
                    linewidth=1.5,
                )

        # 格式化 x 轴时间，显示小时和分钟
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))  # 每2小时一个刻度

        # 添加网格线和标签
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.set_title(f"{date_str} 价格走势与交易信号", fontsize=15)
        ax.set_xlabel("时间", fontsize=12)
        ax.set_ylabel("价格指数", fontsize=12)

        # 添加图例
        handles, labels = [], []
        for signal in [-1, 1]:  # 只显示多空信号的图例
            if signal in date_df["predicted"].values:
                handles.append(
                    plt.Line2D(
                        [0],
                        [0],
                        marker="v" if signal == -1 else "^",
                        color="w",
                        markerfacecolor=signal_colors[signal],
                        markersize=10,
                    )
                )
                labels.append(signal_labels[signal])
        ax.legend(handles, labels, loc="best")

        # 添加统计信息
        signal_counts = date_df["predicted"].value_counts()
        info_text = f"总样本: {len(date_df)}\n"
        for signal, label in signal_labels.items():
            count = signal_counts.get(signal, 0)
            pct = count / len(date_df) * 100
            info_text += f"{label}: {count} ({pct:.1f}%)\n"

        # 在图右上角添加统计信息文本框
        plt.figtext(
            0.92,
            0.9,
            info_text,
            horizontalalignment="right",
            bbox=dict(facecolor="white", alpha=0.8, boxstyle="round,pad=0.5"),
        )

        # 保存图形
        plt.tight_layout()
        filename = os.path.join(signals_dir, f"price_and_signals_{date_str}.png")
        plt.savefig(filename, dpi=300)
        plt.close()

    logger.info(f"每日价格与信号图已保存到 {signals_dir} 目录")

    # 额外创建一个全局视图
    plot_overall_signals(df, config.logdir)


def plot_overall_signals(df, save_dir):
    """
    绘制整体时间段的信号概览图
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    # 添加中文支持
    # plt.rcParams["font.sans-serif"] = [
    #     "SimHei",
    #     "DejaVu Sans",
    #     "Arial Unicode MS",
    #     "sans-serif",
    # ]  # 用来正常显示中文
    # plt.rcParams["axes.unicode_minus"] = False  # 用来正常显示负号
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
    fig, ax = plt.subplots(figsize=(16, 8))
    df["price_data"] = df["actual_close"]

    # 绘制价格曲线，使用实际价格
    ax.plot(df["timestamp"], df["price_data"], color="gray", alpha=0.7, linewidth=1)

    # 设置信号颜色映射
    signal_colors = {-1: "red", 0: "gray", 1: "green"}

    # 添加信号标记
    for signal in [-1, 1]:  # 只关注多空信号
        signal_points = df[df["predicted"] == signal]
        if not signal_points.empty:
            ax.scatter(
                signal_points["timestamp"],
                signal_points["price_data"],
                color=signal_colors[signal],
                s=30,
                marker="^" if signal == 1 else "v",
                alpha=0.7,
                edgecolors="black",
                linewidth=0.5,
            )

    # 格式化 x 轴日期
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()  # 自动旋转日期标签

    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_title("全时段价格走势与交易信号概览", fontsize=15)
    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("价格指数", fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "price_and_signals_overview.png"), dpi=300)
    plt.close()
