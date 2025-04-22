import os
import json
import pandas as pd
import pickle
import numpy as np
import lightgbm as lgb
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import logging
from typing import List, Dict, Tuple, Optional
import sys
from tqdm import tqdm
import joblib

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

    # 检测预测类型
    is_classification = prediction_type == "classification"

    # 生成交易信号
    if is_classification:
        # 分类任务：直接使用预测结果作为信号
        logger.info("使用分类模型预测结果作为交易信号")
        df["signal"] = df["predicted"]

        # 如果有概率列，计算预测的置信度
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
        # 回归任务：根据预测收益率和阈值生成信号
        logger.info("使用回归模型预测结果生成交易信号 (阈值: {threshold})")
        df["signal"] = 0
        df.loc[df["predicted"] > threshold, "signal"] = 1  # 多头信号
        df.loc[df["predicted"] < -threshold, "signal"] = -1  # 空头信号

    target_col = "actual_return" if "actual_return" in df.columns else "autual"
    # 计算策略收益率
    df["strategy_return"] = df["signal"] * df["actual_return"]

    # 计算交易次数和交易成本
    df["signal_diff"] = df["signal"].diff().fillna(0)
    df["trade"] = (df["signal_diff"] != 0).astype(int)
    df["cost"] = df["trade"] * transaction_cost

    # 考虑交易成本后的策略收益
    df["strategy_return_net"] = df["strategy_return"] - df["cost"]

    # 计算累积收益
    df["cum_actual"] = (1 + df[target_col]).cumprod() - 1
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1
    df["cum_strategy_net"] = (1 + df["strategy_return_net"]).cumprod() - 1

    # 计算绩效指标
    total_trades = df["trade"].sum()
    win_ratio = (
        df.loc[df["strategy_return"] > 0, "strategy_return"].count()
        / total_trades
        * 100
        if total_trades > 0
        else 0
    )

    # 计算年化收益率，假设一年有252个交易日
    trading_days_per_year = 252
    strategy_return = df["strategy_return"].mean() * trading_days_per_year
    strategy_return_net = df["strategy_return_net"].mean() * trading_days_per_year

    # 计算Sharpe比率
    strategy_sharpe = (
        df["strategy_return"].mean()
        / df["strategy_return"].std()
        * np.sqrt(trading_days_per_year)
        if df["strategy_return"].std() > 0
        else 0
    )
    strategy_sharpe_net = (
        df["strategy_return_net"].mean()
        / df["strategy_return_net"].std()
        * np.sqrt(trading_days_per_year)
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
    plt.plot(
        df["cum_actual"] if "timestamp" not in df.columns else df.index,
        df["cum_actual"],
        label="Benchmark (Buy & Hold)",
    )
    plt.plot(
        df["cum_strategy"] if "timestamp" not in df.columns else df.index,
        df["cum_strategy"],
        label="Strategy (before costs)",
    )
    plt.plot(
        df["cum_strategy_net"] if "timestamp" not in df.columns else df.index,
        df["cum_strategy_net"],
        label="Strategy (after costs)",
    )
    plt.xlabel("Date" if "timestamp" in df.columns else "Time")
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


def plot_prediction_vs_actual(prediction_df: pd.DataFrame):
    """
    绘制预测值与实际值的比较图，支持回归和分类任务

    Args:
        prediction_df: 包含预测结果的DataFrame，必须包含'actual'和'predicted'列
    """
    # 确保必要列存在
    if "actual" not in prediction_df.columns:
        if "target" in prediction_df.columns:
            # 兼容性处理：重命名target为actual
            prediction_df = prediction_df.rename(columns={"target": "actual"})
        else:
            raise ValueError("prediction_df必须包含'actual'或'target'列")

    # 保证有timestamp列(用于时间序列图)
    if (
        "timestamp" not in prediction_df.columns
        and prediction_df.index.name == "timestamp"
    ):
        prediction_df = prediction_df.reset_index()

    # 检查是否为分类任务
    is_classification = (
        prediction_df["actual"].dropna().astype(int) == prediction_df["actual"].dropna()
    ).all()

    # 计算预测值和实际值之间的相关性或准确度
    if is_classification:
        # 分类任务：计算准确度
        accuracy = (prediction_df["predicted"] == prediction_df["actual"]).mean()
        metric_name = "Accuracy"
        metric_value = accuracy
    else:
        # 回归任务：计算相关性
        correlation = np.corrcoef(
            prediction_df["predicted"].dropna(), prediction_df["actual"].dropna()
        )[0, 1]
        metric_name = "Correlation"
        metric_value = correlation

    # 绘制散点图
    plt.figure(figsize=(10, 6))
    plt.scatter(prediction_df["actual"], prediction_df["predicted"], alpha=0.5)
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"Predicted vs Actual ({metric_name}: {metric_value:.4f})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "lgbm_prediction_vs_actual.png"), dpi=300)
    plt.close()

    # 绘制时间序列图(如果有timestamp列)
    if "timestamp" in prediction_df.columns:
        plt.figure(figsize=(12, 6))
        plt.plot(
            prediction_df["timestamp"],
            prediction_df["actual"],
            label="Actual",
            alpha=0.7,
        )
        plt.plot(
            prediction_df["timestamp"],
            prediction_df["predicted"],
            label="Predicted",
            alpha=0.7,
        )
        plt.xlabel("Time")
        plt.ylabel("Values")
        plt.title("Predicted and Actual Values Over Time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(config.logdir, "lgbm_values_over_time.png"), dpi=300)
        plt.close()
