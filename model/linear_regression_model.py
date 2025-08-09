#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LinearFinanceRegressionModel - 线性回归模型实现
专门用于金融预测的线性回归模型封装
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import json
import logging
import joblib
from datetime import datetime
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import (
    SGDRegressor,
    Ridge,
    Lasso,
    ElasticNet,
    LinearRegression,
)
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
)
from util.performance_eval import draw_curve, PortfolioMetrics

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import (
    analyze_feature_importance,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/linear_regression_training.log"),
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_signal(signal, target_symbol, save_data=True):
    """
    绘制信号分析图表，包含时间序列和分布直方图

    Args:
        signal: 信号数据，DataFrame格式
        target_symbol: 目标交易对名称
        save_data: 是否保存数据到CSV文件

    Returns:
        tuple: (图片保存路径, 数据保存路径)
    """
    # 创建包含两个子图的图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

    # 第一个子图：signal随时间变化
    ax1.plot(signal.index, signal[target_symbol], linewidth=1.5, color="blue")
    ax1.set_title(f"{target_symbol} Signal Over Time", fontsize=14)
    ax1.set_xlabel("Time", fontsize=12)
    ax1.set_ylabel("Signal Value", fontsize=12)
    ax1.grid(True, alpha=0.3)

    # 格式化X轴日期显示
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))  # 每2个月显示一次
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 添加零线参考
    ax1.axhline(y=0, color="red", linestyle="--", alpha=0.5)

    # 第二个子图：signal分布直方图
    signal_values = signal[target_symbol].dropna()
    n_bins = min(50, len(signal_values) // 100 + 10)  # 动态确定bins数量

    ax2.hist(signal_values, bins=n_bins, alpha=0.7, color="skyblue", edgecolor="black")
    ax2.set_title(f"{target_symbol} Signal Distribution", fontsize=14)
    ax2.set_xlabel("Signal Value", fontsize=12)
    ax2.set_ylabel("Frequency", fontsize=12)
    ax2.grid(True, alpha=0.3)

    # 添加统计信息到分布图
    mean_val = signal_values.mean()
    std_val = signal_values.std()
    median_val = signal_values.median()

    ax2.axvline(
        mean_val, color="red", linestyle="-", alpha=0.8, label=f"Mean: {mean_val:.2f}"
    )
    ax2.axvline(
        median_val,
        color="green",
        linestyle="-",
        alpha=0.8,
        label=f"Median: {median_val:.2f}",
    )
    ax2.axvline(
        mean_val + std_val,
        color="orange",
        linestyle="--",
        alpha=0.6,
        label=f"+1σ: {mean_val + std_val:.2f}",
    )
    ax2.axvline(
        mean_val - std_val,
        color="orange",
        linestyle="--",
        alpha=0.6,
        label=f"-1σ: {mean_val - std_val:.2f}",
    )

    ax2.legend(fontsize=10)

    # 添加统计信息文本框
    stats_text = f"Count: {len(signal_values)}\nMean: {mean_val:.4f}\nStd: {std_val:.4f}\nMin: {signal_values.min():.4f}\nMax: {signal_values.max():.4f}"
    ax2.text(
        0.02,
        0.98,
        stats_text,
        transform=ax2.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        fontsize=9,
    )

    plt.tight_layout()

    # 保存图片
    signal_plot_path = f"{config.plot_output_dir}/{target_symbol.replace('/', '_')}_signal_analysis.png"
    plt.savefig(signal_plot_path, dpi=300, bbox_inches="tight")
    # plt.show()


def custom_ic_score(y_true, y_pred):
    """
    自定义IC评分函数：计算信息系数(Information Coefficient)

    Args:
        y_true: 真实标签
        y_pred: 预测标签

    Returns:
        IC值，范围[-1, 1]，值越大表示预测能力越强
    """
    if len(y_true) <= 1:
        return 0.0

    correlation = np.corrcoef(y_true, y_pred)[0, 1]
    return correlation if not np.isnan(correlation) else 0.0


def custom_rank_ic_score(y_true, y_pred):
    """
    自定义Rank IC评分函数：计算排序信息系数

    Args:
        y_true: 真实标签
        y_pred: 预测标签

    Returns:
        Rank IC值，范围[-1, 1]
    """
    from scipy.stats import spearmanr

    if len(y_true) <= 1:
        return 0.0

    try:
        rank_ic, _ = spearmanr(y_true, y_pred)
        return rank_ic if not np.isnan(rank_ic) else 0.0
    except:
        return 0.0


def create_time_decay_weights(n: int, decay: float = 0.9) -> np.ndarray:
    """反向时间衰减权重：越新的数据权重越大"""
    positions = np.arange(n)
    normalized = positions / (n - 1) if n > 1 else positions
    weights = decay ** (1.0 - normalized)
    return weights * n / weights.sum()


class LinearFinanceRegressionModel(BaseEstimator, RegressorMixin):
    """
    LinearFinanceRegressionModel - 线性金融回归模型

    专门针对金融市场回归预测的线性模型封装，支持多种正则化方法
    """

    def __init__(
        self,
        model_type="ridge",  # 模型类型：'ols', 'ridge', 'lasso', 'elasticnet', 'sgd'
        alpha=0.01,  # 正则化强度
        l1_ratio=0.5,  # ElasticNet中L1与L2的混合比例
        max_iter=1000,  # 最大迭代次数
        tol=1e-8,  # 收敛容差
        random_state=42,  # 随机数种子
        fit_intercept=True,  # 是否拟合截距
        learning_rate="optimal",  # SGD学习率策略
        penalty="l2",  # 正则化类型：'l1', 'l2', 'elasticnet'
        **kwargs,  # 其他参数
    ):
        """
        初始化LinearFinanceRegressionModel模型

        Args:
            model_type: 模型类型，'sgd', 'lasso', 'ridge', 'elasticnet'
            penalty: 正则化类型
            alpha: 正则化强度
            l1_ratio: ElasticNet中L1与L2的混合比例
            max_iter: 最大迭代次数
            tol: 收敛容差
            random_state: 随机数种子
            fit_intercept: 是否拟合截距
            learning_rate: SGD学习率策略
        """
        self.model_type = model_type
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.feature_names = None

        # 训练后的属性,私有
        self.feature_importance_ = None

    # 私有方法
    def _get_model_params(self, alpha=None, l1_ratio=None):
        """
        根据模型类型获取模型参数

        Args:
            alpha: 正则化强度
            l1_ratio: ElasticNet混合比例

        Returns:
            模型参数字典
        """
        alpha = alpha or self.alpha
        l1_ratio = l1_ratio or self.l1_ratio

        base_params = {
            "alpha": alpha,
            "fit_intercept": self.fit_intercept,
        }

        # 只有需要迭代的模型才添加这些参数
        if self.model_type in ["sgd", "lasso", "elasticnet"]:
            base_params.update(
                {
                    # lasso求解不是唯一解，需要迭代，所以添加这些参数
                    "random_state": self.random_state,
                    "max_iter": self.max_iter,
                    "tol": self.tol,
                }
            )

        if self.model_type == "sgd":
            # SGD回归器特定参数
            sgd_params = {
                "penalty": self.penalty,
                "learning_rate": self.learning_rate,
                "loss": "squared_error",
            }
            if self.penalty == "elasticnet":
                sgd_params["l1_ratio"] = l1_ratio
            base_params.update(sgd_params)

        elif self.model_type == "elasticnet":
            # ElasticNet特定参数
            base_params["l1_ratio"] = l1_ratio

        # ols, ridge模型使用默认参数

        return base_params

    def _create_model(self, alpha=None, l1_ratio=None):
        """创建模型实例"""
        alpha = alpha or self.alpha
        l1_ratio = l1_ratio or self.l1_ratio

        model_params = self._get_model_params(alpha, l1_ratio)

        if self.model_type == "ols":
            model = LinearRegression(**model_params)
        elif self.model_type == "lasso":
            model = Lasso(**model_params)
        elif self.model_type == "ridge":
            model = Ridge(**model_params)
        elif self.model_type == "elasticnet":
            model = ElasticNet(**model_params)
        elif self.model_type == "sgd":
            model = SGDRegressor(**model_params)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        return model

    def fit(self, X, y, sample_weight=None):
        """训练线性回归模型"""
        # 保存特征名称
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X必须是DataFrame格式")
        if not isinstance(y, pd.Series):
            raise ValueError("y必须是Series格式")
        if not X.index.equals(y.index):
            raise ValueError("X和y的索引不一致")
        # 保存输入特征顺序
        self.feature_names = X.columns.tolist()

        # logger.info(f"训练样本数: {len(X)}, 特征数: {len(self.feature_names)}")

        self.model = self._create_model()

        self.model.fit(X=X, y=y, sample_weight=sample_weight)

        # 计算特征重要性
        # self._compute_feature_importance()

        return self

    def _compute_feature_importance(self):
        """计算特征重要性"""

        if hasattr(self.model, "coef_"):
            # 使用系数的绝对值作为重要性
            importance = np.abs(self.model.coef_)
        else:
            importance = np.zeros(len(self.feature_names))

        self.feature_importance_ = pd.Series(
            importance,
            index=self.feature_names,
        )

    def predict(self, X):
        """
        使用模型进行预测

        Args:
            X: 特征数据,pd.DataFrame格式，必须包含训练时的特征顺序

        Returns:
            预测结果,pd.Series格式
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X必须是DataFrame格式")

        # 转换为输入特征顺序
        X_processed = X[self.feature_names]

        # 预测
        pred = self.model.predict(X_processed)

        return pd.Series(pred, index=X.index, name="predicted")

    def evaluate(self, y, y_pred):
        """
        评估模型性能
        Args:
            y: 真实标签
            y_pred: 预测标签

        Returns:
            评估结果字典
        """
        # 计算回归指标
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y, y_pred)
        # 计算IC指标
        ic = custom_ic_score(y, y_pred)
        rank_ic = custom_rank_ic_score(y, y_pred)
        results = {
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "ic": ic,
            "rank_ic": rank_ic,
        }

        return results


def calculate_signal(symbol: str, factors_to_use: list):
    # 导入所需模块
    from util.model_dataloader import FactorDataLoader

    logger.info(f"开始计算 {symbol} 的信号")

    # 加载数据
    data_loader = FactorDataLoader(
        start_month=config.train_start_month,
        end_month=config.train_end_month,
        frequency=config.frequency,
        train_symbols=[symbol],
    )

    param = {
        "model_type": "ridge",  # 可选择 'sgd', 'lasso', 'ridge', 'elasticnet'
        "alpha": 0.001,  # 正则化强度,没什么影响，极端过大会有坏的影响
        "fit_intercept": True,  # 是否拟合截距
    }

    # 训练模型
    logger.info("开始滚动训练线性回归模型")
    ret_step = int(
        pd.Timedelta(config.ret_frequency).total_seconds()
        / pd.Timedelta(config.frequency).total_seconds()
    )
    window = 60 * 24 * 30 * 12  # 30天的滚动窗口
    # 1个月，3个月，6个月,9个月，其中6个月sharpe最高
    gap = ret_step
    pred_window = 60 * 24 * 7
    prediction_type = "regression"

    sample_weight = create_time_decay_weights(window - gap, decay=0.01)
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=symbol,
        prediction_type=prediction_type,
        generate_features=False,
        force_recache=False,
    )

    # 获取模型训练所需数据
    X_all, y_all = data["X_all"], data["y_all"]

    evaluation_results = []
    positions = []
    window_timestamps = []  # 添加这行来存储每个窗口的时间戳

    for idx in range(0, len(X_all) - window - pred_window + 1, pred_window):
        # 获取滚动窗口数据
        X_train = X_all.iloc[idx : idx + window - gap]
        y_train = y_all.iloc[idx : idx + window - gap]

        X_current = X_all.iloc[idx + window : idx + window + pred_window]
        y_current = y_all.iloc[idx + window : idx + window + pred_window]

        # 训练模型
        model = LinearFinanceRegressionModel(**param)

        model.fit(X_train, y_train, sample_weight=sample_weight)

        # print(model.model.intercept_)
        # print(model.model.coef_)

        # 预测当前窗口
        # print(X_current.head())
        y_pred = model.predict(X_current)
        # print(y_pred.head())
        positions.extend(y_pred.values)

        # 评估模型
        evaluation_result = model.evaluate(
            y=y_current,
            y_pred=y_pred,
        )

        evaluation_results.append(evaluation_result)

        window_timestamps.append(data["timestamp"][idx + window + pred_window - 1])

        logger.info(
            f"滚动窗口 {idx // pred_window + 1} 训练完成，"
            f"当前时间: {data['timestamp'][idx + window]}"
        )

    # positions = positions / positions.abs().rolling(window=window).max()

    signal = pd.DataFrame(
        {
            symbol: positions,
        },
        index=data["timestamp"][window : len(positions) + window],
    )
    # win = 60 * 24 * 30 * 6
    # signal = (signal - signal.rolling(win).mean()) / signal.rolling(win).std()
    # 不能用这个方法，除非方差是平稳序列，才可以用来标准化,否则必然带来问题
    # 但是只要窗口足够长，那么波动率就表示这个币本身的量的信息，就不会受到短期的干扰
    # 如果波动率突然变大，但信号却缩小了，就不能利用波动率挣钱了
    # 因子已经标准化了，仓位不需要再标准化
    # signal = signal / signal.abs().rolling(window=win).max()
    # 这个方法也是傻逼，如果这段时间就是很平稳，震荡期，但你仓位还强制开很大，不是很傻逼
    # 对因子标准化，对仓位标准化个毛线啊，仓位认为现在波动率很大，提高仓位，您还把波动率给丢掉吗
    # 后续，把多个标的组合成一个投资组合时，才考虑标准化,
    # 这里的标准化不是为了提高预测能力，而是为了组合均衡，不随机过分暴露

    # signal = signal / signal.rolling(win).std()

    def mean_fn(signal):
        # signal_weight = create_time_decay_weights(
        #     ret_step, decay=0.5
        # )  # 使用时间衰减权重
        # # 使用时间衰减平均
        # return (
        #     signal.rolling(window=ret_step)
        #     .apply(
        #         lambda x: np.sum(x * signal_weight) / np.sum(signal_weight), raw=True
        #     )
        #     .fillna(0)
        # )
        return signal.ewm(alpha=0.01, adjust=False).mean().fillna(0)

        # return signal.rolling(window=ret_step).mean().fillna(0)

    signal = mean_fn(signal)
    # signal = np.clip(signal, -2, 2)

    # 去调因子，看看因子的影响

    # signal = signal * 500
    # 打印signal的skew和kurt
    # for col in signal.columns:
    #     # 计算滚动分位数
    #     rolling_lower = signal[col].rolling(window=win, min_periods=win).quantile(0.001)
    #     rolling_upper = signal[col].rolling(window=win, min_periods=win).quantile(0.999)

    #     # 使用滚动分位数进行裁剪
    #     signal[col] = signal[col].clip(lower=rolling_lower, upper=rolling_upper)

    plot_signal(signal=signal, target_symbol=symbol, save_data=True)

    close_df = pd.DataFrame(
        {
            symbol: data["actual_close"][window : len(positions) + window],
        },
        index=data["timestamp"][window : len(positions) + window],
    )

    draw_curve(
        df_close=close_df,
        sig=signal,
        fee=0.000,
        if_draw=True,
        from_dt="2021-01-01",
        default_shift=1,
        plot_path=f"{config.plot_output_dir}/{symbol.replace('/', '_')}_pnl_curve.png",
        factor_name="",
    )

    return signal, close_df


def main():
    """主函数"""

    # 创建模型目录
    os.makedirs(config.modeldir, exist_ok=True)

    # 保存模型和结果
    time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = f"{config.plot_output_dir}/linear_regression_{time_seed}.png"

    # 读取filtered_features.csv获取有效因子
    features_file = config.model_feature_path
    df = pd.read_csv(features_file)
    # 过滤掉标记为删除的因子
    if config.filter_deleted and "delete" in df.columns:
        factors_to_use = df[df["delete"] == False]["expression"].tolist()
    else:
        factors_to_use = df["expression"].tolist()
    logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")

    # 准备模型数据

    # logger.info(X_all.describe(), "\n", y_all.describe())
    # logger.info("特征名称:", X_all.columns.tolist())

    signal = {}
    close_df = {}

    for symbol in config.symbols:
        sig, close = calculate_signal(symbol=symbol, factors_to_use=factors_to_use)
        signal[symbol] = sig[symbol]
        close_df[symbol] = close[symbol]

    signal = pd.DataFrame(signal)
    close_df = pd.DataFrame(close_df)

    draw_curve(
        df_close=close_df,
        sig=signal,
        fee=0.000,
        if_draw=True,
        from_dt="2021-01-01",
        default_shift=1,
        plot_path=plot_path,
        factor_name="linear_model",
    )

    # portfolio = PortfolioMetrics(sig=sig, pnl=pnl)
    # portfolio.calculate_all_metrics()
    # logger.info("模型评估结果:")
    # for key, value in portfolio.metrics.items():
    #     logger.info(f"{key}: {value}")

    # 分析特征重要性
    # if model.feature_importance_ is not None:
    #     # 获取因子表达式映射
    #     feature_expressions = data_loader.get_feature_expressions(
    #         model.feature_importance_.index
    #     )
    #     # 使用通用分析函数
    #     analyze_feature_importance(
    #         model=model,
    #         feature_expressions=feature_expressions,
    #         output_dir=modeldir,
    #         model_name="linear_regression",
    #     )

    # # 保存模型配置和结果摘要
    # model_summary = {
    #     "model_type": "LinearFinanceRegressionModel",
    #     "model_subtype": model.model_type,
    #     "alpha": model.alpha,
    #     "l1_ratio": model.l1_ratio,
    #     "fit_intercept": model.fit_intercept,
    #     "max_iter": model.max_iter,
    #     "tol": model.tol,
    #     "penalty": model.penalty,
    #     "random_state": model.random_state,
    #     "learning_rate": model.learning_rate,
    #     "feature_names": model.feature_names,
    #     "performance": {
    #         "mse": float(evaluation_results["mse"]),
    #         "rmse": float(evaluation_results["rmse"]),
    #         "mae": float(evaluation_results["mae"]),
    #         "r2": float(evaluation_results["r2"]),
    #         "ic": float(evaluation_results["ic"]),
    #         "rank_ic": float(evaluation_results["rank_ic"]),
    #         "directional_accuracy": float(evaluation_results["directional_accuracy"]),
    #     },
    #     "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    # }

    # # 保存结果摘要
    # with open(os.path.join(modeldir, "linear_regression_summary.json"), "w") as f:
    #     json.dump(
    #         model_summary,
    #         f,
    #         indent=4,
    #         default=lambda x: (
    #             int(x)
    #             if isinstance(x, np.integer)
    #             else (
    #                 float(x)
    #                 if isinstance(x, np.floating)
    #                 else x.tolist() if isinstance(x, np.ndarray) else str(x)
    #             )
    #         ),
    #     )

    # logger.info("线性回归模型训练和评估完成!")


if __name__ == "__main__":
    main()
