#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LGBMFinanceRegressionModel - LightGBM 树模型实现
专门用于金融预测的 LightGBM 树模型封装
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
import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
)

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from util.evaluate import draw_curve, draw_seg_return, draw_rolling_ic
from util.helper import filter_top_bottom_signals, clip_extreme_signals

from model.util.model_helper import (
    analyze_feature_importance,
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
    signal_plot_path = (
        f"{config.outputdir}/{target_symbol.replace('/', '_')}_signal_analysis.png"
    )
    plt.savefig(signal_plot_path, dpi=300, bbox_inches="tight")
    # plt.show()


def create_time_decay_weights(n: int, decay: float = 0.9) -> np.ndarray:
    """反向时间衰减权重：越新的数据权重越大"""
    positions = np.arange(n)
    normalized = positions / (n - 1) if n > 1 else positions
    weights = decay ** (1.0 - normalized)
    return weights * n / weights.sum()


class LGBMFinanceRegressionModel(BaseEstimator, RegressorMixin):
    """
    LGBMFinanceRegressionModel - LightGBM 金融回归模型

    专门针对金融市场回归预测的 LightGBM 树模型封装
    """

    def __init__(
        self,
        objective="regression",  # 目标函数
        boosting_type="gbdt",  # 提升类型：'gbdt', 'dart', 'goss'
        num_leaves=31,  # 叶子节点数量
        max_depth=-1,  # 最大深度，-1表示无限制
        learning_rate=0.1,  # 学习率
        n_estimators=100,  # 弱学习器数量
        subsample=1.0,  # 样本采样比例
        colsample_bytree=1.0,  # 特征采样比例
        reg_alpha=0.0,  # L1正则化
        reg_lambda=0.0,  # L2正则化
        min_child_samples=20,  # 叶子节点最小样本数
        min_child_weight=1e-3,  # 叶子节点最小权重
        random_state=42,  # 随机数种子
        n_jobs=-1,  # 并行数
        verbose=100,  # 日志级别：-1静默，0警告，1基本信息，>1每N轮输出
        **kwargs,  # 其他参数
    ):
        """
        初始化LGBMFinanceRegressionModel模型

        Args:
            objective: 目标函数
            boosting_type: 提升类型
            num_leaves: 叶子节点数量
            max_depth: 最大深度
            learning_rate: 学习率
            n_estimators: 弱学习器数量
            subsample: 样本采样比例
            colsample_bytree: 特征采样比例
            reg_alpha: L1正则化参数
            reg_lambda: L2正则化参数
            min_child_samples: 叶子节点最小样本数
            min_child_weight: 叶子节点最小权重
            random_state: 随机数种子
            n_jobs: 并行数
            verbose: 日志级别
        """
        self.objective = objective
        self.boosting_type = boosting_type
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self.min_child_weight = min_child_weight
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.feature_names = None

        # 训练后的属性，私有
        self.feature_importance_ = None

    # 私有方法
    def _get_model_params(self):
        """
        获取模型参数

        Returns:
            模型参数字典
        """
        params = {
            "objective": self.objective,
            "boosting_type": self.boosting_type,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "n_estimators": self.n_estimators,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "min_child_samples": self.min_child_samples,
            "min_child_weight": self.min_child_weight,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
        }
        params.update(self.kwargs)
        return params

    def _create_model(self):
        """创建模型实例"""
        model_params = self._get_model_params()
        model = lgb.LGBMRegressor(**model_params)
        return model

    def fit(
        self,
        X,
        y,
        sample_weight=None,
        X_val=None,
        y_val=None,
        early_stopping_rounds=50,
    ):
        """训练 LightGBM 回归模型，支持 early stopping"""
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

        # 量化模型训练优化：使用早停和验证集
        fit_params = {"X": X, "y": y, "sample_weight": sample_weight}

        # LightGBM 4.x 版本的 early stopping 设置
        # 构建验证集
        eval_set = [(X_val, y_val)]
        callbacks = [
            log_evaluation(period=1),  # 每1轮输出一次评估结果
        ]
        fit_params.update({"eval_set": eval_set})
        if early_stopping_rounds:
            # 添加回调函数实现 early stopping
            callbacks.append(early_stopping(stopping_rounds=early_stopping_rounds))

        fit_params.update({"callbacks": callbacks})

        self.model.fit(**fit_params)

        # 计算特征重要性
        self._compute_feature_importance()

        return self

    def _compute_feature_importance(self):
        """计算特征重要性"""
        if hasattr(self.model, "feature_importances_"):
            # 使用 LightGBM 内置的特征重要性
            importance = self.model.feature_importances_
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
            X: 特征数据，pd.DataFrame格式，必须包含训练时的特征顺序

        Returns:
            预测结果，pd.Series格式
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


def calculate_signal(symbol: str, factors_to_use: list, factor_info: dict):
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
        "objective": "regression",
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "max_depth": 8,
        "learning_rate": 0.01,
        "n_estimators": 800,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1,
        "reg_lambda": 1,
        "min_child_samples": 10,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": 1,
    }
    early_stopping_rounds = 50

    # 训练模型
    logger.info("开始滚动训练 LightGBM 模型")
    ret_step = int(
        pd.Timedelta(config.ret_frequency).total_seconds()
        / pd.Timedelta(config.frequency).total_seconds()
    )
    window = 60 * 24 * 30 * 12
    gap = ret_step
    pred_window = 60 * 24 * 30 * 16
    prediction_type = "regression"

    sample_weight = create_time_decay_weights(window - gap, decay=0.01)
    # 不加sample_weigh不行，结果都是烂的
    print(sample_weight[0], sample_weight.mean(), sample_weight[-1])

    factors_to_use = data_loader.filter_factors(
        factors_to_use=factors_to_use,
        factor_info=factor_info,
        normalize_features=True,
        filter_method="hierarchical_clustering",
        filter_params={"n_clusters": 10},
    )

    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=symbol,
        ret_frequency=config.ret_frequency,
        prediction_type=prediction_type,
        generate_features=False,
        force_recache=False,
        # 不normalize完全没法收敛
        normalize_features=True,
    )

    # 获取模型训练所需数据
    X_all, y_all = data["X_all"], data["y_all"]
    positions = []

    for idx in range(0, len(X_all) - window - pred_window + 1, pred_window):
        # 获取滚动窗口数据
        X_train = X_all.iloc[idx : idx + window - gap]
        y_train = y_all.iloc[idx : idx + window - gap]

        X_current = X_all.iloc[idx + window : idx + window + pred_window]
        y_current = y_all.iloc[idx + window : idx + window + pred_window]

        # 训练模型
        model = LGBMFinanceRegressionModel(**param)

        # 为了使用 early stopping，从训练数据中分割出验证集
        val_size = len(X_train) // 5  # 使用20%作为验证集
        X_train_split = X_train.iloc[:-val_size]
        y_train_split = y_train.iloc[:-val_size]
        X_val = X_train.iloc[-val_size:]
        y_val = y_train.iloc[-val_size:]

        # 对应调整样本权重
        sample_weight_split = (
            sample_weight[:-val_size] if sample_weight is not None else None
        )

        model.fit(
            X_train_split,
            y_train_split,
            sample_weight=sample_weight_split,
            X_val=X_val,
            y_val=y_val,
            early_stopping_rounds=early_stopping_rounds,
        )

        # 预测当前窗口
        y_pred = model.predict(X_current)
        positions.extend(y_pred.values)

        logger.info(
            f"滚动窗口 {idx // pred_window + 1} 训练完成，"
            f"当前时间: {X_all.index[idx + window]}"
        )

    signal = pd.DataFrame(
        {
            symbol: positions,
        },
        index=X_all.index[window : len(positions) + window],
    )

    def mean_fn(signal):
        # 不管是因子还是模型，最后的仓位都需要平稳化，否则换手太高了
        # 任何模型都一样，树模型和线性模型都需要平稳化
        return signal.ewm(span=ret_step, adjust=False).mean().fillna(0)

    signal = mean_fn(signal)

    signal = filter_top_bottom_signals(
        signal, window=24 * 60 * 7, top_ratio=0.1, bottom_ratio=0
    )
    signal *= 100

    # signal = clip_extreme_signals(
    #     signal, window=24 * 60 * 7, upper=0.9995, lower=0.0005
    # )
    # 去调因子，看看因子的影响

    signal = signal * 1000

    plot_signal(signal=signal, target_symbol=symbol, save_data=True)

    close_df = pd.DataFrame(
        {
            symbol: data["actual_close"][window : len(positions) + window],
        },
        index=X_all.index[window : len(positions) + window],
    )

    # 每5步取一个值，降低调仓频率
    # signal = signal[::5]
    # close_df = close_df[::5]

    draw_curve(
        df_close=close_df,
        sig=signal,
        fee=0.000,
        if_draw=True,
        from_dt="2021-01-01",
        default_shift=1,
        plot_path=f"{config.outputdir}/{symbol.replace('/', '_')}_pnl_curve.png",
        factor_name="",
    )
    draw_seg_return(
        df_close=close_df,
        sig=signal,
        plot_path=f"{config.outputdir}/{symbol.replace('/', '_')}_seg_return.png",
        factor_name="",
    )
    draw_rolling_ic(
        df_close=close_df,
        sig=signal,
        plot_path=f"{config.outputdir}/{symbol.replace('/', '_')}_rolling_ic.png",
        factor_name="",
    )

    return signal, close_df


def main():
    """主函数"""

    # 创建模型目录
    os.makedirs(config.modeldir, exist_ok=True)

    # 保存模型和结果
    time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = f"{config.outputdir}/lgbm_model_{time_seed}.png"

    # 读取filtered_features.csv获取有效因子
    features_file = config.model_feature_path
    df = pd.read_csv(features_file)
    # 过滤掉标记为删除的因子
    if config.filter_deleted and "delete" in df.columns:
        factors_to_use = df[df["delete"] == False]["expression"].tolist()
    else:
        factors_to_use = df["expression"].tolist()
    factor_info = {
        factor: {"sharpe_ratio": df[df["expression"] == factor]["sharpe_ratio"].iloc[0]}
        for factor in factors_to_use
    }
    logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")

    signal = {}
    close_df = {}

    for symbol in config.train_symbols:
        sig, close = calculate_signal(
            symbol=symbol, factors_to_use=factors_to_use, factor_info=factor_info
        )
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
        factor_name="lgbm_model",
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
    #         model_name="lgbm_model",
    #     )

    # # 保存模型配置和结果摘要
    # model_summary = {
    #     "model_type": "LGBMFinanceRegressionModel",
    #     "objective": model.objective,
    #     "boosting_type": model.boosting_type,
    #     "num_leaves": model.num_leaves,
    #     "max_depth": model.max_depth,
    #     "learning_rate": model.learning_rate,
    #     "n_estimators": model.n_estimators,
    #     "subsample": model.subsample,
    #     "colsample_bytree": model.colsample_bytree,
    #     "reg_alpha": model.reg_alpha,
    #     "reg_lambda": model.reg_lambda,
    #     "random_state": model.random_state,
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
    # with open(os.path.join(modeldir, "lgbm_model_summary.json"), "w") as f:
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

    # logger.info("LightGBM 模型训练和评估完成!")


if __name__ == "__main__":
    main()
