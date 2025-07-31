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

        logger.info(f"创建{self.model_type}回归模型，参数: {model_params}")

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

    def save(self, model_dir):
        """
        保存模型及相关信息

        Args:
            model_dir: 模型保存目录
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        os.makedirs(model_dir, exist_ok=True)

        # 保存模型
        model_path = os.path.join(model_dir, "linear_regression_model.pkl")
        joblib.dump(self.model, model_path)

        # 拷贝config.py文件到模型目录
        try:
            config_source = os.path.join(config.repositorydir, "config.py")
            config_dest = os.path.join(model_dir, "config.py")
            shutil.copy2(config_source, config_dest)
            logger.info(f"已将config.py拷贝到: {config_dest}")
        except Exception as e:
            logger.warning(f"拷贝config.py失败: {e}")

        # 保存模型超参数
        meta = {
            "model_type": self.model_type,
            "alpha": self.alpha,
            "fit_intercept": self.fit_intercept,
            "l1_ratio": self.l1_ratio,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "penalty": self.penalty,
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        # 保存特征重要性
        self.feature_importance_.to_csv(
            os.path.join(model_dir, "feature_importance.csv")
        )

        logger.info(f"模型和相关信息已保存到: {model_dir}")

    @classmethod
    def load(cls, model_dir):
        """
        加载模型及相关信息

        Args:
            model_dir: 模型保存目录

        Returns:
            加载的模型实例
        """
        # 加载元数据
        with open(os.path.join(model_dir, "model_metadata.json"), "r") as f:
            meta = json.load(f)

        # 创建模型实例
        model_instance = cls(
            model_type=meta["model_type"],
            alpha=meta["alpha"],
            fit_intercept=meta["fit_intercept"],
            l1_ratio=meta["l1_ratio"],
            max_iter=meta["max_iter"],
            tol=meta["tol"],
            penalty=meta["penalty"],
        )

        # 恢复特征名称和最佳参数
        model_instance.feature_names = meta["feature_names"]

        # 加载模型
        model_path = os.path.join(model_dir, "linear_regression_model.pkl")
        if os.path.exists(model_path):
            model_instance.model = joblib.load(model_path)
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载特征重要性
        importance_path = os.path.join(model_dir, "feature_importance.csv")
        if os.path.exists(importance_path):
            model_instance.feature_importance_ = pd.read_csv(
                importance_path, index_col=0
            ).iloc[:, 0]

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


def main():
    """主函数"""

    # 导入所需模块
    from util.model_dataloader import FactorDataLoader

    # 创建模型目录
    os.makedirs(config.modeldir, exist_ok=True)

    # 保存模型和结果
    time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
    modeldir = config.modeldir + f"/linear_regression_{time_seed}"

    # 加载数据
    data_loader = FactorDataLoader(
        start_month=config.train_start_month,
        end_month=config.train_end_month,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    # 读取filtered_features.csv获取有效因子
    features_file = config.model_feature_path
    df = pd.read_csv(features_file)
    # 过滤掉标记为删除的因子
    if config.filter_deleted and "delete" in df.columns:
        factors_to_use = df[df["delete"] == False]["expression"].tolist()
    else:
        factors_to_use = df["expression"].tolist()
    logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")

    prediction_type = "regression"

    # 准备模型数据
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        generate_features=False,
        force_recache=False,
    )

    # 获取模型训练所需数据
    X_all, y_all = data["X_all"], data["y_all"]
    X_test, y_test = data["test_data"]["X_test"], data["test_data"]["y_test"]

    logger.info(f"训练集大小: {X_all.shape}, 测试集大小: {X_test.shape}")
    logger.info(
        f"训练集起始时间: {data['timestamp'].min()} 结束时间: {data['timestamp'].max()}"
    )
    logger.info(
        f"测试集起始时间: {data['test_data']['timestamp'].min()} "
        f"结束时间: {data['test_data']['timestamp'].max()}"
    )
    # 0-100，顺序编号
    # print(f"index {X_all.index} {y_all.index}")

    print(f"训练集大小: {X_all.shape}, 测试集大小: {X_test.shape}")

    # logger.info(X_all.describe(), "\n", y_all.describe())
    # logger.info("特征名称:", X_all.columns.tolist())

    param = {
        "model_type": "elasticnet",  # 可选择 'sgd', 'lasso', 'ridge', 'elasticnet'
        "alpha": 1,  # 正则化强度
        "l1_ratio": 0.0001,  # L1正则化的比例
        "fit_intercept": True,  # 是否拟合截距
    }

    # 训练模型
    logger.info("开始滚动训练线性回归模型")
    ret_step = int(
        pd.Timedelta(config.ret_frequency).total_seconds()
        / pd.Timedelta(config.frequency).total_seconds()
    )
    window = 60 * 24 * 30 * 3  # 30天的滚动窗口
    gap = ret_step
    pred_window = 60 * 24 * 2

    sample_weight = create_time_decay_weights(window - gap, decay=0.5)

    evaluation_results = []
    positions = []
    window_timestamps = []  # 添加这行来存储每个窗口的时间戳

    # 后续
    # 1.筛因子，先计算因子之间的相关性，去除相关性高于0.3的因子
    # 2.滚动训练模型，使用线性回归模型
    # 3.画出评估变化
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
            config.target_symbol: positions,
        },
        index=data["timestamp"][window : len(positions) + window],
    )

    signal = np.clip(signal * 1000, -1, 1)
    # signal = signal / signal.abs().rolling(window=window).max()

    def mean_fn(signal):
        return signal.ewm(alpha=0.1, adjust=False).mean().fillna(0)
        # return signal.rolling(window=ret_step).mean().fillna(0)

    signal = mean_fn(signal)

    close_df = pd.DataFrame(
        {
            config.target_symbol: data["actual_close"][
                window : len(positions) + window
            ],
        },
        index=data["timestamp"][window : len(positions) + window],
    )

    pnl = draw_curve(
        df_close=close_df,
        sig=signal,
        fee=0.000,
        if_draw=True,
        from_dt="2021-01-01",
        default_shift=1,
        plot_path="pnl_curve.png",
        factor_name="",
    )

    portfolio = PortfolioMetrics(sig=signal, pnl=pnl)
    portfolio.calculate_all_metrics()
    logger.info("模型评估结果:")
    for key, value in portfolio.metrics.items():
        logger.info(f"{key}: {value}")

    from matplotlib import pyplot as plt

    evaluation_results = pd.DataFrame(evaluation_results, index=window_timestamps)
    # 绘制评估指标随时间变化的图
    plt.figure(figsize=(16, 12))

    # IC随时间变化
    plt.subplot(2, 2, 1)
    plt.plot(
        evaluation_results.index, evaluation_results["ic"], color="blue", linewidth=2
    )
    plt.title("IC (Information Coefficient) Over Time")
    plt.xlabel("Time")
    plt.ylabel("IC")
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color="red", linestyle="--", alpha=0.5)

    # Rank IC随时间变化
    plt.subplot(2, 2, 2)
    plt.plot(
        evaluation_results.index,
        evaluation_results["rank_ic"],
        color="green",
        linewidth=2,
    )
    plt.title("Rank IC Over Time")
    plt.xlabel("Time")
    plt.ylabel("Rank IC")
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color="red", linestyle="--", alpha=0.5)

    # R²随时间变化
    plt.subplot(2, 2, 3)
    plt.plot(
        evaluation_results.index, evaluation_results["r2"], color="orange", linewidth=2
    )
    plt.title("R² Score Over Time")
    plt.xlabel("Time")
    plt.ylabel("R²")
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color="red", linestyle="--", alpha=0.5)

    # RMSE随时间变化
    plt.subplot(2, 2, 4)
    plt.plot(
        evaluation_results.index,
        evaluation_results["rmse"],
        color="purple",
        linewidth=2,
    )
    plt.title("RMSE Over Time")
    plt.xlabel("Time")
    plt.ylabel("RMSE")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("evaluation_metrics_over_time.png", dpi=300, bbox_inches="tight")

    # 打印评估指标的统计信息
    logger.info("\n评估指标统计:")
    logger.info(
        f"IC - 均值: {evaluation_results['ic'].mean():.4f}, 标准差: {evaluation_results['ic'].std():.4f}"
    )
    logger.info(
        f"Rank IC - 均值: {evaluation_results['rank_ic'].mean():.4f}, 标准差: {evaluation_results['rank_ic'].std():.4f}"
    )
    logger.info(
        f"R² - 均值: {evaluation_results['r2'].mean():.4f}, 标准差: {evaluation_results['r2'].std():.4f}"
    )
    logger.info(
        f"RMSE - 均值: {evaluation_results['rmse'].mean():.4f}, 标准差: {evaluation_results['rmse'].std():.4f}"
    )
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
