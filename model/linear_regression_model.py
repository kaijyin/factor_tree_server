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
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import SGDRegressor, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    make_scorer,
    mean_squared_error,
    r2_score,
    mean_absolute_error,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import (
    analyze_feature_importance,
    evaluate_daily_regression_trading_strategy,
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


def custom_directional_accuracy_score(y_true, y_pred):
    """
    自定义方向性准确率评分：预测方向与实际方向的一致性

    Args:
        y_true: 真实标签
        y_pred: 预测标签

    Returns:
        方向准确率，范围[0, 1]
    """
    if len(y_true) <= 1:
        return 0.0

    # 计算符号一致性
    true_signs = np.sign(y_true)
    pred_signs = np.sign(y_pred)

    # 忽略真实值为0的情况
    non_zero_mask = true_signs != 0
    if not non_zero_mask.any():
        return 0.0

    directional_accuracy = (
        true_signs[non_zero_mask] == pred_signs[non_zero_mask]
    ).mean()
    return directional_accuracy


class LinearFinanceRegressionModel(BaseEstimator, RegressorMixin):
    """
    LinearFinanceRegressionModel - 线性金融回归模型

    专门针对金融市场回归预测的线性模型封装，支持多种正则化方法
    """

    def __init__(
        self,
        model_type="sgd",  # 模型类型：'sgd', 'lasso', 'ridge', 'elasticnet'
        penalty="l2",  # 正则化类型：'l1', 'l2', 'elasticnet'
        alpha=1.0,  # 正则化强度
        l1_ratio=0.5,  # ElasticNet中L1与L2的混合比例
        max_iter=1000,  # 最大迭代次数
        tol=1e-8,  # 收敛容差
        random_state=42,  # 随机数种子
        fit_intercept=True,  # 是否拟合截距
        learning_rate="optimal",  # SGD学习率策略
        auto_tune=False,  # 是否启用自动超参数调优
        cv_folds=4,  # 交叉验证折数
        alpha_grid=np.logspace(-4, 1, 20),  # alpha参数搜索网格
        l1_ratio_grid=[0.1, 0.3, 0.5, 0.7, 0.9],  # l1_ratio搜索网格
        scoring_method="neg_mean_squared_error",  # 评分方法
        use_scaler=True,  # 是否使用标准化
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
            auto_tune: 是否自动调参
            cv_folds: 交叉验证折数
            alpha_grid: alpha参数搜索网格
            l1_ratio_grid: l1_ratio搜索网格
            scoring_method: 评分方法
            use_scaler: 是否使用标准化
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
        self.auto_tune = auto_tune
        self.cv_folds = cv_folds
        self.alpha_grid = alpha_grid
        self.l1_ratio_grid = l1_ratio_grid
        self.scoring_method = scoring_method
        self.use_scaler = use_scaler
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.feature_importance_ = None
        self.best_alpha_ = None
        self.best_l1_ratio_ = None
        self.cv_results_ = None
        self.top_10_params_ = None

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
            "random_state": self.random_state,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
        }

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

        # 其他模型类型(lasso, ridge)使用默认参数

        return base_params

    def _create_model(self, alpha=None, l1_ratio=None):
        """创建模型实例"""
        alpha = alpha or self.alpha
        l1_ratio = l1_ratio or self.l1_ratio

        model_params = self._get_model_params(alpha, l1_ratio)

        logger.info(f"创建{self.model_type}回归模型，参数: {model_params}")

        if self.model_type == "sgd":
            model = SGDRegressor(**model_params)
        elif self.model_type == "lasso":
            model = Lasso(**model_params)
        elif self.model_type == "ridge":
            model = Ridge(**model_params)
        elif self.model_type == "elasticnet":
            model = ElasticNet(**model_params)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        return model

    def _prepare_features(self, X, fit_scaler=False):
        """准备特征数据（标准化等）"""
        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 确保特征顺序与训练时一致
        if (
            hasattr(self, "feature_names")
            and self.feature_names is not None
            and not fit_scaler
        ):
            X = X[self.feature_names]

        # 标准化
        if self.use_scaler:
            if fit_scaler:
                self.scaler = StandardScaler()
                X_scaled = self.scaler.fit_transform(X)
            else:
                if self.scaler is None:
                    raise ValueError("标准化器尚未训练")
                X_scaled = self.scaler.transform(X)

            # 保持DataFrame格式
            X_processed = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        else:
            X_processed = X.copy()

        return X_processed

    def _tune_hyperparameters(self, X, y):
        """使用时间序列交叉验证调优超参数"""
        logger.info(f"开始超参数调优... 模型类型: {self.model_type}")

        # 每轮训练样本数是测试样本数的4倍
        sample_nums = len(X)
        one_batch_test_size = sample_nums // (4 + self.cv_folds)
        one_batch_train_size = 4 * one_batch_test_size

        logger.info(
            f"每轮训练样本数: {one_batch_train_size/1440:.1f}天, "
            f"测试样本数: {one_batch_test_size/1440:.1f}天"
        )

        # 创建时间序列交叉验证器
        tscv = TimeSeriesSplit(
            n_splits=self.cv_folds,
            max_train_size=one_batch_train_size,
            test_size=one_batch_test_size,
            gap=0,
        )

        # 创建基础模型
        base_model = self._create_model()

        # 参数网格
        param_grid = {"alpha": self.alpha_grid}

        # 如果是ElasticNet相关，还需要调优l1_ratio
        if self.model_type == "elasticnet" or (
            self.model_type == "sgd" and self.penalty == "elasticnet"
        ):
            param_grid["l1_ratio"] = self.l1_ratio_grid

        logger.info(f"参数网格: {param_grid}, 评分方法: {self.scoring_method}")

        # 根据评分方法选择scorer
        if self.scoring_method == "custom_ic":
            scorer = make_scorer(custom_ic_score)
        elif self.scoring_method == "custom_rank_ic":
            scorer = make_scorer(custom_rank_ic_score)
        elif self.scoring_method == "custom_directional_accuracy":
            scorer = make_scorer(custom_directional_accuracy_score)
        else:
            # 使用标准评分方法
            scorer = self.scoring_method

        # 网格搜索
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=tscv,
            scoring=scorer,
            n_jobs=-1,
            return_train_score=True,
            verbose=3,
        )

        logger.info("开始网格搜索...")
        import time

        start_time = time.time()

        grid_search.fit(X, y)

        end_time = time.time()
        logger.info(f"网格搜索完成，耗时: {end_time - start_time:.2f} 秒")

        # 获取所有结果并排序
        results_df = pd.DataFrame(grid_search.cv_results_)
        self.cv_results_ = results_df

        # 按测试分数降序排序
        results_df = results_df.sort_values("mean_test_score", ascending=False)

        # 获取前10个最佳参数组合
        top_10_results = results_df.head(10)

        logger.info("前10个最佳参数组合:")
        for i, (idx, row) in enumerate(top_10_results.iterrows(), 1):
            params_str = ", ".join([f"{k}: {v}" for k, v in row["params"].items()])
            logger.info(
                f"第{i}名: {params_str}, "
                f"分数: {row['mean_test_score']:.6f} (±{row['std_test_score']:.6f})"
            )

        # 保存详细结果
        self.top_10_params_ = top_10_results[
            ["params", "mean_test_score", "std_test_score"]
        ].to_dict("records")

        # 获取最佳参数
        self.best_alpha_ = grid_search.best_params_["alpha"]

        if "l1_ratio" in grid_search.best_params_:
            self.best_l1_ratio_ = grid_search.best_params_["l1_ratio"]
            logger.info(f"最佳l1_ratio参数: {self.best_l1_ratio_}")

        logger.info(f"最佳alpha参数: {self.best_alpha_}")
        return grid_search.best_estimator_

    def fit(self, X, y, sample_weight=None):
        """训练线性回归模型"""
        # 保存特征名称
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        else:
            raise ValueError("X必须是DataFrame格式")

        # 确保y是合适的格式
        if not isinstance(y, pd.Series):
            if len(y.shape) > 1 and y.shape[1] == 1:
                y = y.flatten()
            y = pd.Series(y, index=X.index)

        # 特征预处理
        X_processed = self._prepare_features(X, fit_scaler=True)

        logger.info("开始训练线性回归模型...")
        logger.info(f"训练样本数: {len(X)}, 特征数: {len(self.feature_names)}")

        # 超参数调优或使用默认参数
        if self.auto_tune:
            self.model = self._tune_hyperparameters(X_processed, y)
        else:
            self.model = self._create_model()
            # 训练模型
            if sample_weight is not None:
                self.model.fit(X_processed, y, sample_weight=sample_weight)
            else:
                self.model.fit(X_processed, y)

        # 计算特征重要性
        self._compute_feature_importance()

        logger.info("线性回归模型训练完成")
        return self

    def _compute_feature_importance(self):
        """计算特征重要性"""
        if self.model is None:
            return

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
            X: 特征数据

        Returns:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 特征预处理
        X_processed = self._prepare_features(X, fit_scaler=False)

        # 预测
        pred = self.model.predict(X_processed)

        return pred

    def evaluate(self, X, y, actual_return=None, actual_close=None, timestamp=None):
        """
        评估模型性能

        Args:
            X: 特征数据
            y: 真实标签
            actual_return: 实际收益率
            actual_close: 实际收盘价
            timestamp: 时间戳

        Returns:
            评估结果字典
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        y_pred = self.predict(X)

        # 计算回归指标
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        # 计算IC指标
        ic = custom_ic_score(y, y_pred)
        rank_ic = custom_rank_ic_score(y, y_pred)
        directional_accuracy = custom_directional_accuracy_score(y, y_pred)

        results = {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "ic": ic,
            "rank_ic": rank_ic,
            "directional_accuracy": directional_accuracy,
        }

        logger.info(f"测试集MSE: {mse:.6f}")
        logger.info(f"测试集RMSE: {rmse:.6f}")
        logger.info(f"测试集MAE: {mae:.6f}")
        logger.info(f"测试集R²: {r2:.6f}")
        logger.info(f"测试集IC: {ic:.6f}")
        logger.info(f"测试集Rank IC: {rank_ic:.6f}")
        logger.info(f"测试集方向准确率: {directional_accuracy:.6f}")

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame({"actual": y, "predicted": y_pred})

        # 添加实际回报和价格(如果提供)
        if actual_return is not None:
            test_predictions["actual_return"] = actual_return
        if actual_close is not None:
            test_predictions["actual_close"] = actual_close
        if timestamp is not None:
            test_predictions["timestamp"] = timestamp

        results["test_predictions"] = test_predictions
        return results

    def evaluate_trading(
        self,
        pred_df,
        actual_return=None,
        actual_close=None,
        timestamp=None,
        transaction_cost=0.0005,
        modeldir=config.modeldir,
    ):
        """
        评估交易策略性能

        Args:
            pred_df: 预测结果DataFrame
            actual_return: 实际收益率
            actual_close: 实际收盘价
            timestamp: 时间戳
            transaction_cost: 交易成本
            modeldir: 模型目录

        Returns:
            交易评估结果
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保预测数据框包含必要的列
        if actual_return is not None and "actual_return" not in pred_df:
            pred_df["actual_return"] = actual_return
        if actual_close is not None and "actual_close" not in pred_df:
            pred_df["actual_close"] = actual_close
        if timestamp is not None and "timestamp" not in pred_df:
            pred_df["timestamp"] = timestamp

        trading_results = evaluate_daily_regression_trading_strategy(
            prediction_df=pred_df,
            transaction_cost=transaction_cost,
            outputdir=modeldir,
        )

        return trading_results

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

        # 保存标准化器
        if self.scaler is not None:
            scaler_path = os.path.join(model_dir, "scaler.pkl")
            joblib.dump(self.scaler, scaler_path)

        # 拷贝config.py文件到模型目录
        try:
            config_source = os.path.join(config.repositorydir, "config.py")
            config_dest = os.path.join(model_dir, "config.py")
            shutil.copy2(config_source, config_dest)
            logger.info(f"已将config.py拷贝到: {config_dest}")
        except Exception as e:
            logger.warning(f"拷贝config.py失败: {e}")

        # 保存模型元数据
        meta = {
            "model_type": self.model_type,
            "penalty": self.penalty,
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
            "best_alpha": self.best_alpha_,
            "best_l1_ratio": self.best_l1_ratio_,
            "top_10_params": self.top_10_params_,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
            "auto_tune": self.auto_tune,
            "cv_folds": self.cv_folds,
            "scoring_method": self.scoring_method,
            "use_scaler": self.use_scaler,
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        # 保存交叉验证结果
        if self.cv_results_ is not None:
            self.cv_results_.to_csv(
                os.path.join(model_dir, "cv_results.csv"), index=False
            )

        # 保存特征重要性
        if self.feature_importance_ is not None:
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
            penalty=meta.get("penalty", "l2"),
            alpha=meta["alpha"],
            l1_ratio=meta.get("l1_ratio", 0.5),
            max_iter=meta["max_iter"],
            tol=meta["tol"],
            fit_intercept=meta["fit_intercept"],
            auto_tune=meta["auto_tune"],
            cv_folds=meta["cv_folds"],
            scoring_method=meta["scoring_method"],
            use_scaler=meta["use_scaler"],
        )

        # 恢复特征名称和最佳参数
        model_instance.feature_names = meta["feature_names"]
        model_instance.best_alpha_ = meta.get("best_alpha")
        model_instance.best_l1_ratio_ = meta.get("best_l1_ratio")

        # 加载模型
        model_path = os.path.join(model_dir, "linear_regression_model.pkl")
        if os.path.exists(model_path):
            model_instance.model = joblib.load(model_path)
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载标准化器
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            model_instance.scaler = joblib.load(scaler_path)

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
    try:
        features_file = config.model_feature_path
        df = pd.read_csv(features_file)
        # 过滤掉标记为删除的因子
        if config.filter_deleted and "delete" in df.columns:
            factors_to_use = df[df["delete"] == False]["expression"].tolist()
        else:
            factors_to_use = df["expression"].tolist()
        logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")
    except Exception as e:
        logger.warning(f"未能从CSV文件加载因子: {e}")
        factors_to_use = None
        logger.info("将使用所有可用因子")

    prediction_type = "regression"

    # 准备模型数据
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        generate_features=False,
        force_recache=False,
    )

    # 创建线性回归模型
    model = LinearFinanceRegressionModel(
        model_type="lasso",  # 可选择 'sgd', 'lasso', 'ridge', 'elasticnet'
        penalty="elasticnet",  # 可选择 'l1', 'l2', 'elasticnet'
        alpha=0.0001,  # 正则化强度
        l1_ratio=0.7,  # ElasticNet中L1占比
        auto_tune=False,  # 启用自动调参
        alpha_grid=np.logspace(-4, 1, 20),
        l1_ratio_grid=[0.1, 0.3, 0.5, 0.7, 0.9],
        max_iter=10000,
        scoring_method="custom_ic",  # 使用IC作为评分方法
        use_scaler=False,  # 使用标准化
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

    # 训练模型
    logger.info("开始训练线性回归模型...")
    model.fit(X_all, y_all)

    # 保存模型和结果
    model.save(model_dir=modeldir)

    # 评估模型
    evaluation_results = model.evaluate(
        X_test,
        y_test,
        actual_return=data["test_data"]["actual_return"],
        actual_close=data["test_data"]["actual_close"],
        timestamp=data["test_data"]["timestamp"],
    )

    # 评估交易策略
    trading_results = model.evaluate_trading(
        pred_df=evaluation_results["test_predictions"],
        transaction_cost=config.transaction_cost,
        modeldir=modeldir,
    )

    # 分析特征重要性
    if model.feature_importance_ is not None:
        # 获取因子表达式映射
        feature_expressions = data_loader.get_feature_expressions(
            model.feature_importance_.index
        )
        # 使用通用分析函数
        analyze_feature_importance(
            model=model,
            feature_expressions=feature_expressions,
            output_dir=modeldir,
            model_name="linear_regression",
        )

    # 保存模型配置和结果摘要
    model_summary = {
        "model_type": "LinearFinanceRegressionModel",
        "model_subtype": model.model_type,
        "penalty": model.penalty,
        "best_alpha": model.best_alpha_,
        "best_l1_ratio": model.best_l1_ratio_,
        "performance": {
            "mse": float(evaluation_results["mse"]),
            "rmse": float(evaluation_results["rmse"]),
            "mae": float(evaluation_results["mae"]),
            "r2": float(evaluation_results["r2"]),
            "ic": float(evaluation_results["ic"]),
            "rank_ic": float(evaluation_results["rank_ic"]),
            "directional_accuracy": float(evaluation_results["directional_accuracy"]),
        },
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "avg_win": float(trading_results["avg_win"]),
            "avg_loss": float(trading_results["avg_loss"]),
            "profit_factor": float(trading_results["profit_factor"]),
            "strategy_return": float(trading_results["strategy_return"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
            "sharpe_ratio": float(trading_results["sharpe_ratio"]),
            "max_capital_loss": float(trading_results["max_capital_loss"]),
            "max_capital_gain": float(trading_results["max_capital_gain"]),
            "cumulative_return": float(trading_results["cumulative_return"]),
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 保存结果摘要
    with open(os.path.join(modeldir, "linear_regression_summary.json"), "w") as f:
        json.dump(
            model_summary,
            f,
            indent=4,
            default=lambda x: (
                int(x)
                if isinstance(x, np.integer)
                else (
                    float(x)
                    if isinstance(x, np.floating)
                    else x.tolist() if isinstance(x, np.ndarray) else str(x)
                )
            ),
        )

    logger.info("线性回归模型训练和评估完成!")


if __name__ == "__main__":
    main()
