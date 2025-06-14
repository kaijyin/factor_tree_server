#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LinearFinanceBinaryModel - 二分类线性模型实现
用于金融预测的二分类模型封装，预测未来30分钟后价格涨跌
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import make_scorer, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import (
    analyze_feature_importance,
    evaluate_daily_binary_classification_trading_strategy,
    analyze_confidence_accuracy,
    analyze_binary_confidence_accuracy,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/binary_classify_training.log"),
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def custom_binary_precision_score(y_true, y_pred):
    """
    自定义二分类精确率评分函数

    Args:
        y_true: 真实标签，0或1
        y_pred: 预测标签，0或1

    Returns:
        float: 正向预测的精确率
    """
    # 计算正向预测的精确率
    positive_pred_mask = y_pred == 1
    if positive_pred_mask.any():
        precision = (y_true[positive_pred_mask] == 1).mean()
    else:
        precision = 0.0

    return precision


def custom_binary_recall_score(y_true, y_pred):
    """
    自定义二分类召回率评分函数

    Args:
        y_true: 真实标签，0或1
        y_pred: 预测标签，0或1

    Returns:
        float: 正向类别的召回率
    """
    # 计算正向类别的召回率
    true_positive_mask = y_true == 1
    if true_positive_mask.any():
        recall = (y_pred[true_positive_mask] == 1).mean()
    else:
        recall = 0.0

    return recall


def custom_binary_f1_score(y_true, y_pred):
    """
    自定义二分类F1评分函数

    Args:
        y_true: 真实标签，0或1
        y_pred: 预测标签，0或1

    Returns:
        float: F1分数
    """
    precision = custom_binary_precision_score(y_true, y_pred)
    recall = custom_binary_recall_score(y_true, y_pred)

    if precision + recall == 0:
        return 0.0

    f1 = 2 * (precision * recall) / (precision + recall)
    return f1


def custom_binary_balanced_score(y_true, y_pred):
    """
    自定义平衡二分类评分函数
    结合精确率和召回率的平衡分数

    Args:
        y_true: 真实标签，0或1
        y_pred: 预测标签，0或1

    Returns:
        float: 平衡分数
    """
    precision = custom_binary_precision_score(y_true, y_pred)
    recall = custom_binary_recall_score(y_true, y_pred)

    # 计算负向类别的准确率
    negative_true_mask = y_true == 0
    negative_pred_mask = y_pred == 0

    if negative_true_mask.any():
        negative_accuracy = (y_pred[negative_true_mask] == 0).mean()
    else:
        negative_accuracy = 0.0

    # 平衡分数：40%精确率 + 30%召回率 + 30%负向准确率
    balanced_score = 0.4 * precision + 0.3 * recall + 0.3 * negative_accuracy
    return balanced_score


class LinearFinanceBinaryModel(BaseEstimator, ClassifierMixin):
    """
    LinearFinanceBinaryModel - 二分类线性金融预测模型

    专门用于预测未来30分钟后价格涨跌的二分类模型
    支持SGDClassifier和LogisticRegression两种算法
    """

    def __init__(
        self,
        model_type="sgd",  # 模型类型：'sgd' 或 'logistic'
        penalty="l2",  # 正则化类型：'l1', 'l2', 'elasticnet'
        alpha=0.0001,  # 正则化强度（SGD使用）
        C=1.0,  # 正则化强度的倒数（LogisticRegression使用）
        l1_ratio=0.15,  # ElasticNet中L1与L2的混合比例
        max_iter=1000,  # 最大迭代次数
        tol=1e-5,  # 收敛容差
        random_state=42,  # 随机数种子
        fit_intercept=True,  # 是否拟合截距项
        learning_rate="optimal",  # 学习率策略（SGD使用）
        solver="lbfgs",  # 求解器（LogisticRegression使用）
        auto_tune=False,  # 是否启用自动超参数调优
        cv_folds=4,  # 交叉验证折数
        alpha_grid=np.logspace(-4, -1, 20),  # alpha参数搜索网格（SGD）
        C_grid=np.logspace(-2, 2, 20),  # C参数搜索网格（LogisticRegression）
        l1_ratio_grid=[0.1, 0.15, 0.5, 0.7, 0.9],  # l1_ratio搜索网格
        class_weight="balanced",  # 类别权重策略
        scoring_method="balanced_accuracy",  # 评分方法
        **kwargs,  # 其他传递给底层sklearn模型的参数
    ):
        """
        初始化LinearFinanceBinaryModel模型

        Args:
            model_type: 模型类型，'sgd'或'logistic'
            penalty: 正则化类型
            alpha: 正则化强度（SGD）
            C: 正则化强度的倒数（LogisticRegression）
            l1_ratio: ElasticNet中L1与L2的混合比例
            max_iter: 最大迭代次数
            tol: 收敛容差
            random_state: 随机数种子
            fit_intercept: 是否拟合截距
            learning_rate: 学习率策略（SGD）
            solver: 求解器（LogisticRegression）
            auto_tune: 是否自动调参
            cv_folds: 交叉验证折数
            alpha_grid: alpha参数搜索网格
            C_grid: C参数搜索网格
            l1_ratio_grid: l1_ratio搜索网格
            class_weight: 类别权重策略
            scoring_method: 评分方法
        """
        self.model_type = model_type
        self.penalty = penalty
        self.alpha = alpha
        self.C = C
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.solver = solver
        self.auto_tune = auto_tune
        self.cv_folds = cv_folds
        self.alpha_grid = alpha_grid
        self.C_grid = C_grid
        self.l1_ratio_grid = l1_ratio_grid
        self.class_weight = class_weight
        self.scoring_method = scoring_method
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.feature_names = None
        self.feature_importance_ = None
        self.best_params_ = None
        self.cv_results_ = None
        self.top_10_params_ = None

    def _get_model_params(self, **override_params):
        """
        根据模型类型获取模型参数

        Args:
            **override_params: 覆盖的参数

        Returns:
            模型参数字典
        """
        if self.model_type == "sgd":
            # SGDClassifier参数
            params = {
                "penalty": self.penalty,
                "alpha": self.alpha,
                "max_iter": self.max_iter,
                "tol": self.tol,
                "random_state": self.random_state,
                "fit_intercept": self.fit_intercept,
                "learning_rate": self.learning_rate,
                "loss": "log_loss",  # 使用逻辑回归损失
                "class_weight": self.class_weight,
                "n_jobs": -1,
            }

            # 添加ElasticNet参数
            if self.penalty == "elasticnet":
                params["l1_ratio"] = self.l1_ratio

        elif self.model_type == "logistic":
            # LogisticRegression参数
            params = {
                "penalty": self.penalty,
                "C": self.C,
                "max_iter": self.max_iter,
                "tol": self.tol,
                "random_state": self.random_state,
                "fit_intercept": self.fit_intercept,
                "solver": self.solver,
                "class_weight": self.class_weight,
                "n_jobs": -1,
            }

            # 添加ElasticNet参数
            if self.penalty == "elasticnet":
                params["l1_ratio"] = self.l1_ratio
                # ElasticNet需要saga求解器
                params["solver"] = "saga"

        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        # 应用覆盖参数
        params.update(override_params)
        return params

    def _create_model(self, **override_params):
        """创建模型实例"""
        model_params = self._get_model_params(**override_params)

        logger.info(f"创建{self.model_type}模型，参数: {model_params}")

        if self.model_type == "sgd":
            model = SGDClassifier(**model_params)
        elif self.model_type == "logistic":
            model = LogisticRegression(**model_params)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        return model

    def _tune_hyperparameters(self, X, y):
        """使用时间序列交叉验证调优超参数"""
        logger.info(f"开始超参数调优... 模型类型: {self.model_type}")

        # 时间序列交叉验证设置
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
        if self.model_type == "sgd":
            param_grid = {"alpha": self.alpha_grid}
        else:  # logistic
            param_grid = {"C": self.C_grid}

        # 如果是ElasticNet，还需要调优l1_ratio
        if self.penalty == "elasticnet":
            param_grid["l1_ratio"] = self.l1_ratio_grid

        logger.info(f"参数网格: {param_grid}, 评分方法: {self.scoring_method}")

        # 选择评分器
        if self.scoring_method == "custom_binary_precision":
            scorer = make_scorer(custom_binary_precision_score)
        elif self.scoring_method == "custom_binary_recall":
            scorer = make_scorer(custom_binary_recall_score)
        elif self.scoring_method == "custom_binary_f1":
            scorer = make_scorer(custom_binary_f1_score)
        elif self.scoring_method == "custom_binary_balanced":
            scorer = make_scorer(custom_binary_balanced_score)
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

        # 保存结果
        results_df = pd.DataFrame(grid_search.cv_results_)
        self.cv_results_ = results_df

        # 按测试分数降序排序
        results_df = results_df.sort_values("mean_test_score", ascending=False)
        top_10_results = results_df.head(10)

        logger.info("前10个最佳参数组合:")
        for i, (idx, row) in enumerate(top_10_results.iterrows(), 1):
            params_str = ", ".join([f"{k}: {v}" for k, v in row["params"].items()])
            logger.info(
                f"第{i}名: {params_str}, 分数: {row['mean_test_score']:.6f} "
                f"(±{row['std_test_score']:.6f})"
            )

        # 保存详细结果
        self.top_10_params_ = top_10_results[
            ["params", "mean_test_score", "std_test_score"]
        ].to_dict("records")

        # 保存最佳参数
        self.best_params_ = grid_search.best_params_
        logger.info(f"最佳参数: {self.best_params_}")

        return grid_search.best_estimator_

    def fit(self, X, y, sample_weight=None):
        """训练二分类模型"""
        logger.info("开始训练LinearFinanceBinaryModel...")

        # 保存特征名称
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        else:
            raise ValueError("X必须是DataFrame格式")

        # 确保y是合适的格式
        if not isinstance(y, (pd.Series, np.ndarray)):
            y = np.array(y)

        # 检查标签是否为二分类
        unique_labels = np.unique(y)
        if len(unique_labels) != 2 or not all(
            label in [0, 1] for label in unique_labels
        ):
            logger.warning(f"标签不是标准二分类格式: {unique_labels}")
            # 如果需要，可以在这里转换标签格式

        # 打印类别分布
        class_counts = np.bincount(y.astype(int))
        total_samples = len(y)
        class_distribution = {i: count for i, count in enumerate(class_counts)}
        logger.info(f"类别分布: {class_distribution}")

        # 计算类别比例
        class_ratios = {
            i: count / total_samples for i, count in enumerate(class_counts)
        }
        logger.info(f"类别比例: {class_ratios}")

        # 超参数调优或使用默认参数
        if self.auto_tune:
            self.model = self._tune_hyperparameters(X, y)
        else:
            self.model = self._create_model()
            # 训练模型
            if sample_weight is not None:
                self.model.fit(X, y, sample_weight=sample_weight)
            else:
                self.model.fit(X, y)

        # 计算特征重要性
        self._compute_feature_importance()

        logger.info("LinearFinanceBinaryModel训练完成")
        return self

    def _compute_feature_importance(self):
        """计算特征重要性"""
        if self.model is None:
            return

        if hasattr(self.model, "coef_"):
            # 对于二分类，直接使用系数的绝对值
            importance = np.abs(self.model.coef_[0])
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
            预测结果（0或1）
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 确保特征顺序与训练时一致
        if hasattr(self, "feature_names") and self.feature_names is not None:
            X = X[self.feature_names]

        return self.model.predict(X)

    def predict_proba(self, X):
        """
        预测类别概率

        Args:
            X: 特征数据

        Returns:
            类别概率，shape为(n_samples, 2)
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 确保特征顺序与训练时一致
        if hasattr(self, "feature_names") and self.feature_names is not None:
            X = X[self.feature_names]

        return self.model.predict_proba(X)

    def evaluate(self, X, y):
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
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
            classification_report,
            confusion_matrix,
        )

        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)

        # 计算各种评估指标
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y, y_pred_proba[:, 1])
        except ValueError:
            auc = 0.0

        report = classification_report(y, y_pred, zero_division=0)
        conf_matrix = confusion_matrix(y, y_pred)

        results = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "auc": auc,
            "classification_report": report,
            "confusion_matrix": conf_matrix,
        }

        logger.info(f"测试集准确率: {accuracy:.6f}")
        logger.info(f"测试集精确率: {precision:.6f}")
        logger.info(f"测试集召回率: {recall:.6f}")
        logger.info(f"测试集F1分数: {f1:.6f}")
        logger.info(f"测试集AUC: {auc:.6f}")
        logger.info(f"分类报告:\n{report}")
        logger.info(f"混淆矩阵:\n{conf_matrix}")

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame(
            {
                "actual": y,
                "predicted": y_pred,
                "prob_negative": y_pred_proba[:, 0],
                "prob_positive": y_pred_proba[:, 1],
            }
        )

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
            modeldir: 模型输出目录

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

        analyze_binary_confidence_accuracy(
            df=pred_df.copy(), output_dir=os.path.join(modeldir, "confidence_analysis")
        )

        trading_results = evaluate_daily_binary_classification_trading_strategy(
            prediction_df=pred_df.copy(),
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
        model_path = os.path.join(model_dir, "binary_model.pkl")
        joblib.dump(self.model, model_path)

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
            "C": self.C,
            "l1_ratio": self.l1_ratio,
            "best_params": self.best_params_,
            "top_10_params": self.top_10_params_,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
            "auto_tune": self.auto_tune,
            "cv_folds": self.cv_folds,
            "class_weight": self.class_weight,
            "scoring_method": self.scoring_method,
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        if self.cv_results_ is not None:
            # 保存交叉验证结果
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
            alpha=meta.get("alpha", 0.0001),
            C=meta.get("C", 1.0),
            l1_ratio=meta.get("l1_ratio", 0.15),
            max_iter=meta["max_iter"],
            tol=meta["tol"],
            fit_intercept=meta["fit_intercept"],
            auto_tune=meta["auto_tune"],
            cv_folds=meta["cv_folds"],
            class_weight=meta["class_weight"],
            scoring_method=meta["scoring_method"],
        )

        # 恢复特征名称和最佳参数
        model_instance.feature_names = meta["feature_names"]
        model_instance.best_params_ = meta.get("best_params")

        # 加载模型
        model_path = os.path.join(model_dir, "binary_model.pkl")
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
    # 设置随机种子
    np.random.seed(42)

    # 导入所需模块
    from util.model_dataloader import FactorDataLoader

    # 评分函数列表
    scoring_methods = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "balanced_accuracy",
        "custom_binary_precision",
        "custom_binary_recall",
        "custom_binary_f1",
        "custom_binary_balanced",
    ]

    # 模型类型列表
    model_types = ["sgd", "logistic"]

    os.makedirs(config.modeldir, exist_ok=True)

    # 选择要测试的组合
    test_combinations = [
        ("sgd", "custom_binary_balanced"),
        ("logistic", "roc_auc"),
    ]

    # for model_type, scoring_method in test_combinations:
    if True:
        model_type, scoring_method = "sgd", "custom_binary_balanced"
        # logger.info(f"开始训练 {model_type} 模型，评分方法: {scoring_method}")

        # 保存模型和结果
        time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
        modeldir = (
            config.modeldir + f"/binary_{model_type}_{scoring_method}_{time_seed}"
        )

        # 加载数据
        data_loader = FactorDataLoader(
            start_month=config.train_start_month,
            end_month=config.train_end_month,
            frequency=config.frequency,
            train_symbols=config.train_symbols,
        )

        # 读取有效因子
        try:
            features_file = config.model_feature_path
            df = pd.read_csv(features_file)
            if config.filter_deleted and "delete" in df.columns:
                factors_to_use = df[df["delete"] == False]["expression"].tolist()
            else:
                factors_to_use = df["expression"].tolist()
            logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")
        except Exception as e:
            logger.warning(f"未能从CSV文件加载因子: {e}")
            factors_to_use = None
            logger.info("将使用所有可用因子")

        # 准备模型数据（注意这里使用 "binary" 作为 prediction_type）
        prediction_type = "binary"
        data = data_loader.prepare_model_data(
            factors_to_use=factors_to_use,
            target_symbol=config.target_symbol,
            prediction_type=prediction_type,
            generate_features=False,
            force_recache=False,
        )

        # 创建模型
        if model_type == "sgd":
            model = LinearFinanceBinaryModel(
                model_type="sgd",
                penalty="l1",
                l1_ratio=1,
                alpha=0.005,
                auto_tune=False,
                alpha_grid=np.logspace(-5, -2, 20),
                l1_ratio_grid=[0.1, 0.15, 0.5, 0.7, 0.9],
                max_iter=5000,
                class_weight="balanced",
                scoring_method=scoring_method,
            )
        else:  # logistic
            model = LinearFinanceBinaryModel(
                model_type="logistic",
                penalty="l2",
                C=1.0,
                auto_tune=True,
                C_grid=np.logspace(-2, 2, 20),
                l1_ratio_grid=[0.1, 0.15, 0.5, 0.7, 0.9],
                max_iter=1000,
                solver="lbfgs",
                class_weight="balanced",
                scoring_method=scoring_method,
            )

        # 获取模型训练所需数据
        X_all, y_all = data["X_all"], data["y_all"]
        X_test, y_test = data["test_data"]["X_test"], data["test_data"]["y_test"]

        logger.info(f"训练集大小: {X_all.shape}, 测试集大小: {X_test.shape}")
        logger.info(
            f"训练集类别分布: {np.bincount(y_all)}, "
            f"测试集类别分布: {np.bincount(y_test)}"
        )

        # 训练模型
        logger.info("开始训练LinearFinanceBinaryModel...")
        model.fit(X_all, y_all)

        # 保存模型
        model.save(model_dir=modeldir)

        # 评估模型
        evaluation_results = model.evaluate(
            X_test,
            y_test,
        )

        # 评估交易策略
        trading_results = model.evaluate_trading(
            pred_df=evaluation_results["test_predictions"],
            transaction_cost=config.transaction_cost,
            modeldir=modeldir,
            actual_return=data["test_data"]["actual_return"],
            actual_close=data["test_data"]["actual_close"],
            timestamp=data["test_data"]["timestamp"],
        )

        # 分析特征重要性
        if model.feature_importance_ is not None:
            feature_expressions = data_loader.get_feature_expressions(
                model.feature_importance_.index
            )
            analyze_feature_importance(
                model=model,
                feature_expressions=feature_expressions,
                output_dir=modeldir,
                model_name="binary_finance",
            )

        # 保存结果摘要
        model_summary = {
            "model_type": f"LinearFinanceBinaryModel_{model_type}",
            "prediction_type": prediction_type,
            "best_params": model.best_params_,
            "performance": {
                "accuracy": float(evaluation_results["accuracy"]),
                "precision": float(evaluation_results["precision"]),
                "recall": float(evaluation_results["recall"]),
                "f1_score": float(evaluation_results["f1_score"]),
                "auc": float(evaluation_results["auc"]),
                "confusion_matrix": str(evaluation_results["confusion_matrix"]),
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
        with open(os.path.join(modeldir, "binary_model_summary.json"), "w") as f:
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

        logger.info(f"{model_type} 二分类模型训练和评估完成!")


if __name__ == "__main__":
    main()
