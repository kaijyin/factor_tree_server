#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LassoFinanceModel - Lasso线性模型实现
用于金融预测的Lasso回归和分类模型封装
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import logging
import joblib
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import Lasso, LogisticRegression, SGDClassifier, SGDRegressor

from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import make_scorer, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import pickle

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import (
    analyze_feature_importance,
    evaluate_daily_classification_trading_strategy,
    evaluate_daily_regression_trading_strategy,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lasso_finance_training.log"),
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


def custom_minority_weighted_score(y_true, y_pred):
    """
    自定义评分函数：给少数类更高的权重

    Args:
        y_true: 真实标签
        y_pred: 预测标签

    Returns:
        加权分数，少数类错误惩罚更重
    """
    # 计算各类别的样本数
    unique_classes, class_counts = np.unique(y_true, return_counts=True)
    total_samples = len(y_true)

    # 计算各类别的权重（逆频率）
    class_weights = {}
    for cls, count in zip(unique_classes, class_counts):
        # 少数类权重更高
        class_weights[cls] = total_samples / (len(unique_classes) * count)

    # 计算加权准确率
    correct_predictions = y_true == y_pred
    weighted_score = 0
    total_weight = 0

    for cls in unique_classes:
        cls_mask = y_true == cls
        cls_accuracy = correct_predictions[cls_mask].mean() if cls_mask.any() else 0
        weight = class_weights[cls]
        weighted_score += cls_accuracy * weight
        total_weight += weight

    return weighted_score / total_weight if total_weight > 0 else 0


def custom_minority_f1_score(y_true, y_pred):
    """
    自定义F1评分：重点关注少数类的F1分数
    """
    from sklearn.metrics import f1_score

    # 计算各类别的F1分数
    f1_scores = f1_score(y_true, y_pred, average=None, labels=np.unique(y_true))

    # 计算类别频率
    unique_classes, class_counts = np.unique(y_true, return_counts=True)
    total_samples = len(y_true)

    # 给少数类更高权重
    weights = []
    for count in class_counts:
        # 频率越低，权重越高
        weight = np.log(total_samples / count)  # 对数权重
        weights.append(weight)

    weights = np.array(weights)
    weights = weights / weights.sum()  # 归一化

    # 加权平均F1分数
    weighted_f1 = np.average(f1_scores, weights=weights)
    return weighted_f1


def custom_signal_focused_score(y_true, y_pred):
    """
    自定义评分：专注于交易信号(-1和1)的准确性，忽略中性(0)
    """
    # 只考虑非中性的预测
    signal_mask = (y_true != 0) | (y_pred != 0)

    if not signal_mask.any():
        return 0.0

    y_true_signals = y_true[signal_mask]
    y_pred_signals = y_pred[signal_mask]

    # 计算信号准确率
    signal_accuracy = (y_true_signals == y_pred_signals).mean()

    # 额外奖励：正确预测到真实信号
    true_signal_mask = y_true_signals != 0
    if true_signal_mask.any():
        true_signal_accuracy = (
            y_true_signals[true_signal_mask] == y_pred_signals[true_signal_mask]
        ).mean()
        # 组合分数：70%整体信号准确率 + 30%真实信号准确率
        combined_score = 0.7 * signal_accuracy + 0.3 * true_signal_accuracy
    else:
        combined_score = signal_accuracy

    return combined_score


def custom_directional_precision_score(y_true, y_pred):
    """
    自定义验证集评分函数：计算正向或负向信号精确率的最大值

    精确率(Precision) = 正确预测的信号数 / 预测为该信号的总数
    返回正向精确率和负向精确率中的最大值

    Args:
        y_true: 真实标签，期望值为 -1, 0, 1
        y_pred: 预测标签，期望值为 -1, 0, 1

    Returns:
        float: 正向或负向精确率的最大值 [0, 1]
    """
    import numpy as np

    # 确保输入是numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 计算正向信号(1)的精确率
    positive_pred_mask = y_pred == 1
    if positive_pred_mask.any():
        positive_precision = (y_true[positive_pred_mask] == 1).mean()
    else:
        positive_precision = 0.0

    # 计算负向信号(-1)的精确率
    negative_pred_mask = y_pred == -1
    if negative_pred_mask.any():
        negative_precision = (y_true[negative_pred_mask] == -1).mean()
    else:
        negative_precision = 0.0

    # 返回两个方向精确率的最大值
    max_precision = max(positive_precision, negative_precision)

    return max_precision


def custom_weighted_directional_precision_score(y_true, y_pred):
    """
    加权方向性精确率评分函数：根据信号数量加权
    计算正向和负向的精确率，并根据预测信号数量给予权重
    给予更多权重给预测信号较多的方向，鼓励模型积极给出信号

    Args:
        y_true: 真实标签，期望值为 -1, 0, 1
        y_pred: 预测标签，期望值为 -1, 0, 1

    Returns:
        float: 加权方向性精确率分数 [0, 1]
    """
    import numpy as np

    # 确保输入是numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 计算正向信号(1)的精确率
    positive_pred_mask = y_pred == 1
    positive_pred_count = positive_pred_mask.sum()
    if positive_pred_count > 0:
        positive_precision = (y_true[positive_pred_mask] == 1).mean()
    else:
        positive_precision = 0.0

    # 计算负向信号(-1)的精确率
    negative_pred_mask = y_pred == -1
    negative_pred_count = negative_pred_mask.sum()
    if negative_pred_count > 0:
        negative_precision = (y_true[negative_pred_mask] == -1).mean()
    else:
        negative_precision = 0.0

    # 根据预测信号数量计算权重
    total_signals = positive_pred_count + negative_pred_count
    if total_signals == 0:
        return 0.0

    positive_weight = positive_pred_count / total_signals
    negative_weight = negative_pred_count / total_signals

    # 加权平均精确率
    weighted_precision = (
        positive_precision * positive_weight + negative_precision * negative_weight
    )

    return weighted_precision


def custom_weighted_directional_accuracy_score(y_true, y_pred):
    """
    加权方向性准确度评分函数：计算正向和负向的加权准确度，取最大值

    加权准确度 = (正确预测的信号数 / 该方向真实信号总数) * 权重
    权重基于该方向预测信号的数量，鼓励模型积极给出信号

    Args:
        y_true: 真实标签，期望值为 -1, 0, 1
        y_pred: 预测标签，期望值为 -1, 0, 1

    Returns:
        float: 正向或负向加权准确度的最大值 [0, 1]
    """
    import numpy as np

    # 确保输入是numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 计算正向信号(1)的加权准确度
    # 真实正向信号的位置
    true_positive_mask = y_true == 1
    true_positive_count = true_positive_mask.sum()

    # 预测正向信号的数量（作为权重因子）
    pred_positive_count = (y_pred == 1).sum()

    if true_positive_count > 0:
        # 在真实正向信号中，被正确预测为正向的数量
        correct_positive = ((y_true == 1) & (y_pred == 1)).sum()
        positive_accuracy = correct_positive / true_positive_count

        # 权重：基于预测信号数量，鼓励积极预测
        positive_weight = min(
            pred_positive_count / max(true_positive_count, 1), 2.0
        )  # 最大权重为2
        positive_weighted_accuracy = positive_accuracy * positive_weight
    else:
        positive_weighted_accuracy = 0.0

    # 计算负向信号(-1)的加权准确度
    # 真实负向信号的位置
    true_negative_mask = y_true == -1
    true_negative_count = true_negative_mask.sum()

    # 预测负向信号的数量（作为权重因子）
    pred_negative_count = (y_pred == -1).sum()

    if true_negative_count > 0:
        # 在真实负向信号中，被正确预测为负向的数量
        correct_negative = ((y_true == -1) & (y_pred == -1)).sum()
        negative_accuracy = correct_negative / true_negative_count

        # 权重：基于预测信号数量，鼓励积极预测
        negative_weight = min(
            pred_negative_count / max(true_negative_count, 1), 2.0
        )  # 最大权重为2
        negative_weighted_accuracy = negative_accuracy * negative_weight
    else:
        negative_weighted_accuracy = 0.0

    # 返回两个方向加权准确度的最大值
    max_weighted_accuracy = max(positive_weighted_accuracy, negative_weighted_accuracy)

    # 确保分数不超过1.0
    return min(max_weighted_accuracy, 1.0)


class LinearFinanceModel(BaseEstimator):
    """
    LinearFinanceModel - Lasso线性金融预测模型

    针对金融市场的Lasso模型封装，提供适合金融预测的接口和工具
    支持回归和三分类任务
    """

    def __init__(
        self,
        prediction_type="classification",  # 预测类型：'classification'分类或'regression'回归
        penalty="l1",  # 正则化类型：'l1' Lasso、'l2' Ridge、'elasticnet' ElasticNet
        alpha=1.0,  # L1正则化强度，值越大正则化越强，控制模型复杂度和特征选择
        l1_ratio=0.5,  # ElasticNet中L1与L2的混合比例，0完全L2，1完全L1，0.5均衡混合
        max_iter=1000,  # 最大迭代次数，优化算法的收敛上限
        tol=1e-4,  # 收敛容差，当损失函数变化小于此值时停止训练
        random_state=42,  # 随机数种子，确保结果可重现
        fit_intercept=True,  # 是否拟合截距项（偏置项），通常建议为True
        learning_rate="optimal",  # 学习率策略，'optimal'为自适应学习率
        normalize_features=True,  # 是否标准化特征，对于金融数据通常有助于模型性能
        auto_tune=False,  # 是否启用自动超参数调优（网格搜索）
        cv_folds=5,  # 交叉验证折数，用于自动调参时的模型评估
        alpha_grid=np.logspace(
            -3, -1, 10
        ),  # alpha参数搜索网格，auto_tune=True时使用，默认为对数空间[1e-4, 100]
        l1_ratio_grid=[
            0.1,
            0.3,
            0.5,
            0.7,
            0.9,
        ],  # l1_ratio搜索网格，ElasticNet调参时使用，默认[0.1, 0.5, 0.7, 0.9]
        class_weight="balanced",  # 分类任务的类别权重策略：'balanced'自动平衡、None不加权、或自定义字典
        scoring_method="balanced_accuracy",  # 评分方法：'accuracy'、'f1'、'roc_auc'等，分类任务使用
        **kwargs,  # 其他传递给底层sklearn模型的参数
    ):
        """
        初始化LinearFinanceModel模型

        Args:
            prediction_type: 预测类型，'classification'或'regression'
            penalty: 正则化类型，'l1', 'l2', 或'elasticnet'
            alpha: 正则化强度，值越大正则化越强
            l1_ratio: ElasticNet中L1与L2的混合比例
            max_iter: 最大迭代次数
            tol: 收敛容差
            random_state: 随机数种子
            fit_intercept: 是否拟合截距
            normalize_features: 是否标准化特征
            auto_tune: 是否自动调参
            cv_folds: 交叉验证折数
            alpha_grid: alpha参数搜索网格
            l1_ratio_grid: l1_ratio搜索网格
            class_weight: 分类任务的类别权重，'balanced'或None
        """
        self.prediction_type = prediction_type
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.normalize_features = normalize_features
        self.auto_tune = auto_tune
        self.cv_folds = cv_folds
        self.alpha_grid = alpha_grid
        self.l1_ratio_grid = l1_ratio_grid
        self.class_weight = class_weight
        self.scoring_method = scoring_method
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.feature_importance_ = None
        self.best_alpha_ = None
        self.best_l1_ratio_ = None

    def _get_model_params(self, alpha=None, l1_ratio=None, class_weight=None):
        """
        根据任务类型获取模型参数

        Args:
            alpha: 正则化强度
            l1_ratio: ElasticNet混合比例
            class_weight: 类别权重

        Returns:
            模型参数字典
        """
        # 使用传入的参数或默认值
        alpha = alpha or self.alpha
        l1_ratio = l1_ratio or self.l1_ratio
        class_weight = class_weight or self.class_weight

        # 通用参数
        base_params = {
            "penalty": self.penalty,
            "alpha": alpha,
            "random_state": self.random_state,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
            "learning_rate": self.learning_rate,
        }

        # 添加ElasticNet参数
        if self.penalty == "elasticnet":
            base_params["l1_ratio"] = l1_ratio

        # 任务特定参数
        if "classification" in self.prediction_type:
            # 分类任务参数
            classification_params = {
                "loss": "log_loss",
                "n_jobs": -1,  # 分类可以并行
            }

            # 处理类别权重
            if isinstance(class_weight, str) and class_weight not in ["balanced"]:
                # 如果是自定义字符串，在fit方法中处理，这里使用None
                classification_params["class_weight"] = None
            else:
                classification_params["class_weight"] = class_weight
            base_params.update(classification_params)

        else:
            # 回归任务参数
            regression_params = {
                "loss": "squared_error",
            }

            base_params.update(regression_params)

        return base_params

    def _create_model(self, alpha=None, l1_ratio=None, class_weight=None):
        """创建模型实例"""
        alpha = alpha or self.alpha
        l1_ratio = l1_ratio or self.l1_ratio

        model_params = self._get_model_params(alpha, l1_ratio, class_weight)

        if "classification" in self.prediction_type:
            model = SGDClassifier(**model_params)
        else:
            model = SGDRegressor(**model_params)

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
            # 只在预测时检查特征顺序，训练时不检查
            X = X[self.feature_names]

        # 特征标准化
        if self.normalize_features:
            if fit_scaler:
                self.scaler = StandardScaler()
                X_scaled = self.scaler.fit_transform(X)
            else:
                if self.scaler is None:
                    raise ValueError("标准化器未训练，请先调用fit()方法")
                X_scaled = self.scaler.transform(X)

            X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
            return X_scaled
        else:
            return X

    def _tune_hyperparameters(self, X, y, class_weight):
        """使用时间序列交叉验证调优超参数"""
        logger.info(f"开始超参数调优... 正则化类型: {self.penalty}")

        # 创建时间序列交叉验证器
        tscv = TimeSeriesSplit(n_splits=self.cv_folds)

        # 创建基础模型
        base_model = self._create_model(class_weight=class_weight)

        # 参数网格
        param_grid = {"alpha": self.alpha_grid}

        # 如果是ElasticNet，还需要调优l1_ratio
        if self.penalty == "elasticnet":
            param_grid["l1_ratio"] = self.l1_ratio_grid
        logger.info(f"参数网格: {param_grid}")

        if "classification" in self.prediction_type:
            # 根据指定的评分方法选择
            if self.scoring_method == "custom_minority":
                # 使用自定义少数类权重评分
                scorer = make_scorer(custom_minority_weighted_score)
            elif self.scoring_method == "custom_minority_f1":
                # 使用自定义少数类F1评分
                scorer = make_scorer(custom_minority_f1_score)
            elif self.scoring_method == "custom_signal":
                # 使用自定义交易信号评分
                scorer = make_scorer(custom_signal_focused_score)
            elif self.scoring_method == "custom_directional_precision":
                scorer = make_scorer(custom_directional_precision_score)
            elif self.scoring_method == "custom_weighted_directional_precision":
                scorer = make_scorer(custom_weighted_directional_precision_score)
            elif self.scoring_method == "custom_weighted_directional_accuracy":
                scorer = make_scorer(custom_weighted_directional_accuracy_score)
            else:
                # 使用标准评分方法
                scorer = self.scoring_method

        else:
            scorer = "neg_mean_squared_error"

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

        # 获取最佳参数
        self.best_alpha_ = grid_search.best_params_["alpha"]

        if self.penalty == "elasticnet":
            self.best_l1_ratio_ = grid_search.best_params_["l1_ratio"]
            logger.info(f"最佳l1_ratio参数: {self.best_l1_ratio_}")

        logger.info(f"最佳alpha参数: {self.best_alpha_}")
        return grid_search.best_estimator_

    def fit(self, X, y, eval_set=None, sample_weight=None):
        """训练LassoFinance模型"""
        is_classification = "classification" in self.prediction_type
        # 如果有评估集，将评估集与训练集合并
        # if eval_set is not None:
        #     X = pd.concat([X, eval_set[0][1]], axis=0)
        #     y = pd.concat([y, eval_set[0][1]], axis=0)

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

        # 对分类问题，调整标签 (-1,0,1) -> (0,1,2)
        if is_classification:
            # 获取标签的唯一值和范围
            unique_labels = np.unique(y)
            min_label = unique_labels.min()
            max_label = unique_labels.max()

            # 保存原始标签映射信息，用于预测时还原
            self.label_min_ = min_label
            self.label_max_ = max_label
            self.unique_labels_ = unique_labels

            # 将标签映射到从0开始的连续整数
            # 例如：[-2, -1, 0, 1, 2] -> [0, 1, 2, 3, 4]
            #      [0, 1] -> [0, 1]
            #      [-1, 1] -> [0, 1]
            y_mapped = y - min_label

            # 打印类别分布
            class_counts = np.bincount(y_mapped.astype(int))
            total_samples = len(y_mapped)
            class_distribution = {
                i + min_label: count for i, count in enumerate(class_counts)
            }
            logger.info(f"类别分布: {class_distribution}")

            # 计算类别比例
            class_ratios = {
                i + min_label: count / total_samples
                for i, count in enumerate(class_counts)
            }
            logger.info(f"类别比例: {class_ratios}")

            # 根据class_weight参数处理权重
            if self.class_weight == "computed":
                from sklearn.utils.class_weight import compute_class_weight

                classes = np.unique(y_mapped)
                class_weights = compute_class_weight(
                    "balanced", classes=classes, y=y_mapped
                )
                class_weight_dict = dict(zip(classes, class_weights))
                effective_class_weight = class_weight_dict

            # elif self.class_weight == "inverse_freq":
            #     # 使用逆频率作为权重
            #     # NOTE:逆频率和compute是一样的
            #     class_weights = total_samples / (len(class_counts) * class_counts)
            #     class_weight_dict = dict(zip(range(len(class_counts)), class_weights))
            #     effective_class_weight = class_weight_dict

            elif isinstance(self.class_weight, dict):
                # 用户自定义权重，需要映射到 (0,1,2)
                mapped_weights = {}
                for orig_class, weight in self.class_weight.items():
                    mapped_class = orig_class + 1  # -1->0, 0->1, 1->2
                    mapped_weights[mapped_class] = weight
                effective_class_weight = mapped_weights

            else:
                # "balanced" 或 None
                effective_class_weight = self.class_weight

        else:
            y_mapped = y.copy()
            effective_class_weight = None

        logger.info(f"类别权重: {effective_class_weight}")

        # 特征预处理
        # X_processed = self._prepare_features(X, fit_scaler=True)
        X_processed = X

        logger.info("开始训练LassoFinance模型...")

        # 超参数调优或使用默认参数
        if self.auto_tune:
            self.model = self._tune_hyperparameters(
                X_processed, y_mapped, class_weight=effective_class_weight
            )
        else:
            self.model = self._create_model(class_weight=effective_class_weight)
            # 训练模型
            if sample_weight is not None:
                self.model.fit(X_processed, y_mapped, sample_weight=sample_weight)
            else:
                self.model.fit(X_processed, y_mapped)

        # 计算特征重要性
        self._compute_feature_importance()

        logger.info("LassoFinance模型训练完成")
        return self

    def _compute_feature_importance(self):
        """计算特征重要性"""
        if self.model is None:
            return

        if "classification" in self.prediction_type:
            # 对于分类，使用系数的绝对值作为重要性
            if hasattr(self.model, "coef_"):
                # 多分类情况下，取所有类别系数绝对值的平均
                if len(self.model.coef_.shape) > 1:
                    importance = np.mean(np.abs(self.model.coef_), axis=0)
                else:
                    importance = np.abs(self.model.coef_)
            else:
                importance = np.zeros(len(self.feature_names))
        else:
            # 对于回归，直接使用系数的绝对值
            importance = np.abs(self.model.coef_)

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
        if "classification" in self.prediction_type:
            pred_class = self.model.predict(X_processed)
            pred = pred_class - len(config.min_returns)
        else:
            # 回归任务直接预测值
            pred = self.model.predict(X_processed)

        return pred

    def predict_proba(self, X):
        """
        预测类别概率（仅分类任务）

        Args:
            X: 特征数据

        Returns:
            类别概率
        """
        if "classification" not in self.prediction_type:
            raise ValueError("predict_proba()方法仅适用于分类任务")

        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 特征预处理
        X_processed = self._prepare_features(X, fit_scaler=False)

        # 预测概率
        probs = self.model.predict_proba(X_processed)

        return probs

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
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            mean_squared_error,
            r2_score,
        )

        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        is_classification = "classification" in self.prediction_type
        y_pred = self.predict(X)

        results = {}

        if is_classification:
            # 分类任务评估
            accuracy = accuracy_score(y, y_pred)
            report = classification_report(y, y_pred)
            conf_matrix = confusion_matrix(y, y_pred)

            results = {
                "accuracy": accuracy,
                "classification_report": report,
                "confusion_matrix": conf_matrix,
            }

            logger.info(f"测试集准确率: {accuracy:.6f}")
            logger.info(f"分类报告:\n{report}")
            logger.info(f"混淆矩阵:\n{conf_matrix}")
        else:
            # 回归任务评估
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            r2 = r2_score(y, y_pred)
            ic = np.corrcoef(y_pred, y)[0, 1] if len(y) > 1 else 0

            results = {
                "rmse": rmse,
                "r2": r2,
                "ic": ic,
            }

            logger.info(f"测试集RMSE: {rmse:.6f}")
            logger.info(f"测试集R²: {r2:.6f}")
            logger.info(f"测试集IC: {ic:.6f}")

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame({"actual": y, "predicted": y_pred})

        # 添加概率列(如果是分类任务)
        if is_classification:
            try:
                probs = self.predict_proba(X)
                test_predictions["prob_class_0"] = probs[:, 0]  # 对应原始标签-1
                test_predictions["prob_class_1"] = probs[:, 1]  # 对应原始标签0
                test_predictions["prob_class_2"] = probs[:, 2]  # 对应原始标签1
            except Exception as e:
                logger.warning(f"无法添加概率列: {e}")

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
            threshold: 交易信号阈值
            transaction_cost: 交易成本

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

        if "classification" in self.prediction_type:
            trading_results = evaluate_daily_classification_trading_strategy(
                prediction_df=pred_df,
                transaction_cost=transaction_cost,
                modeldir=modeldir,
            )
        elif self.prediction_type == "regression":
            trading_results = evaluate_daily_regression_trading_strategy(
                prediction_df=pred_df,
                transaction_cost=transaction_cost,
            )
        else:
            raise ValueError("不支持的预测类型")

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

        # 保存模型 - 使用joblib代替pickle
        model_path = os.path.join(model_dir, "linear_model.pkl")
        joblib.dump(self.model, model_path)

        # 保存标准化器 - 使用joblib代替pickle
        if self.scaler is not None:
            scaler_path = os.path.join(model_dir, "scaler.pkl")
            joblib.dump(self.scaler, scaler_path)

        # 保存模型元数据
        meta = {
            "prediction_type": self.prediction_type,
            "penalty": self.penalty,
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
            "best_alpha": self.best_alpha_,
            "best_l1_ratio": self.best_l1_ratio_,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
            "normalize_features": self.normalize_features,
            "auto_tune": self.auto_tune,
            "cv_folds": self.cv_folds,
            "class_weight": self.class_weight,
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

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
            prediction_type=meta["prediction_type"],
            penalty=meta.get("penalty", "l1"),  # 兼容旧版本
            alpha=meta["alpha"],
            l1_ratio=meta.get("l1_ratio", 0.5),  # 兼容旧版本
            max_iter=meta["max_iter"],
            tol=meta["tol"],
            fit_intercept=meta["fit_intercept"],
            normalize_features=meta["normalize_features"],
            auto_tune=meta["auto_tune"],
            cv_folds=meta["cv_folds"],
            class_weight=meta["class_weight"],
        )

        # 恢复特征名称和最佳参数
        model_instance.feature_names = meta["feature_names"]
        model_instance.best_alpha_ = meta.get("best_alpha")
        model_instance.best_l1_ratio_ = meta.get("best_l1_ratio")

        # 加载模型
        model_path = os.path.join(model_dir, "linear_model.pkl")
        if not os.path.exists(model_path):
            # 兼容旧版本文件名
            model_path = os.path.join(model_dir, "lasso_model.pkl")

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
                importance_path,
                index_col=0,
            ).iloc[:, 0]

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


def main():
    """主函数"""
    # 设置随机种子
    np.random.seed(42)

    # 导入所需模块
    import shutil
    from util.model_dataloader import FactorDataLoader

    # if self.scoring_method == "custom_minority":
    #     # 使用自定义少数类权重评分
    #     scorer = make_scorer(custom_minority_weighted_score)
    # elif self.scoring_method == "custom_minority_f1":
    #     # 使用自定义少数类F1评分
    #     scorer = make_scorer(custom_minority_f1_score)
    # elif self.scoring_method == "custom_signal":
    #     # 使用自定义交易信号评分
    #     scorer = make_scorer(custom_signal_focused_score)
    #     elif self.scoring_method == "directional_precision":
    #     scorer = make_scorer(custom_directional_precision_score)
    # elif self.scoring_method == "weighted_directional_precision":
    #     scorer = make_scorer(custom_weighted_directional_precision_score)
    # elif self.scoring_method == "weighted_directional_accuracy":
    # else:
    funcs = [
        "custom_signal_focused_score",
        "custom_directional_precision_score",
        "custom_weighted_directional_precision_score",
        "f1_macro",
        "balanced_accuracy",
        "accuracy",
        "roc_auc",
        "custom_minority_f1_score",
        "custom_minority_weighted_score",
    ]
    # 删除并重新创建目录
    if os.path.exists(config.modeldir):
        shutil.rmtree(config.modeldir)  # 递归删除目录及其所有内容
    os.makedirs(config.modeldir)
    for func in funcs:
        # if True:  # 只运行一次
        # 保存模型和结果
        modeldir = config.modeldir + f"/lasso_finance_{func}"
        os.makedirs(modeldir, exist_ok=True)
        # modeldir = config.modeldir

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

        prediction_type = "multi_classification"
        # 准备模型数据
        data = data_loader.prepare_model_data(
            factors_to_use=factors_to_use,
            target_symbol=config.target_symbol,
            prediction_type=prediction_type,
            generate_features=False,
            force_recache=False,
        )

        # 创建对应类型的模型
        if "classification" in prediction_type:
            model = LinearFinanceModel(
                penalty="elasticnet",  # 可选择 'l1', 'l2', 'elasticnet'
                alpha=0.02,  # 较小的正则化强度
                l1_ratio=0.7,  # ElasticNet中L1占比较高，倾向于特征选择
                auto_tune=False,  # 启用自动调参
                cv_folds=5,  # 交叉验证折数，用于自动调参时的模型评估
                alpha_grid=np.logspace(-4, -1, 30),
                l1_ratio_grid=[0.1, 0.5, 0.9],
                normalize_features=False,
                max_iter=1000,
                class_weight="computed",  # 自动计算类别权重
                # score_method=func,
                prediction_type=prediction_type,
                # learning_rate="",  # 自适应学习率
            )
        else:
            model = LinearFinanceModel(
                prediction_type=prediction_type,
                penalty="elasticnet",  # 可选择 'l1', 'l2', 'elasticnet'
                alpha=0.1,
                l1_ratio=0.7,  # 均衡L1和L2
                auto_tune=True,
                normalize_features=False,
            )

        # 获取模型训练所需数据
        X_all, y_all = data["X_all"], data["y_all"]
        X_test, y_test = data["test_data"]["X_test"], data["test_data"]["y_test"]
        logger.info(f"训练集大小: {X_all.shape}, 测试集大小: {X_test.shape}")
        logger.info(
            f"测试集起始时间: {data['test_data']['timestamp'].min()} 结束时间: {data['test_data']['timestamp'].max()}"
        )

        # 训练模型
        logger.info("开始训练LassoFinance模型...")
        model.fit(X_all, y_all)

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

        # 保存模型和结果
        model.save(model_dir=modeldir)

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
                model_name="lasso_finance",
            )

        # 保存模型配置和结果摘要
        model_summary = {
            "model_type": "LassoFinance",
            "prediction_type": prediction_type,
            "best_alpha": model.best_alpha_,
            "best_l1_ratio": (
                model.best_l1_ratio_ if hasattr(model, "best_l1_ratio_") else None
            ),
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

        # 根据预测类型添加不同的性能指标
        if "classification" in prediction_type:
            model_summary["performance"] = {
                "accuracy": float(evaluation_results["accuracy"]),
                "confusion_matrix": str(evaluation_results["confusion_matrix"]),
            }
        else:  # regression
            model_summary["performance"] = {
                "rmse": float(evaluation_results["rmse"]),
                "r2": float(evaluation_results["r2"]),
                "ic": float(evaluation_results["ic"]),
            }

        # 保存结果摘要
        with open(os.path.join(modeldir, "lasso_finance_summary.json"), "w") as f:
            # 使用自定义默认转换器处理NumPy类型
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

        logger.info("LassoFinance模型训练和评估完成!")

        # return model, evaluation_results, trading_results


if __name__ == "__main__":
    main()
