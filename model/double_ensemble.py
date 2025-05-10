#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Double Ensemble LightGBM模型
集成多个LGBM子模型，应用样本重加权(SR)和特征选择(FS)机制
"""

import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from tqdm import tqdm

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import (
    analyze_feature_importance,
    evaluate_trading_strategy,
    evaluate_classification_trading_strategy,
    evaluate_daily_classification_trading_strategy,
    plot_singnal,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/double_ensemble_training.log"),
        # logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


class DoubleEnsembleLGBM(BaseEstimator):
    """
    Double Ensemble LightGBM模型

    实现了一种基于多个LGBM模型的集成方法，包含两个关键机制：
    1. 样本重加权(SR): 根据样本的难易程度动态调整样本权重
    2. 特征选择(FS): 为每个子模型选择不同的特征子集
    """

    def __init__(
        self,
        prediction_type="classification",
        num_models=6,
        enable_sr=True,
        enable_fs=True,
        alpha1=1.0,
        alpha2=1.0,
        bins_sr=10,
        bins_fs=5,
        decay=1.0,
        sample_ratios=None,
        sub_weights=None,
        epochs=100,
        early_stopping_rounds=50,
        random_state=42,
        n_estimators=500,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=6,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        verbose=1,
        **kwargs,
    ):
        """
        初始化Double Ensemble LightGBM模型

        Args:
            prediction_type: 预测类型，'classification'或'regression'
            num_models: 子模型数量
            enable_sr: 是否启用样本重加权机制
            enable_fs: 是否启用特征选择机制
            alpha1: 样本重加权中loss_values_norm的权重
            alpha2: 样本重加权中loss_curve比值的权重
            bins_sr: 样本重加权中的分箱数量
            bins_fs: 特征选择中的分箱数量
            decay: 样本权重衰减因子
            sample_ratios: 特征选择中各箱的采样比例
            sub_weights: 子模型的权重
            epochs: 训练轮数
            early_stopping_rounds: 早停轮数
            random_state: 随机数种子
            n_estimators: 树的数量
            learning_rate: 学习率
            num_leaves: 叶子数量
            max_depth: 树的最大深度
            min_child_samples: 叶节点最小样本数
            subsample: 样本采样比例
            colsample_bytree: 特征采样比例
            reg_alpha: L1正则化
            reg_lambda: L2正则化
            verbose: 详细输出频率
        """
        self.prediction_type = prediction_type
        self.num_models = num_models
        self.enable_sr = enable_sr
        self.enable_fs = enable_fs
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.bins_sr = bins_sr
        self.bins_fs = bins_fs
        self.decay = decay

        # 默认的样本比例和子模型权重
        if sample_ratios is None:
            self.sample_ratios = [0.8, 0.7, 0.6, 0.5, 0.4]
        else:
            self.sample_ratios = sample_ratios

        if sub_weights is None:
            self.sub_weights = [1] * num_models
        else:
            self.sub_weights = sub_weights

        # 检查参数有效性
        if len(self.sample_ratios) != bins_fs:
            raise ValueError(
                f"sample_ratios的长度({len(self.sample_ratios)})必须等于bins_fs({bins_fs})"
            )

        if len(self.sub_weights) != num_models:
            raise ValueError(
                f"sub_weights的长度({len(self.sub_weights)})必须等于num_models({num_models})"
            )

        # LightGBM相关参数
        self.epochs = epochs
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.verbose = verbose

        # 其他关键参数
        self.kwargs = kwargs

        # 模型相关属性
        self.ensemble = []  # 保存所有子模型
        self.sub_features = []  # 每个子模型使用的特征
        self.feature_names = None
        self.best_params = None
        self.feature_importance_ = None

    def fit(self, X, y, sample_weight=None, eval_set=None, categorical_feature=None):
        """
        训练Double Ensemble模型

        Args:
            X: 特征数据
            y: 目标变量
            sample_weight: 样本权重
            eval_set: 评估集
            categorical_feature: 类别特征

        Returns:
            self: 训练好的模型实例
        """
        is_classification = self.prediction_type == "classification"

        # 保存特征名称
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        else:
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
            X = pd.DataFrame(X, columns=self.feature_names)

        # 确保y是pandas Series
        if not isinstance(y, pd.Series):
            if len(y.shape) > 1 and y.shape[1] == 1:
                y = y.flatten()
            y = pd.Series(y, index=X.index)

        # 初始化样本权重
        N, F = X.shape
        if sample_weight is None:
            weights = pd.Series(np.ones(N, dtype=float), index=X.index)
        else:
            weights = pd.Series(sample_weight, index=X.index)

        # 对分类问题，调整标签 (-1,0,1) -> (0,1,2)
        if is_classification:
            y_mapped = y + 1
        else:
            y_mapped = y.copy()

        # 初始化特征和预测结果
        features = pd.Index(self.feature_names)
        pred_sub = pd.DataFrame(
            np.zeros((N, self.num_models), dtype=float), index=X.index
        )

        # 为LGBM设置基础参数
        params = self._get_lgbm_params()

        logger.info(f"开始训练Double Ensemble模型，共{self.num_models}个子模型...")

        # 训练子模型
        for k in range(self.num_models):
            self.sub_features.append(features)
            logger.info(f"训练子模型: ({k+1}/{self.num_models})")

            # 准备当前子模型的数据
            X_sub = X[features]

            # 创建LightGBM数据集
            if eval_set is not None:
                X_val, y_val = eval_set[0]
                if is_classification:
                    y_val_mapped = y_val + 1
                else:
                    y_val_mapped = y_val

                # 过滤评估集中的特征
                if isinstance(X_val, pd.DataFrame):
                    X_val = X_val[features]
                else:
                    # 如果是numpy数组，则假设列顺序与训练集相同
                    X_val = pd.DataFrame(X_val, columns=self.feature_names)[features]

            # 训练当前子模型
            model_k = self._train_submodel(
                X_sub,
                y_mapped,
                weights=weights,
                eval_set=[(X_val, y_val_mapped)] if eval_set is not None else None,
                params=params,
            )

            self.ensemble.append(model_k)

            # 最后一个子模型不需要进行样本重加权和特征选择
            if k + 1 == self.num_models:
                break

            # 获取损失曲线和损失值
            logger.info("计算损失曲线和损失值...")
            loss_curve = self._retrieve_loss_curve(model_k, X_sub, y)
            pred_k = self._predict_submodel(model_k, X_sub)
            pred_sub.iloc[:, k] = pred_k

            # 计算集成模型的预测
            pred_ensemble = (
                pred_sub.iloc[:, : k + 1] * self.sub_weights[0 : k + 1]
            ).sum(axis=1) / np.sum(self.sub_weights[0 : k + 1])

            # 计算损失值
            loss_values = pd.Series(
                self._get_loss(y.values, pred_ensemble.values), index=X.index
            )

            # 样本重加权
            if self.enable_sr:
                logger.info("执行样本重加权...")
                weights = self._sample_reweight(loss_curve, loss_values, k + 1)

            # 特征选择
            if self.enable_fs:
                logger.info("执行特征选择...")
                features = self._feature_selection(X, y, loss_values)

        # 计算集成特征重要性
        self._calculate_feature_importance()

        return self

    @staticmethod
    def focal_loss_lgbm(y_pred, dtrain, gamma=2.0, alpha=0.25):
        """针对不平衡分类的Focal Loss实现"""
        from scipy import special

        # 从Dataset对象中获取标签
        y_true = dtrain.get_label().astype(int) + 1  # 转换为[0,1,2]

        # 转换预测结果为概率
        y_pred = y_pred.reshape(-1, 3)
        softmax_preds = special.softmax(y_pred, axis=1)

        # 创建one-hot编码
        y_true_one_hot = np.zeros_like(softmax_preds)
        for i in range(len(y_true)):
            y_true_one_hot[i, int(y_true[i])] = 1  # 确保是整数索引

        # 计算focal loss
        pt = np.sum(y_true_one_hot * softmax_preds, axis=1)
        focal_weights = alpha * np.power(1 - pt, gamma)

        # 计算梯度和Hessian矩阵
        grad = softmax_preds - y_true_one_hot
        grad = grad * focal_weights[:, np.newaxis]
        hess = softmax_preds * (1 - softmax_preds)
        hess = hess * focal_weights[:, np.newaxis]

        return grad.flatten(), hess.flatten()

    def _get_lgbm_params(self):
        """获取LightGBM模型参数"""
        is_classification = self.prediction_type == "classification"

        # 基础参数
        params = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }

        # 根据任务类型添加参数
        if is_classification:
            params.update(
                {
                    "objective": "multiclass",
                    "num_class": 3,  # 对应 -1, 0, 1
                    "metric": "multi_logloss",
                    "is_unbalance": True,  # 不平衡数据集
                    # 在数据本身就比较均衡的情况下,用不用都没有区别
                }
            )
        else:
            params.update({"objective": "regression", "metric": "rmse"})

        # params = {
        #     "n_estimators": 930,
        #     "learning_rate": 0.025520289667115094,
        #     "num_leaves": 93,
        #     "max_depth": 5,
        #     "min_child_samples": 11,
        #     "subsample": 0.6051262592479538,
        #     "colsample_bytree": 0.5133483542946937,
        #     "reg_alpha": 0.45187226880287523,
        #     "reg_lambda": 0.03197409825748912,
        #     "objective": "multiclass",
        #     "num_class": 3,
        #     "metric": "multi_logloss",
        #     "boosting_type": "gbdt",
        #     "random_state": 42,
        # }

        # 添加自定义参数
        params.update(self.kwargs)

        return params

    def _train_submodel(self, X, y, weights=None, eval_set=None, params=None):
        """训练一个子模型"""
        # 获取原始参数
        params = params.copy() if params else self._get_lgbm_params()

        # 为分类任务处理类别不平衡
        if self.prediction_type == "classification":
            # 计算每个类别的权重(类别计数的倒数)
            classes, counts = np.unique(y, return_counts=True)
            # max_count = np.max(counts)
            # class_weights = {
            #     cls: max_count / count for cls, count in zip(classes, counts)
            # }

            # # 将类别标签+1(将-1,0,1映射为0,1,2)
            # class_weights_adj = {k + 1: v for k, v in class_weights.items()}

            # # 构造LightGBM格式的类别权重字符串
            # weight_str = ",".join(
            #     [f"{int(k)}:{v}" for k, v in class_weights_adj.items()]
            # )
            # params["class_weight"] = weight_str

            # logger.info(f"使用类别权重: {class_weights}")

        # 设置训练数据
        if weights is not None:
            # 如果提供了样本权重，使用样本权重来处理不平衡
            dtrain = lgb.Dataset(X, label=y, weight=weights)
        else:
            dtrain = lgb.Dataset(X, label=y)

        # 设置验证数据
        valid_sets = []
        valid_names = []
        if eval_set is not None:
            X_val, y_val = eval_set[0]
            dvalid = lgb.Dataset(X_val, label=y_val, reference=dtrain)
            valid_sets = [dtrain, dvalid]
            valid_names = ["train", "valid"]
        else:
            valid_sets = [dtrain]
            valid_names = ["train"]

        # 设置回调
        callbacks = []
        if self.early_stopping_rounds:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds))
        callbacks.append(lgb.log_evaluation(20))

        logger.info(f"{params}")
        # param = {
        #     "n_estimators": 500,
        #     "learning_rate": 0.1,
        #     "num_leaves": 31,
        #     "max_depth": 6,
        #     "min_child_samples": 20,
        #     "subsample": 0.8,
        #     "colsample_bytree": 0.8,
        #     "reg_alpha": 0.1,
        #     "reg_lambda": 0.1,
        #     "random_state": 42,
        #     "verbose": -1,
        #     "objective": "multiclass",
        #     "num_class": 3,
        #     "metric": "multi_logloss",
        #     "is_unbalance": True,
        # }
        # 训练模型
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=self.epochs,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        return model

    def _predict_submodel(self, model, X):
        """使用单个子模型进行预测

        Args:
            model: 子模型
            X: 特征数据

        Returns:
            预测结果
        """
        raw_pred = model.predict(X)

        # 检查是否为分类问题并且返回了多类别概率
        if (
            self.prediction_type == "classification"
            and isinstance(raw_pred, np.ndarray)
            and len(raw_pred.shape) > 1
        ):
            # 多分类情况下，我们可以选择：
            # 1. 返回最可能类别的索引 (argmax)
            # 2. 返回特定类别的概率 (例如正类)

            # 方法1: 返回最可能的类别，减1转换回原始标签(-1, 0, 1)
            # pred = np.argmax(raw_pred, axis=1) - 1

            # 方法2: 返回正类(类别2，对应原始标签1)的概率
            # 这通常更有用，因为提供了连续值而非离散值
            pred = raw_pred[:, 2]  # 使用第3列，对应原始标签1的概率

            # 或者方法3: 返回加权得分 (正类概率 - 负类概率)
            # pred = raw_pred[:, 2] - raw_pred[:, 0]
        else:
            # 回归问题或单一输出
            pred = raw_pred

        return pd.Series(pred, index=X.index)

    def _retrieve_loss_curve(self, model, X, y):
        """获取模型训练过程的损失曲线

        Args:
            model: 训练好的子模型
            X: 特征数据
            y: 目标变量

        Returns:
            损失曲线DataFrame，行为样本，列为迭代次数
        """
        num_trees = model.num_trees()
        N = X.shape[0]

        # 创建损失曲线DataFrame
        loss_curve = pd.DataFrame(np.zeros((N, num_trees)), index=X.index)

        # 判断是否为分类问题
        is_classification = self.prediction_type == "classification"

        # 初始化预测结果
        if is_classification:
            # 分类问题初始化三个类别的概率数组
            pred_tree = np.zeros((N, 3), dtype=float)
        else:
            # 回归问题初始化一维数组
            pred_tree = np.zeros(N, dtype=float)

        # 逐树计算预测和损失
        for i_tree in range(num_trees):
            # 获取当前树的预测结果
            tree_pred = model.predict(X, start_iteration=i_tree, num_iteration=1)

            # 累加当前树的预测
            if is_classification:
                # 分类问题，tree_pred形状为[N, 3]
                pred_tree += tree_pred

                # 计算分类损失 - 可以使用最可能类别与真实标签比较
                # 将预测概率转换为类别(-1, 0, 1)
                pred_class = np.argmax(pred_tree, axis=1) - 1

                # 计算分类错误
                loss_curve.iloc[:, i_tree] = (pred_class != y.values).astype(float)
            else:
                # 回归问题，直接累加一维预测
                pred_tree += tree_pred
                # 计算均方误差
                loss_curve.iloc[:, i_tree] = (y.values - pred_tree) ** 2

        return loss_curve

    def _get_loss(self, y_true, y_pred):
        """计算三分类损失函数

        Args:
            y_true: 真实标签 (-1, 0, 1)
            y_pred: 预测结果，可能是概率分布或类别预测

        Returns:
            损失值数组
        """
        if self.prediction_type == "regression":
            # 回归问题使用MSE
            return (y_true - y_pred) ** 2
        else:
            # 检查预测输出格式
            if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
                # 如果是概率输出 [p(-1), p(0), p(1)]

                # 将y_true转换为one-hot索引 (-1 -> 0, 0 -> 1, 1 -> 2)
                y_true_idx = (y_true + 1).astype(int)

                # 获取真实类别的预测概率
                true_class_probs = np.array(
                    [y_pred[i, idx] for i, idx in enumerate(y_true_idx)]
                )

                # 计算交叉熵损失
                eps = 1e-15  # 避免log(0)
                true_class_probs = np.clip(true_class_probs, eps, 1 - eps)
                log_loss = -np.log(true_class_probs)

                # 计算类别权重
                class_weight = {-1: 2.0, 0: 1.0, 1: 2.0}
                weights = np.array([class_weight.get(int(y), 1.0) for y in y_true])

                # 应用类别权重
                weighted_loss = log_loss * weights

                # 特别处理方向性错误
                # 找出预测概率最高的类别
                pred_class = np.argmax(y_pred, axis=1) - 1  # 转回 -1, 0, 1

                # 方向完全错误：真实是上涨但预测下跌，或真实下跌但预测上涨
                direction_error = (
                    (y_true * pred_class < 0)
                    & (np.abs(y_true) == 1)
                    & (np.abs(pred_class) == 1)
                )
                weighted_loss[direction_error] *= 2.0  # 增加惩罚

                return weighted_loss
            else:
                # 如果是直接类别预测

                # 基础平方损失
                base_loss = (y_true - y_pred) ** 2

                # 类别权重
                class_weight = {-1: 2.0, 0: 1.0, 1: 2.0}
                weights = np.array([class_weight.get(int(y), 1.0) for y in y_true])

                # 方向完全错误惩罚
                # 预测和真实值符号相反，且两者都不为0
                direction_error = (
                    (y_true * y_pred < 0)
                    & (np.abs(y_true) == 1)
                    & (np.abs(y_pred) == 1)
                )

                # 应用权重和惩罚
                final_loss = base_loss * weights
                final_loss[direction_error] *= 2.0

                return final_loss

    def _sample_reweight(self, loss_curve, loss_values, k_th):
        """样本重加权机制

        根据样本的学习难度和当前预测错误调整样本权重

        Args:
            loss_curve: 损失曲线，shape为NxT
            loss_values: 当前集成模型的损失，shape为N
            k_th: 当前子模型的索引，从1开始

        Returns:
            更新后的样本权重
        """
        # 对损失曲线和损失值进行排名归一化
        loss_curve_norm = loss_curve.rank(axis=0, pct=True)
        loss_values_norm = (-loss_values).rank(pct=True)

        # 计算loss_curve的起始和结束部分
        N, T = loss_curve.shape
        part = max(int(T * 0.1), 1)
        l_start = loss_curve_norm.iloc[:, :part].mean(axis=1)
        l_end = loss_curve_norm.iloc[:, -part:].mean(axis=1)

        # 计算每个样本的h值
        h1 = loss_values_norm
        h2 = (l_end / l_start).rank(pct=True)
        h = pd.DataFrame(
            {"h_value": self.alpha1 * h1 + self.alpha2 * h2}, index=loss_values.index
        )

        # 根据h值分箱并计算权重
        h["bins"] = pd.cut(h["h_value"], self.bins_sr)
        h_avg = h.groupby("bins", observed=False)["h_value"].mean()

        # 计算新的样本权重
        weights = pd.Series(np.zeros(N, dtype=float), index=loss_values.index)
        for b in h_avg.index:
            weights[h["bins"] == b] = 1.0 / (self.decay**k_th * h_avg[b] + 0.1)

        return weights

    def _feature_selection(self, X, y, loss_values):
        """特征选择机制

        根据特征对集成性能的影响选择下一个子模型的特征子集

        Args:
            X: 特征数据
            y: 目标变量
            loss_values: 当前集成模型的损失

        Returns:
            选择的特征子集（pandas.Index）
        """
        features = X.columns
        N, F = X.shape

        # 创建g值DataFrame
        g = pd.DataFrame({"g_value": np.zeros(F, dtype=float)}, index=features)
        M = len(self.ensemble)

        # 对每个特征进行置换并计算g值
        logger.info("计算特征重要性g值...")
        for i_f, feat in enumerate(tqdm(features)):
            # 创建临时特征矩阵，置换当前特征
            X_tmp = X.copy()
            X_tmp[feat] = np.random.permutation(X_tmp[feat].values)
            if len(self.ensemble) > 0:
                # 获取最后一个模型的索引
                last_model_idx = len(self.ensemble) - 1

                # 使用最后一个模型进行预测
                last_submodel = self.ensemble[last_model_idx]
                last_sub_feat = self.sub_features[last_model_idx]

                # 直接使用最后一个模型的预测结果
                pred = self._predict_submodel(last_submodel, X_tmp[last_sub_feat])
            else:
                # 如果没有模型，返回零预测
                pred = pd.Series(np.zeros(N), index=X.index)
            # last_model_idx = len(self.ensemble) - 1

            # # 使用最后一个模型进行预测
            # last_submodel = self.ensemble[last_model_idx]
            # last_sub_feat = self.sub_features[last_model_idx]

            # # 直接使用最后一个模型的预测结果
            # pred = self._predict_submodel(last_submodel, X_tmp[last_sub_feat])
            # # 使用所有现有子模型进行预测
            # pred = pd.Series(np.zeros(N), index=X.index)
            # for i_s, submodel in enumerate(self.ensemble):
            #     sub_feat = self.sub_features[i_s]
            #     pred_s = self._predict_submodel(submodel, X_tmp[sub_feat])
            #     pred += pred_s * self.sub_weights[i_s]

            # # 归一化预测
            # pred = pred / np.sum(self.sub_weights[:M])

            # 计算置换后的损失
            loss_feat = self._get_loss(y.values, pred.values)

            # 计算g值：损失变化的标准化幅度
            loss_diff = loss_feat - loss_values.values
            g.loc[feat, "g_value"] = np.mean(loss_diff) / (np.std(loss_diff) + 1e-7)

        # 处理可能的NaN值
        g["g_value"] = g["g_value"].replace(np.nan, 0)

        # 将特征按g值分箱
        g["bins"] = pd.cut(g["g_value"], self.bins_fs)

        # 从每个箱中抽样特征
        res_feat = []
        sorted_bins = sorted(g["bins"].unique(), reverse=True)

        for i_b, b in enumerate(sorted_bins):
            if i_b >= len(self.sample_ratios):
                continue

            b_feat = features[g["bins"] == b]
            if len(b_feat) > 0:
                # 计算从当前箱中选择的特征数量
                num_feat = int(np.ceil(self.sample_ratios[i_b] * len(b_feat)))
                # 随机抽样特征
                selected = np.random.choice(
                    b_feat, size=min(num_feat, len(b_feat)), replace=False
                )
                res_feat.extend(selected.tolist())

        # 确保选择了足够的特征
        if len(res_feat) < 10:  # 最少选10个特征
            remaining = [f for f in features if f not in res_feat]
            if remaining:
                add_count = min(10 - len(res_feat), len(remaining))
                res_feat.extend(
                    np.random.choice(remaining, size=add_count, replace=False)
                )

        return pd.Index(set(res_feat))

    def _calculate_feature_importance(self):
        """计算整个集成的特征重要性"""
        if not self.ensemble:
            return

        # 从每个子模型获取特征重要性
        importances = []
        for i, model in enumerate(self.ensemble):
            # 获取当前模型使用的特征
            sub_features = self.sub_features[i]

            # 获取特征重要性
            importance = model.feature_importance(importance_type="gain")

            # 创建特征重要性Series
            imp_series = (
                pd.Series(importance, index=sub_features, name=f"model_{i}")
                * self.sub_weights[i]
            )

            importances.append(imp_series)

        # 合并所有模型的特征重要性
        if importances:
            combined = pd.concat(importances, axis=1).fillna(0)
            self.feature_importance_ = combined.sum(axis=1)
        else:
            self.feature_importance_ = pd.Series(dtype=float)

    def predict(self, X):
        """使用集成模型进行预测

        Args:
            X: 特征数据

        Returns:
            预测结果
        """
        if not self.ensemble:
            raise ValueError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 使用所有子模型进行预测
        preds = []
        for i, model in enumerate(self.ensemble):
            # 获取当前模型使用的特征
            features = self.sub_features[i]

            # 提取相关特征
            X_sub = X[features]

            # 预测
            if self.prediction_type == "classification":
                # 对于分类，获取类别概率并选择最可能的类别
                raw_probs = model.predict(X_sub)

                # 如果返回的是原始概率数组(样本数×类别数)
                if len(raw_probs.shape) > 1 and raw_probs.shape[1] > 1:
                    pred_class = np.argmax(raw_probs, axis=1)
                    # 映射回原始值(-1, 0, 1)
                    pred = pred_class - 1
                else:
                    # 直接映射回原始值
                    pred = raw_probs - 1
            else:
                # 回归任务直接预测值
                pred = model.predict(X_sub)

            preds.append(pred * self.sub_weights[i])

        # 组合所有预测
        ensemble_pred = np.sum(preds, axis=0) / np.sum(self.sub_weights)

        # 对于分类问题，将预测四舍五入到最近的类别
        if self.prediction_type == "classification":
            # 将值限制在[-1, 0, 1]范围内
            ensemble_pred = np.clip(np.round(ensemble_pred), -1, 1).astype(int)

        return ensemble_pred

    def predict_proba(self, X):
        """预测类别概率（仅分类任务）

        Args:
            X: 特征数据

        Returns:
            类别概率
        """
        if self.prediction_type != "classification":
            raise ValueError("predict_proba()方法仅适用于分类任务")

        if not self.ensemble:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 使用所有子模型预测概率
        probs = []
        for i, model in enumerate(self.ensemble):
            # 获取当前模型使用的特征
            features = self.sub_features[i]

            # 提取相关特征
            X_sub = X[features]

            # 预测概率
            prob = model.predict(X_sub) * self.sub_weights[i]

            # 如果返回的不是概率矩阵，则转换
            if len(prob.shape) == 1 or prob.shape[1] == 1:
                # 假设这是一个分类器只返回正类的概率
                # 将其转换为完整的概率矩阵
                raise ValueError("子模型没有返回完整的概率矩阵")

            probs.append(prob)

        # 组合所有预测概率
        ensemble_probs = np.sum(probs, axis=0) / np.sum(self.sub_weights)

        # 确保概率合法(非负且和为1)
        ensemble_probs = np.maximum(ensemble_probs, 0)  # 确保非负
        ensemble_probs = ensemble_probs / np.sum(
            ensemble_probs, axis=1, keepdims=True
        )  # 归一化

        return ensemble_probs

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

        if not self.ensemble:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        is_classification = self.prediction_type == "classification"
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
        threshold=0.0005,
        transaction_cost=0.0005,
    ):
        """
        评估交易策略性能

        Args:
            pred_df: 预测结果DataFrame
            actual_returns: 实际收益率
            actual_close: 实际收盘价
            timestamp: 时间戳
            threshold: 交易信号阈值
            transaction_cost: 交易成本

        Returns:
            交易评估结果
        """
        if not self.ensemble:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保预测数据框包含必要的列
        if actual_return is not None and "actual_return" not in pred_df:
            pred_df["actual_return"] = actual_return
        if actual_close is not None and "actual_close" not in pred_df:
            pred_df["actual_close"] = actual_close
        if timestamp is not None and "timestamp" not in pred_df:
            pred_df["timestamp"] = timestamp

        # 根据预测类型选择评估方法
        if self.prediction_type == "classification":
            # trading_results = evaluate_classification_trading_strategy(
            #     prediction_df=pred_df,
            #     transaction_cost=transaction_cost,
            # )
            trading_results = evaluate_daily_classification_trading_strategy(
                prediction_df=pred_df,
                transaction_cost=transaction_cost,
            )
        else:
            trading_results = evaluate_trading_strategy(
                prediction_df=pred_df,
                threshold=threshold,
                transaction_cost=transaction_cost,
                prediction_type=self.prediction_type,
            )

        # 绘制信号图
        try:
            plot_singnal(prediction_df=pred_df)
        except Exception as e:
            logger.warning(f"绘制信号图失败: {e}")

        return trading_results

    def save(self, model_dir):
        """
        保存模型及相关信息

        Args:
            model_dir: 模型保存目录
        """
        if not self.ensemble:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        os.makedirs(model_dir, exist_ok=True)

        # 保存子模型
        sub_model_dir = os.path.join(model_dir, "sub_models")
        os.makedirs(sub_model_dir, exist_ok=True)

        for i, model in enumerate(self.ensemble):
            model_path = os.path.join(sub_model_dir, f"sub_model_{i}.txt")
            model.save_model(model_path)

        # 保存特征子集
        with open(os.path.join(model_dir, "sub_features.json"), "w") as f:
            # 将特征子集(pandas.Index)转换为列表再保存
            sub_features_list = [list(features) for features in self.sub_features]
            json.dump(sub_features_list, f)

        # 保存模型元数据
        meta = {
            "prediction_type": self.prediction_type,
            "num_models": self.num_models,
            "enable_sr": self.enable_sr,
            "enable_fs": self.enable_fs,
            "alpha1": self.alpha1,
            "alpha2": self.alpha2,
            "bins_sr": self.bins_sr,
            "bins_fs": self.bins_fs,
            "decay": self.decay,
            "sample_ratios": self.sample_ratios,
            "sub_weights": self.sub_weights,
            "epochs": self.epochs,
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
            num_models=meta["num_models"],
            enable_sr=meta["enable_sr"],
            enable_fs=meta["enable_fs"],
            alpha1=meta["alpha1"],
            alpha2=meta["alpha2"],
            bins_sr=meta["bins_sr"],
            bins_fs=meta["bins_fs"],
            decay=meta["decay"],
            sample_ratios=meta["sample_ratios"],
            sub_weights=meta["sub_weights"],
            epochs=meta["epochs"],
        )

        # 恢复特征名称
        model_instance.feature_names = meta["feature_names"]

        # 加载特征子集
        with open(os.path.join(model_dir, "sub_features.json"), "r") as f:
            sub_features_list = json.load(f)
            model_instance.sub_features = [
                pd.Index(features) for features in sub_features_list
            ]

        # 加载子模型
        sub_model_dir = os.path.join(model_dir, "sub_models")
        for i in range(meta["num_models"]):
            model_path = os.path.join(sub_model_dir, f"sub_model_{i}.txt")
            if os.path.exists(model_path):
                model = lgb.Booster(model_file=model_path)
                model_instance.ensemble.append(model)

        # 加载特征重要性
        importance_path = os.path.join(model_dir, "feature_importance.csv")
        if os.path.exists(importance_path):
            model_instance.feature_importance_ = pd.read_csv(
                importance_path,
                index_col=0,
            )

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


class DoubleEnsembleRegressor(DoubleEnsembleLGBM, RegressorMixin):
    """Double Ensemble回归模型"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "regression"
        super().__init__(**kwargs)


class DoubleEnsembleClassifier(DoubleEnsembleLGBM, ClassifierMixin):
    """Double Ensemble分类模型"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "classification"
        super().__init__(**kwargs)


def main():
    """主函数"""
    # 设置随机种子
    np.random.seed(42)

    # 导入所需模块
    from util.model_dataloader import FactorDataLoader

    # 加载数据
    data_loader = FactorDataLoader(
        # start_date=config.train_start_date,
        # end_date=config.train_end_date,
        start_month=config.train_start_month,
        end_month=config.train_end_month,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    # 读取filtered_features.csv获取有效因子
    try:
        features_file = config.gen_normalized_features_file_path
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

    # 设置预测类型和阈值
    prediction_type = "classification"  # 或 "regression"
    classification_threshold = config.min_return  # 分类阈值
    classification_tolerance = config.max_loss

    # 准备模型数据
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        classification_threshold=classification_threshold,
        classification_tolerance=classification_tolerance,
        # generate_features=True,
        force_recache=True,
    )

    param = {
        "n_estimators": 500,
        "learning_rate": 0.1,
        "num_leaves": 50,
        # "num_leaves": 31,
        # "max_depth": 6,
        "max_depth": 8,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 42,
        "verbose": 1,
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "is_unbalance": True,
    }
    # 创建对应类型的模型
    if prediction_type == "classification":
        model = DoubleEnsembleClassifier(
            num_models=1,
            enable_sr=True,
            enable_fs=False,
            early_stopping_rounds=50,
            # n_estimators=600,
            # learning_rate=0.1,
            # num_leaves=100,
            max_depth=8,
            num_leaves=50,
            # max_depth=6,
            # min_child_samples=31,
            # subsample=0.7,
            # colsample_bytree=0.7,
            # reg_alpha=0.2,
            # reg_lambda=0.1,
            # alpha1=1.0,
            # alpha2=1.0,
            # bins_sr=10,
            # bins_fs=5,
            # decay=1.0,
            # sample_ratios=None,
            # sub_weights=None,
            # epochs=100,
            # early_stopping_rounds=50,
            # random_state=42,
            # n_estimators=500,
            # learning_rate=0.1,
            # num_leaves=31,
            # max_depth=6,
            # min_child_samples=20,
            # subsample=0.8,
            # colsample_bytree=0.8,
            # reg_alpha=0.1,
            # reg_lambda=0.2,
            # n_estimators=400,
            # learning_rate=0.03,
            # num_leaves=31,
            # max_depth=-1,
            # random_state=42,
            # min_child_samples=50,
            # subsample=0.5,
            # colsample_bytree=0.7,
            # reg_alpha=0.3,
            # reg_lambda=1,
            # epochs=100,
            # early_stopping_rounds=30,
            # verbose=1,
            # sample_ratios=[0.1, 0.2, 0.3, 0.4, 0.5],
        )

    # 获取模型训练所需数据
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # 训练模型
    logger.info("开始训练Double Ensemble模型...")
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

    # 评估模型
    evaluation_results = model.evaluate(
        X_test,
        y_test,
        actual_return=data["actual_return"],
        actual_close=data["actual_close"],
        timestamp=data["timestamp"],
    )

    # 评估交易策略
    trading_results = model.evaluate_trading(
        pred_df=evaluation_results["test_predictions"],
        threshold=0.0005,
        transaction_cost=0.0005,
    )

    modeldir = config.modeldir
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
            model_name="double_ensemble",
        )

    # 保存模型配置和结果摘要
    model_summary = {
        "model_type": "DoubleEnsemble",
        "prediction_type": prediction_type,
        "num_models": model.num_models,
        "enable_sr": model.enable_sr,
        "enable_fs": model.enable_fs,
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 根据预测类型添加不同的性能指标
    if prediction_type == "classification":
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
    with open(os.path.join(modeldir, "double_ensemble_summary.json"), "w") as f:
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

    logger.info("Double Ensemble模型训练和评估完成!")

    return model, evaluation_results, trading_results


if __name__ == "__main__":
    main()
