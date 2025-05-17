#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MetaLabelingModel - 基于元标签技术的金融预测模型
结合LGBM基础模型和XGBoost校验模型，提高交易信号质量
"""

import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import json
import logging
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from lgbm import LGBMFinanceModel, LGBMFinanceClassifier
from metaxgb import XGBMetaClassifier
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
        logging.FileHandler(f"{config.logdir}/meta_labeling_training.log"),
    ],
)
logger = logging.getLogger(__name__)


class MetaLabelingModel(BaseEstimator):
    """
    元标签预测模型

    结合LGBM基础模型和XGBoost校验模型的集成学习方法，
    先使用LGBM生成交易信号，再用XGBoost判断信号可靠性
    """

    def __init__(
        self,
        primary_model_params=None,
        meta_model_params=None,
        meta_threshold=0.5,
        meta_training_method="side_specific",  # side_specific, binary, prob_diff
        verbose=1,
    ):
        """
        初始化元标签模型

        Args:
            primary_model_params: 基础模型(LGBM)的参数
            meta_model_params: 元模型(XGBoost)的参数
            meta_threshold: 元模型预测概率阈值，高于此值的信号被认为是可靠的
            meta_training_method: 元模型训练方式
                                'side_specific': 针对每个方向(做多/做空)分别训练元模型
                                'binary': 二分类模式，正确预测为1，错误预测为0
                                'prob_diff': 使用原始预测概率与实际标签之间的差异
            verbose: 详细输出级别
        """
        self.primary_model_params = primary_model_params or {}
        self.meta_model_params = meta_model_params or {}
        self.meta_threshold = meta_threshold
        self.meta_training_method = meta_training_method
        self.verbose = verbose

        # 初始化模型
        self.primary_model = None
        self.meta_model_long = None  # 做多方向的元模型
        self.meta_model_short = None  # 做空方向的元模型
        self.meta_model = None  # 通用元模型(二分类或prob_diff方法时使用)

        # 特征相关
        self.feature_names = None
        self.meta_feature_names = None
        self.feature_importance_ = None

        # 模型状态
        self.is_fitted = False

    def _create_primary_model(self):
        """创建基础模型(LGBM)"""
        # 创建三分类LGBM分类器
        return LGBMFinanceClassifier(**self.primary_model_params)

    def _create_meta_model(self):
        """创建元模型(XGBoost)"""
        meta_params = self.meta_model_params.copy()
        return XGBMetaClassifier(**meta_params)

    def _generate_meta_features(self, X, primary_preds, primary_probs=None):
        """
        生成用于元模型的特征

        Args:
            X: 原始特征
            primary_preds: 基础模型的预测结果
            primary_probs: 基础模型的预测概率

        Returns:
            用于元模型的特征DataFrame
        """
        # 复制原始特征
        meta_features = X.copy()

        # 添加基础模型的预测结果
        meta_features["primary_pred"] = primary_preds

        # 添加基础模型的预测概率（如果提供）
        if primary_probs is not None:
            for i in range(primary_probs.shape[1]):
                meta_features[f"primary_prob_{i-1}"] = primary_probs[:, i]

            # 添加最高概率值
            meta_features["primary_max_prob"] = primary_probs.max(axis=1)

            # 添加预测概率差值（最高概率与次高概率之差）
            sorted_probs = np.sort(primary_probs, axis=1)
            meta_features["primary_prob_diff"] = (
                sorted_probs[:, -1] - sorted_probs[:, -2]
            )

            # 添加预测熵，反映预测的确定性
            eps = 1e-15  # 防止log(0)
            entropy = -np.sum(primary_probs * np.log(primary_probs + eps), axis=1)
            meta_features["primary_entropy"] = entropy

        # 保存特征名称
        self.meta_feature_names = meta_features.columns.tolist()

        return meta_features

    def _generate_meta_labels(self, primary_preds, y_true):
        """
        根据基础模型预测结果和真实标签生成元标签

        Args:
            primary_preds: 基础模型预测结果
            y_true: 真实标签

        Returns:
            元标签和训练索引
        """
        # 初始化返回值
        meta_labels = None
        train_idx_long = None  # 做多方向的训练索引
        train_idx_short = None  # 做空方向的训练索引

        # 根据不同的元训练方法生成标签
        if self.meta_training_method == "side_specific":
            # 为做多和做空分别创建标签

            # 做多信号 (primary_pred == 1)
            long_idx = primary_preds == 1
            if np.any(long_idx):
                train_idx_long = long_idx
                # 做多信号准确为1，否则为0
                meta_labels_long = (y_true[long_idx] > 0).astype(int)

            # 做空信号 (primary_pred == -1)
            short_idx = primary_preds == -1
            if np.any(short_idx):
                train_idx_short = short_idx
                # 做空信号准确为1，否则为0
                meta_labels_short = (y_true[short_idx] < 0).astype(int)

            return {
                "long": {
                    "idx": train_idx_long,
                    "labels": meta_labels_long if np.any(long_idx) else None,
                },
                "short": {
                    "idx": train_idx_short,
                    "labels": meta_labels_short if np.any(short_idx) else None,
                },
            }

        elif self.meta_training_method == "binary":
            # 二分类模式: 预测正确为1，错误为0
            # 排除0标签（持平）
            non_zero_idx = primary_preds != 0

            # 预测为做多(1)时，实际>0为正确
            long_correct = (primary_preds == 1) & (y_true > 0)

            # 预测为做空(-1)时，实际<0为正确
            short_correct = (primary_preds == -1) & (y_true < 0)

            # 合并做多做空正确的情况
            meta_labels = (long_correct | short_correct).astype(int)

            # 只在有预测信号（非0）的情况下使用元模型
            train_idx = non_zero_idx

            return {"binary": {"idx": train_idx, "labels": meta_labels[train_idx]}}

        elif self.meta_training_method == "prob_diff":
            # 使用预测概率差异训练回归模型
            # TODO: 实现基于预测概率差异的训练方法
            raise NotImplementedError("prob_diff方法尚未实现")

        else:
            raise ValueError(f"不支持的元训练方法: {self.meta_training_method}")

    def fit(self, X, y, eval_set=None, sample_weight=None, meta_train_size=0.3):
        """
        训练元标签模型，使用数据分割确保元模型学习基础模型的泛化能力

        Args:
            X: 特征数据
            y: 目标变量
            eval_set: 评估集
            sample_weight: 样本权重
            meta_train_size: 分配给元模型训练的数据比例

        Returns:
            self
        """
        from sklearn.model_selection import train_test_split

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

        # 1. 分割数据为基础模型训练集和元模型训练集
        logger.info(
            f"分割训练数据: {1-meta_train_size:.1%} 用于基础模型，{meta_train_size:.1%} 用于元模型"
        )
        X_primary, X_meta, y_primary, y_meta = train_test_split(
            X, y, test_size=meta_train_size, shuffle=False
        )

        # 为基础模型准备验证集
        primary_eval_set = None
        if eval_set is not None:
            X_val, y_val = eval_set[0]
            primary_eval_set = [(X_val, y_val)]

        logger.info(f"1. 训练基础模型(LGBM) - 使用 {len(X_primary)} 个样本...")

        # 2. 创建并训练基础模型
        self.primary_model = self._create_primary_model()

        # 如果提供了样本权重，需要相应分割
        primary_sample_weight = None
        if sample_weight is not None:
            primary_sample_weight = sample_weight[: len(X_primary)]

        # 训练基础模型
        self.primary_model.fit(
            X_primary,
            y_primary,
            sample_weight=primary_sample_weight,
            eval_set=primary_eval_set,
        )

        logger.info("2. 使用基础模型对元数据集进行预测，准备元模型训练数据...")

        # 3. 用训练好的基础模型对元模型训练集进行预测
        meta_preds = self.primary_model.predict(X_meta)
        meta_probs = None
        try:
            meta_probs = self.primary_model.predict_proba(X_meta)
        except Exception as e:
            logger.warning(f"无法获取基础模型的预测概率: {e}")

        # 4. 生成元特征
        meta_features = self._generate_meta_features(X_meta, meta_preds, meta_probs)

        # 5. 生成元标签 - 使用元数据集的真实标签与预测比较
        meta_labels_data = self._generate_meta_labels(meta_preds, y_meta)

        logger.info("3. 训练元模型(XGBoost)...")

        # 6. 训练元模型
        if self.meta_training_method == "side_specific":
            # 训练做多方向元模型
            long_data = meta_labels_data["long"]
            if (
                long_data["idx"] is not None
                and long_data["labels"] is not None
                and np.any(long_data["idx"])
            ):
                logger.info(f"训练做多元模型，样本数: {np.sum(long_data['idx'])}")
                self.meta_model_long = self._create_meta_model()

                # 选择做多信号对应的特征和标签
                meta_X_long = meta_features.loc[long_data["idx"]]
                meta_y_long = long_data["labels"]

                # 对元模型训练数据再次分割，创建验证集
                if len(meta_X_long) > 30:  # 确保有足够的样本进行分割
                    (
                        meta_X_long_train,
                        meta_X_long_val,
                        meta_y_long_train,
                        meta_y_long_val,
                    ) = train_test_split(
                        meta_X_long, meta_y_long, test_size=0.2, random_state=42
                    )
                    # 训练做多元模型，使用验证集
                    self.meta_model_long.fit(
                        meta_X_long_train,
                        meta_y_long_train,
                        eval_set=[(meta_X_long_val, meta_y_long_val)],
                    )
                else:
                    # 样本量太少，直接使用全部数据训练
                    self.meta_model_long.fit(meta_X_long, meta_y_long)

                long_accuracy = accuracy_score(
                    meta_y_long, self.meta_model_long.predict(meta_X_long)
                )
                logger.info(f"做多元模型训练准确率: {long_accuracy:.4f}")
            else:
                logger.warning("没有足够的做多信号样本来训练元模型")

            # 训练做空方向元模型
            short_data = meta_labels_data["short"]
            if (
                short_data["idx"] is not None
                and short_data["labels"] is not None
                and np.any(short_data["idx"])
            ):
                logger.info(f"训练做空元模型，样本数: {np.sum(short_data['idx'])}")
                self.meta_model_short = self._create_meta_model()

                # 选择做空信号对应的特征和标签
                meta_X_short = meta_features.loc[short_data["idx"]]
                meta_y_short = short_data["labels"]

                # 对元模型训练数据再次分割，创建验证集
                if len(meta_X_short) > 30:  # 确保有足够的样本进行分割
                    (
                        meta_X_short_train,
                        meta_X_short_val,
                        meta_y_short_train,
                        meta_y_short_val,
                    ) = train_test_split(
                        meta_X_short, meta_y_short, test_size=0.2, random_state=42
                    )
                    # 训练做空元模型，使用验证集
                    self.meta_model_short.fit(
                        meta_X_short_train,
                        meta_y_short_train,
                        eval_set=[(meta_X_short_val, meta_y_short_val)],
                    )
                else:
                    # 样本量太少，直接使用全部数据训练
                    self.meta_model_short.fit(meta_X_short, meta_y_short)

                short_accuracy = accuracy_score(
                    meta_y_short, self.meta_model_short.predict(meta_X_short)
                )
                logger.info(f"做空元模型训练准确率: {short_accuracy:.4f}")
            else:
                logger.warning("没有足够的做空信号样本来训练元模型")

        elif self.meta_training_method == "binary":
            # 训练二分类元模型
            binary_data = meta_labels_data["binary"]
            if (
                binary_data["idx"] is not None
                and binary_data["labels"] is not None
                and np.any(binary_data["idx"])
            ):
                logger.info(f"训练二分类元模型，样本数: {np.sum(binary_data['idx'])}")
                self.meta_model = self._create_meta_model()

                # 选择非零信号对应的特征和标签
                meta_X_binary = meta_features.loc[binary_data["idx"]]
                meta_y_binary = binary_data["labels"]

                # 对元模型训练数据再次分割，创建验证集
                if len(meta_X_binary) > 30:  # 确保有足够的样本进行分割
                    (
                        meta_X_binary_train,
                        meta_X_binary_val,
                        meta_y_binary_train,
                        meta_y_binary_val,
                    ) = train_test_split(
                        meta_X_binary, meta_y_binary, test_size=0.2, random_state=42
                    )
                    # 训练二分类元模型，使用验证集
                    self.meta_model.fit(
                        meta_X_binary_train,
                        meta_y_binary_train,
                        eval_set=[(meta_X_binary_val, meta_y_binary_val)],
                    )
                else:
                    # 样本量太少，直接使用全部数据训练
                    self.meta_model.fit(meta_X_binary, meta_y_binary)

                binary_accuracy = accuracy_score(
                    meta_y_binary, self.meta_model.predict(meta_X_binary)
                )
                logger.info(f"二分类元模型训练准确率: {binary_accuracy:.4f}")
            else:
                logger.warning("没有足够的非零信号样本来训练元模型")

        # 7. 完成训练
        self.is_fitted = True
        return self

    def predict(self, X):
        """
        使用元标签模型进行预测

        Args:
            X: 特征数据

        Returns:
            预测结果: -1(做空), 0(持平), 1(做多)
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 1. 使用基础模型生成初步预测
        primary_preds = self.primary_model.predict(X)

        # 获取概率（如果可能）
        primary_probs = None
        try:
            primary_probs = self.primary_model.predict_proba(X)
        except Exception as e:
            logger.warning(f"无法获取基础模型的预测概率: {e}")

        # 2. 生成元模型所需特征
        meta_features = self._generate_meta_features(X, primary_preds, primary_probs)

        # 3. 根据元模型方法处理预测
        final_preds = np.zeros_like(primary_preds)

        if self.meta_training_method == "side_specific":
            # 分别处理做多和做空信号

            # 处理做多信号
            long_idx = primary_preds == 1
            if np.any(long_idx) and self.meta_model_long is not None:
                # 获取做多信号对应的特征
                meta_X_long = meta_features.loc[long_idx]

                # 预测做多信号的可靠性
                meta_preds_long = self.meta_model_long.predict_proba(meta_X_long)[
                    :, 1
                ]  # 取正类概率

                # 仅保留可靠的做多信号
                reliable_long = meta_preds_long >= self.meta_threshold
                final_preds[long_idx] = np.where(reliable_long, 1, 0)

            # 处理做空信号
            short_idx = primary_preds == -1
            if np.any(short_idx) and self.meta_model_short is not None:
                # 获取做空信号对应的特征
                meta_X_short = meta_features.loc[short_idx]

                # 预测做空信号的可靠性
                meta_preds_short = self.meta_model_short.predict_proba(meta_X_short)[
                    :, 1
                ]  # 取正类概率

                # 仅保留可靠的做空信号
                reliable_short = meta_preds_short >= self.meta_threshold
                final_preds[short_idx] = np.where(reliable_short, -1, 0)

        elif self.meta_training_method == "binary":
            # 使用二分类元模型

            # 仅对非零信号应用元模型
            non_zero_idx = primary_preds != 0

            if np.any(non_zero_idx) and self.meta_model is not None:
                # 获取非零信号对应的特征
                meta_X_non_zero = meta_features.loc[non_zero_idx]

                # 预测非零信号的可靠性
                meta_preds_non_zero = self.meta_model.predict_proba(meta_X_non_zero)[
                    :, 1
                ]  # 取正类概率

                # 仅保留可靠的信号
                reliable_non_zero = meta_preds_non_zero >= self.meta_threshold

                # 将不可靠的信号设置为0，可靠的信号保持原值
                final_preds[non_zero_idx] = np.where(
                    reliable_non_zero, primary_preds[non_zero_idx], 0
                )

        return final_preds

    def predict_proba(self, X):
        """
        预测类别概率

        Args:
            X: 特征数据

        Returns:
            预测概率矩阵, 形状为(n_samples, 3)
            分别对应类别为-1(做空), 0(持平), 1(做多)的概率
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 获取基础模型的预测和概率
        primary_preds = self.primary_model.predict(X)

        try:
            primary_probs = self.primary_model.predict_proba(X)
        except Exception as e:
            logger.warning(f"无法获取基础模型的预测概率: {e}")
            # 如果无法获取概率，创建一个简单的one-hot概率矩阵
            n_samples = len(X)
            primary_probs = np.zeros((n_samples, 3))
            for i, p in enumerate(primary_preds):
                primary_probs[i, p + 1] = 1.0  # 调整索引(0->-1, 1->0, 2->1)

        # 生成元特征
        meta_features = self._generate_meta_features(X, primary_preds, primary_probs)

        # 创建最终概率矩阵
        final_probs = primary_probs.copy()

        # 根据元模型方法调整概率
        if self.meta_training_method == "side_specific":
            # 处理做多信号
            long_idx = primary_preds == 1
            if np.any(long_idx) and self.meta_model_long is not None:
                meta_X_long = meta_features.loc[long_idx]
                meta_probs_long = self.meta_model_long.predict_proba(meta_X_long)[:, 1]

                # 调整不可靠做多信号的概率
                unreliable_long = meta_probs_long < self.meta_threshold
                if np.any(unreliable_long):
                    # 移除不可靠信号的做多概率，增加持平概率
                    long_unreliable_idx = np.where(long_idx)[0][unreliable_long]
                    long_prob = final_probs[
                        long_unreliable_idx, 2
                    ].copy()  # 类别1的概率
                    final_probs[long_unreliable_idx, 2] = 0  # 清除做多概率
                    final_probs[long_unreliable_idx, 1] += long_prob  # 增加持平概率

            # 处理做空信号
            short_idx = primary_preds == -1
            if np.any(short_idx) and self.meta_model_short is not None:
                meta_X_short = meta_features.loc[short_idx]
                meta_probs_short = self.meta_model_short.predict_proba(meta_X_short)[
                    :, 1
                ]

                # 调整不可靠做空信号的概率
                unreliable_short = meta_probs_short < self.meta_threshold
                if np.any(unreliable_short):
                    # 移除不可靠信号的做空概率，增加持平概率
                    short_unreliable_idx = np.where(short_idx)[0][unreliable_short]
                    short_prob = final_probs[
                        short_unreliable_idx, 0
                    ].copy()  # 类别-1的概率
                    final_probs[short_unreliable_idx, 0] = 0  # 清除做空概率
                    final_probs[short_unreliable_idx, 1] += short_prob  # 增加持平概率

        elif self.meta_training_method == "binary":
            # 处理非零信号
            non_zero_idx = primary_preds != 0
            if np.any(non_zero_idx) and self.meta_model is not None:
                meta_X_non_zero = meta_features.loc[non_zero_idx]
                meta_probs_non_zero = self.meta_model.predict_proba(meta_X_non_zero)[
                    :, 1
                ]

                # 调整不可靠信号的概率
                unreliable_non_zero = meta_probs_non_zero < self.meta_threshold
                if np.any(unreliable_non_zero):
                    # 获取不可靠信号索引
                    unreliable_idx = np.where(non_zero_idx)[0][unreliable_non_zero]

                    for i in unreliable_idx:
                        if primary_preds[i] == 1:  # 做多信号
                            long_prob = final_probs[i, 2].copy()
                            final_probs[i, 2] = 0  # 清除做多概率
                            final_probs[i, 1] += long_prob  # 增加持平概率
                        elif primary_preds[i] == -1:  # 做空信号
                            short_prob = final_probs[i, 0].copy()
                            final_probs[i, 0] = 0  # 清除做空概率
                            final_probs[i, 1] += short_prob  # 增加持平概率

        # 确保各行概率和为1
        row_sums = final_probs.sum(axis=1)
        final_probs = final_probs / row_sums[:, np.newaxis]

        return final_probs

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
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
        )

        # 预测
        y_pred = self.predict(X)

        # 基本指标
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

        # 同时评估基础模型
        primary_preds = self.primary_model.predict(X)
        primary_accuracy = accuracy_score(y, primary_preds)
        primary_report = classification_report(y, primary_preds)
        primary_conf_matrix = confusion_matrix(y, primary_preds)

        results["primary_accuracy"] = primary_accuracy

        # 计算元模型对基础模型的改进
        improvement = accuracy - primary_accuracy
        results["meta_improvement"] = improvement

        logger.info(f"基础模型准确率: {primary_accuracy:.6f}")
        logger.info(f"基础模型分类报告:\n{primary_report}")
        logger.info(f"基础模型混淆矩阵:\n{primary_conf_matrix}")

        logger.info(
            f"元模型相对改进: {improvement:.6f} ({improvement/primary_accuracy*100:.2f}%)"
        )

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame(
            {"actual": y, "predicted": y_pred, "primary_predicted": primary_preds}
        )

        # 添加概率列
        try:
            probs = self.predict_proba(X)
            test_predictions["prob_class_0"] = probs[:, 0]  # 做空概率
            test_predictions["prob_class_1"] = probs[:, 1]  # 持平概率
            test_predictions["prob_class_2"] = probs[:, 2]  # 做多概率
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
    ):
        """
        评估交易策略性能

        Args:
            pred_df: 预测结果DataFrame
            actual_return: 实际收益率
            actual_close: 实际收盘价
            timestamp: 时间戳
            transaction_cost: 交易成本

        Returns:
            交易评估结果
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保预测数据框包含必要的列
        if actual_return is not None and "actual_return" not in pred_df:
            pred_df["actual_return"] = actual_return
        if actual_close is not None and "actual_close" not in pred_df:
            pred_df["actual_close"] = actual_close
        if timestamp is not None and "timestamp" not in pred_df:
            pred_df["timestamp"] = timestamp

        # 评估三分类策略
        trading_results = evaluate_daily_classification_trading_strategy(
            prediction_df=pred_df,
            transaction_cost=transaction_cost,
        )

        # 如果预测数据框包含基础模型的预测，也评估基础模型的交易策略
        # if "primary_predicted" in pred_df.columns:
        #     primary_df = pred_df.copy()
        #     primary_df["predicted"] = primary_df["primary_predicted"]

        #     primary_results = evaluate_daily_classification_trading_strategy(
        #         prediction_df=primary_df,
        #         transaction_cost=transaction_cost,
        #     )

        #     # 添加基础模型结果供比较
        #     trading_results["primary_model_results"] = primary_results

        #     # 比较元模型和基础模型
        #     trading_results["meta_vs_primary"] = {
        #         "cumulative_return_diff": trading_results["cumulative_return"]
        #         - primary_results["cumulative_return"],
        #         "win_ratio_diff": trading_results["win_ratio"]
        #         - primary_results["win_ratio"],
        #         "max_drawdown_diff": trading_results["max_drawdown"]
        #         - primary_results["max_drawdown"],
        #         "sharpe_ratio_diff": trading_results["sharpe_ratio"]
        #         - primary_results["sharpe_ratio"],
        #     }

        #     logger.info(
        #         f"元模型累计收益: {trading_results['cumulative_return']:.4f} vs 基础模型: {primary_results['cumulative_return']:.4f}"
        #     )
        #     logger.info(
        #         f"元模型Sharpe比率: {trading_results['sharpe_ratio']:.4f} vs 基础模型: {primary_results['sharpe_ratio']:.4f}"
        #     )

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
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        os.makedirs(model_dir, exist_ok=True)

        # 保存基础模型
        primary_dir = os.path.join(model_dir, "primary_model")
        os.makedirs(primary_dir, exist_ok=True)
        self.primary_model.save(primary_dir)

        # 保存元模型
        if self.meta_training_method == "side_specific":
            # 保存做多元模型
            if self.meta_model_long is not None:
                long_dir = os.path.join(model_dir, "meta_model_long")
                os.makedirs(long_dir, exist_ok=True)
                self.meta_model_long.save(long_dir)

            # 保存做空元模型
            if self.meta_model_short is not None:
                short_dir = os.path.join(model_dir, "meta_model_short")
                os.makedirs(short_dir, exist_ok=True)
                self.meta_model_short.save(short_dir)

        elif self.meta_training_method == "binary":
            # 保存二分类元模型
            if self.meta_model is not None:
                meta_dir = os.path.join(model_dir, "meta_model")
                os.makedirs(meta_dir, exist_ok=True)
                self.meta_model.save(meta_dir)

        # 保存模型元数据
        meta = {
            "meta_training_method": self.meta_training_method,
            "meta_threshold": self.meta_threshold,
            "feature_names": self.feature_names,
            "meta_feature_names": self.meta_feature_names,
            "primary_model_params": self.primary_model_params,
            "meta_model_params": self.meta_model_params,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "meta_model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        logger.info(f"元标签模型和相关信息已保存到: {model_dir}")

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
        with open(os.path.join(model_dir, "meta_model_metadata.json"), "r") as f:
            meta = json.load(f)

        # 创建模型实例
        model_instance = cls(
            primary_model_params=meta["primary_model_params"],
            meta_model_params=meta["meta_model_params"],
            meta_threshold=meta["meta_threshold"],
            meta_training_method=meta["meta_training_method"],
        )

        # 恢复特征名称
        model_instance.feature_names = meta["feature_names"]
        model_instance.meta_feature_names = meta["meta_feature_names"]

        # 加载基础模型
        primary_dir = os.path.join(model_dir, "primary_model")
        model_instance.primary_model = LGBMFinanceModel.load(primary_dir)

        # 加载元模型
        if meta["meta_training_method"] == "side_specific":
            # 加载做多元模型
            long_dir = os.path.join(model_dir, "meta_model_long")
            if os.path.exists(long_dir):
                model_instance.meta_model_long = XGBMetaClassifier.load(long_dir)

            # 加载做空元模型
            short_dir = os.path.join(model_dir, "meta_model_short")
            if os.path.exists(short_dir):
                model_instance.meta_model_short = XGBMetaClassifier.load(short_dir)

        elif meta["meta_training_method"] == "binary":
            # 加载二分类元模型
            meta_dir = os.path.join(model_dir, "meta_model")
            if os.path.exists(meta_dir):
                model_instance.meta_model = XGBMetaClassifier.load(meta_dir)

        model_instance.is_fitted = True
        logger.info(f"从 {model_dir} 加载元标签模型成功")
        return model_instance


def main():
    """主函数"""
    # 设置随机种子
    np.random.seed(42)

    # 导入所需模块
    from util.model_dataloader import FactorDataLoader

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

    # 设置预测类型和阈值
    prediction_type = "classification"
    classification_threshold = config.min_return  # 分类阈值
    classification_tolerance = config.max_loss

    # 准备模型数据
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        classification_threshold=classification_threshold,
        classification_tolerance=classification_tolerance,
        generate_features=True,
        force_recache=True,
    )

    # 获取模型训练所需数据
    X_all, y_all = data["X_all"], data["y_all"]
    X_train, X_val = data_loader.split_train_val(X_all, val_size=1 - config.train_size)
    y_train, y_val = data_loader.split_train_val(y_all, val_size=1 - config.train_size)
    X_test, y_test = data["test_data"]["X_test"], data["test_data"]["y_test"]

    # 设置模型参数
    primary_model_params = {
        "early_stopping_rounds": 50,
        "max_depth": 8,
        "num_leaves": 50,
    }

    meta_model_params = {
        "early_stopping_rounds": 20,
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 200,
    }

    # 创建并训练元标签模型
    logger.info("创建元标签模型...")
    model = MetaLabelingModel(
        primary_model_params=primary_model_params,
        meta_model_params=meta_model_params,
        meta_threshold=config.meta_threshold,
        meta_training_method="side_specific",  # 针对做多做空分别训练元模型
    )

    logger.info("训练元标签模型...")
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

    # 评估模型
    logger.info("评估元标签模型...")
    evaluation_results = model.evaluate(
        X_test,
        y_test,
        actual_return=data["test_data"]["actual_return"],
        actual_close=data["test_data"]["actual_close"],
        timestamp=data["test_data"]["timestamp"],
    )

    # 评估交易策略
    logger.info("评估元标签交易策略...")
    trading_results = model.evaluate_trading(
        pred_df=evaluation_results["test_predictions"],
        transaction_cost=0.0005,
    )

    # 保存模型和结果
    modeldir = os.path.join(config.modeldir, "meta_labeling")
    os.makedirs(modeldir, exist_ok=True)
    model.save(model_dir=modeldir)

    # 保存模型配置和结果摘要
    model_summary = {
        "model_type": "MetaLabelingModel",
        "meta_training_method": model.meta_training_method,
        "meta_threshold": model.meta_threshold,
        "primary_model_type": "LGBMFinanceClassifier",
        "meta_model_type": "XGBFinanceClassifier",
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
            "sharpe_ratio": float(trading_results["sharpe_ratio"]),
            "cumulative_return": float(trading_results["cumulative_return"]),
        },
        "performance": {
            "accuracy": float(evaluation_results["accuracy"]),
            "primary_accuracy": float(evaluation_results["primary_accuracy"]),
            "meta_improvement": float(evaluation_results["meta_improvement"]),
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 如果有基础模型的交易结果，也添加到摘要中
    if "primary_model_results" in trading_results:
        primary_results = trading_results["primary_model_results"]
        model_summary["primary_trading_results"] = {
            "total_trades": primary_results["total_trades"],
            "win_ratio": float(primary_results["win_ratio"]),
            "max_drawdown": float(primary_results["max_drawdown"]),
            "sharpe_ratio": float(primary_results["sharpe_ratio"]),
            "cumulative_return": float(primary_results["cumulative_return"]),
        }

    # 保存结果摘要
    with open(os.path.join(modeldir, "meta_labeling_summary.json"), "w") as f:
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

    logger.info("元标签模型训练和评估完成!")

    return model, evaluation_results, trading_results


if __name__ == "__main__":
    main()
