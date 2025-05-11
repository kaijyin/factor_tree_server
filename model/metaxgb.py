#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
XGBMetaClassifier - 专为元标签预测设计的二分类模型
"""

import os
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
import json
import logging
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/xgb_finance_training.log"),
    ],
)
logger = logging.getLogger(__name__)


class XGBMetaClassifier(BaseEstimator, ClassifierMixin):
    """
    XGBMetaClassifier - 专为元标签预测设计的二分类XGBoost模型

    用于评估交易信号可靠性的二元分类器(0=不可靠, 1=可靠)
    与MetaLabelingModel配合使用
    """

    def __init__(
        self,
        epochs=100,
        early_stopping_rounds=20,
        random_state=42,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        gamma=0.1,
        scale_pos_weight=1.0,
        verbose=1,
        **kwargs,
    ):
        """
        初始化XGBMeta模型

        Args:
            epochs: 训练轮数
            early_stopping_rounds: 早停轮数
            random_state: 随机数种子
            n_estimators: 树的数量
            learning_rate: 学习率
            max_depth: 树的最大深度
            min_child_weight: 最小子权重
            subsample: 样本采样比例
            colsample_bytree: 特征采样比例
            reg_alpha: L1正则化
            reg_lambda: L2正则化
            gamma: 分裂的最小损失减少，控制过拟合
            scale_pos_weight: 正样本权重缩放，解决类不平衡
            verbose: 详细输出频率
        """
        # 模型参数
        self.epochs = epochs
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.scale_pos_weight = scale_pos_weight
        self.verbose = verbose

        # 其他参数
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.feature_names = None
        self.feature_importance_ = None

    def _get_params(self):
        """获取XGBoost二分类模型参数"""
        # 基础参数
        params = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "gamma": self.gamma,
            "scale_pos_weight": self.scale_pos_weight,
            "early_stopping_rounds": self.early_stopping_rounds,
            "random_state": self.random_state,
            "verbosity": 1 if self.verbose > 0 else 0,
            "tree_method": "hist",  # 使用直方图算法，更快
            "objective": "binary:logistic",  # 二分类问题
            "eval_metric": ["auc", "logloss"],  # 使用多个评估指标
        }

        # 添加自定义参数
        params.update(self.kwargs)

        return params

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """
        训练元标签模型

        Args:
            X: 特征数据
            y: 目标变量 (0 = 不可靠的信号, 1 = 可靠的信号)
            sample_weight: 样本权重
            eval_set: 评估集

        Returns:
            self: 训练好的模型实例
        """
        # 保存特征名称
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        else:
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
            X = pd.DataFrame(X, columns=self.feature_names)

        # 确保y是pandas Series并且是二分类(0, 1)
        if not isinstance(y, pd.Series):
            if len(y.shape) > 1 and y.shape[1] == 1:
                y = y.flatten()
            y = pd.Series(y, index=X.index)

        # 确认标签是二分类0和1
        unique_values = np.unique(y)
        if not np.array_equal(np.sort(unique_values), np.array([0, 1])):
            if len(unique_values) <= 2:  # 可以转换成二分类
                logger.warning(f"标签值不是0和1，将尝试转换: {unique_values}")
                y = (y > 0).astype(int)
            else:
                raise ValueError(
                    f"元标签模型需要二分类标签(0,1)，但得到: {unique_values}"
                )

        # 获取XGB参数
        params = self._get_params()

        logger.info(f"开始训练XGBMeta二分类模型...")

        # 准备验证集
        if eval_set is not None:
            X_val, y_val = eval_set[0]

            # 确保验证集是DataFrame
            if not isinstance(X_val, pd.DataFrame):
                X_val = pd.DataFrame(X_val, columns=self.feature_names)

            # 确保验证集标签也是二分类
            if not np.array_equal(np.sort(np.unique(y_val)), np.array([0, 1])):
                y_val = (y_val > 0).astype(int)

            eval_set_xgb = [(X_val, y_val)]
        else:
            eval_set_xgb = None

        xgb_params = params.copy()
        if eval_set_xgb is None and "early_stopping_rounds" in xgb_params:
            logger.warning("没有提供验证集，将禁用早停功能")
            xgb_params.pop("early_stopping_rounds", None)

        self.model = xgb.XGBClassifier(**xgb_params)

        # 准备验证集参数
        fit_params = {
            "verbose": bool(self.verbose),
        }

        if eval_set_xgb is not None:
            fit_params["eval_set"] = eval_set_xgb

        # 添加样本权重
        if sample_weight is not None:
            fit_params["sample_weight"] = sample_weight

        # 训练模型
        self.model.fit(X, y, **fit_params)

        # 计算特征重要性
        if hasattr(self.model, "feature_importances_"):
            self.feature_importance_ = pd.Series(
                self.model.feature_importances_, index=self.feature_names
            )
        else:
            # 尝试其他方式获取特征重要性
            try:
                importance_type = "gain"
                booster = self.model.get_booster()
                importance = booster.get_score(importance_type=importance_type)

                # 转换为Series
                all_features = self.feature_names
                importance_vals = [importance.get(f, 0) for f in all_features]
                self.feature_importance_ = pd.Series(
                    importance_vals, index=all_features
                )
            except Exception as e:
                logger.warning(f"无法获取特征重要性: {e}")
                self.feature_importance_ = pd.Series(0, index=self.feature_names)

        return self

    def predict(self, X):
        """
        预测信号可靠性

        Args:
            X: 特征数据

        Returns:
            预测结果: 0(不可靠) 或 1(可靠)
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 直接返回二分类预测结果
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        预测信号可靠性概率

        Args:
            X: 特征数据

        Returns:
            预测概率: 形状为(n_samples, 2)的数组，第二列是可靠的概率
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 返回二分类概率
        return self.model.predict_proba(X)

    def evaluate(self, X, y):
        """
        评估模型性能

        Args:
            X: 特征数据
            y: 真实标签 (0 = 不可靠的信号, 1 = 可靠的信号)

        Returns:
            评估结果字典
        """
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            roc_auc_score,
            average_precision_score,
            f1_score,
        )

        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 预测
        y_pred = self.predict(X)
        y_prob = self.predict_proba(X)[:, 1]  # 取可靠的概率(第二列)

        # 计算各种评估指标
        accuracy = accuracy_score(y, y_pred)
        report = classification_report(y, y_pred)
        conf_matrix = confusion_matrix(y, y_pred)
        f1 = f1_score(y, y_pred)

        try:
            auc = roc_auc_score(y, y_prob)
            avg_precision = average_precision_score(y, y_prob)
        except Exception as e:
            logger.warning(f"无法计算AUC或平均精度: {e}")
            auc = None
            avg_precision = None

        results = {
            "accuracy": accuracy,
            "f1": f1,
            "classification_report": report,
            "confusion_matrix": conf_matrix,
            "auc": auc,
            "avg_precision": avg_precision,
        }

        logger.info(f"测试集准确率: {accuracy:.6f}")
        logger.info(f"F1得分: {f1:.6f}")
        logger.info(f"分类报告:\n{report}")
        logger.info(f"混淆矩阵:\n{conf_matrix}")
        if auc is not None:
            logger.info(f"AUC: {auc:.6f}")
            logger.info(f"平均精度: {avg_precision:.6f}")

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame(
            {"actual": y, "predicted": y_pred, "probability": y_prob}
        )

        results["test_predictions"] = test_predictions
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
        model_path = os.path.join(model_dir, "xgb_meta_model.json")
        self.model.save_model(model_path)

        # 保存模型元数据
        meta = {
            "epochs": self.epochs,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "gamma": self.gamma,
            "scale_pos_weight": self.scale_pos_weight,
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "meta_model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        # 保存特征重要性
        if self.feature_importance_ is not None:
            self.feature_importance_.to_csv(
                os.path.join(model_dir, "feature_importance.csv")
            )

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
            epochs=meta["epochs"],
            n_estimators=meta["n_estimators"],
            learning_rate=meta["learning_rate"],
            max_depth=meta["max_depth"],
            min_child_weight=meta["min_child_weight"],
            subsample=meta["subsample"],
            colsample_bytree=meta["colsample_bytree"],
            reg_alpha=meta["reg_alpha"],
            reg_lambda=meta["reg_lambda"],
            gamma=meta.get("gamma", 0.1),
            scale_pos_weight=meta.get("scale_pos_weight", 1.0),
        )

        # 恢复特征名称
        model_instance.feature_names = meta["feature_names"]

        # 加载模型
        model_path = os.path.join(model_dir, "xgb_meta_model.json")
        if os.path.exists(model_path):
            # 创建XGBoost二分类器
            model_instance.model = xgb.XGBClassifier()

            # 加载已保存的模型
            model_instance.model.load_model(model_path)
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载特征重要性
        importance_path = os.path.join(model_dir, "feature_importance.csv")
        if os.path.exists(importance_path):
            model_instance.feature_importance_ = pd.read_csv(
                importance_path,
                index_col=0,
            ).iloc[:, 0]

        logger.info(f"从 {model_dir} 加载元标签模型成功")
        return model_instance
