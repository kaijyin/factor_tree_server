#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LGBMFinanceModel - 简化版单模型LightGBM实现
用于金融预测的轻量级LightGBM封装
"""

import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import json
import logging
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import (
    analyze_feature_importance,
    evaluate_daily_classification_trading_strategy,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lgbm_finance_training.log"),
    ],
)
logger = logging.getLogger(__name__)


class LGBMFinanceModel(BaseEstimator):
    """
    LGBMFinanceModel - 简化版金融预测LightGBM模型

    针对金融市场的LightGBM模型封装，提供适合金融预测的接口和工具
    """

    #     各参数的作用和调优建议：
    # 📊 模型结构参数
    # n_estimators: 树的数量，是模型容量的主要控制器

    # 更多树 → 更强学习能力，但训练时间更长
    # 通常配合early_stopping使用
    # num_leaves: 叶子数控制树的宽度复杂度

    # 建议值：2^max_depth - 1 或更小
    # 金融数据建议：20-100之间
    # max_depth: 树深度控制垂直复杂度

    # 金融数据建议：3-8层，过深容易过拟合
    # 🎯 训练控制参数
    # learning_rate: 学习步长，影响收敛

    # 小值(0.01-0.05)：慢收敛但更稳定
    # 大值(0.1-0.3)：快收敛但可能不稳定
    # epochs: 最大训练轮数

    # 配合early_stopping，可以设置较大值
    # early_stopping_rounds: 防过拟合关键参数

    # 金融数据建议：20-100轮
    # 🔄 采样参数
    # subsample: 行采样，类似随机森林的bagging

    # 0.7-0.9通常效果好，提高泛化能力
    # colsample_bytree: 列采样，减少特征间相关性

    # 0.6-0.9范围，金融因子间常有相关性
    # 🛡️ 正则化参数
    # reg_alpha (L1): 特征选择正则化

    # 金融应用中有助于因子选择
    # 建议：0.01-1.0
    # reg_lambda (L2): 权重平滑正则化

    # 防止权重过大，提高稳定性
    # 建议：0.01-1.0

    def __init__(
        self,
        prediction_type="classification",  # 预测类型：'classification'分类或'regression'回归
        epochs=100,  # 训练轮数/总迭代次数，控制模型训练时间和复杂度
        early_stopping_rounds=50,  # 早停轮数，验证指标连续多少轮无改善时停止训练，防止过拟合
        random_state=42,  # 随机数种子，确保结果可重现和实验一致性
        n_estimators=500,  # 决策树的数量，更多树通常提高精度但增加计算时间
        learning_rate=0.1,  # 学习率/步长，控制每次迭代的权重更新幅度，影响收敛速度
        num_leaves=31,  # 每棵树的最大叶子数，控制树的复杂度，值越大模型越复杂
        max_depth=6,  # 树的最大深度，限制树的垂直生长，防止过拟合
        min_child_samples=20,  # 叶节点最小样本数，防止过度分割和过拟合
        subsample=0.8,  # 样本采样比例(0-1)，每次训练使用的样本百分比，提高泛化能力
        colsample_bytree=0.8,  # 特征采样比例(0-1)，每棵树使用的特征百分比，增强模型鲁棒性
        reg_alpha=0.1,  # L1正则化强度，控制特征选择，值越大特征稀疏性越强
        reg_lambda=0.1,  # L2正则化强度，控制权重大小，防止过拟合
        verbose=1,  # 训练过程详细程度：-1静默，0警告，1信息，>1调试
        **kwargs,  # 其他传递给LightGBM的高级参数
    ):
        """
        初始化LGBMFinanceModel模型

        Args:
            prediction_type: 预测类型，'classification'或'regression'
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
        self.model = None
        self.feature_names = None
        self.feature_importance_ = None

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
            "deterministic": True,  # 强制使用确定性算法
            "force_col_wise": True,  # 避免特征并行导致的不确定性
        }

        # 根据任务类型添加参数
        if is_classification:
            params.update(
                {
                    "objective": "multiclass",
                    "num_class": 3,  # 对应 -1, 0, 1
                    "metric": "multi_logloss",
                    "is_unbalance": True,  # 不平衡数据集
                }
            )
        else:
            params.update({"objective": "regression", "metric": "rmse"})

        # 添加自定义参数
        params.update(self.kwargs)

        return params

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

    def fit(self, X, y, eval_set, sample_weight=None):
        """
        训练LGBMFinance模型

        Args:
            X: 特征数据
            y: 目标变量
            sample_weight: 样本权重
            eval_set: 评估集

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

        # 对分类问题，调整标签 (-1,0,1) -> (0,1,2)
        if is_classification:
            y_mapped = y + 1

            # 如果没有提供样本权重，根据类别比例计算权重
            if sample_weight is None:
                # 计算每个类别的样本数量
                class_counts = np.bincount(y_mapped.astype(int))
                total_samples = len(y_mapped)

                # 计算每个类别的权重 (反比于样本数量)
                # 使用总样本数/（类别数*该类别样本数）作为权重
                n_classes = len(class_counts)
                class_weights = total_samples / (n_classes * class_counts)

                # 为每个样本分配权重
                sample_weight = np.array([class_weights[int(cls)] for cls in y_mapped])

                logger.info(f"类别分布: {dict(zip(range(-1, 2), class_counts))}")
                logger.info(f"计算的类别权重: {dict(zip(range(-1, 2), class_weights))}")
        else:
            y_mapped = y.copy()

        # 获取LGBM参数
        params = self._get_lgbm_params()

        logger.info(f"开始训练LGBMFinance模型...")

        # 创建LightGBM数据集
        dtrain = lgb.Dataset(X, label=y_mapped, weight=sample_weight)

        valid_sets = []
        valid_names = []
        if eval_set is not None:
            X_val, y_val = eval_set[0]
            if is_classification:
                y_val_mapped = y_val + 1
            else:
                y_val_mapped = y_val

            # 确保验证集是DataFrame
            if not isinstance(X_val, pd.DataFrame):
                X_val = pd.DataFrame(X_val, columns=self.feature_names)

            dvalid = lgb.Dataset(X_val, label=y_val_mapped, reference=dtrain)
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

        # 训练模型
        self.model = lgb.train(
            params,
            dtrain,
            num_boost_round=self.epochs,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        # 计算特征重要性
        self.feature_importance_ = pd.Series(
            self.model.feature_importance(importance_type="gain"),
            index=self.feature_names,
        )

        return self

    def fit2(self, X, y, sample_weight=None):
        """
        训练LGBMFinance模型，支持自动超参数优化

        Args:
            X: 特征数据
            y: 目标变量
            sample_weight: 样本权重
            eval_set: 评估集 (不使用，改用内部时间序列分割)

        Returns:
            self: 训练好的模型实例
        """
        import optuna
        from sklearn.model_selection import TimeSeriesSplit

        is_classification = self.prediction_type == "classification"

        self.feature_names = X.columns.tolist()

        # 确保y是pandas Series
        if not isinstance(y, pd.Series):
            if len(y.shape) > 1 and y.shape[1] == 1:
                y = y.flatten()
            y = pd.Series(y, index=X.index)

        # 对分类问题，调整标签 (-1,0,1) -> (0,1,2)
        if is_classification:
            y_mapped = y + 1
            # 样本权重逻辑保持不变...
        else:
            y_mapped = y.copy()

        # 执行时间序列贝叶斯超参数优化
        logger.info("开始执行时间序列交叉验证和贝叶斯超参数优化...")

        # 定义超参数搜索空间
        def objective(trial):
            # 定义参数搜索空间
            param = {
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.3, log=True
                ),
                "num_leaves": trial.suggest_int("num_leaves", 20, 150),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
            }

            # 添加任务特定参数
            if is_classification:
                param.update(
                    {
                        "objective": "multiclass",
                        "num_class": 3,
                        "metric": "multi_logloss",
                        "is_unbalance": True,
                    }
                )
            else:
                param.update({"objective": "regression", "metric": "rmse"})

            # 设置其他固定参数
            param.update(
                {
                    "random_state": self.random_state,
                    "verbose": -1,  # 静默模式
                }
            )

            # 时间序列交叉验证
            tscv = TimeSeriesSplit(n_splits=5)
            scores = []

            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y_mapped.iloc[train_idx], y_mapped.iloc[val_idx]

                # 为每个分割计算样本权重
                train_weights = None
                if is_classification:
                    # 计算该分割的类别分布
                    train_class_counts = np.bincount(y_train.astype(int))
                    total_samples = len(y_train)
                    n_classes = len(train_class_counts)
                    # 计算逆频率权重
                    class_weights = total_samples / (n_classes * train_class_counts)
                    train_weights = np.array(
                        [class_weights[int(cls)] for cls in y_train]
                    )

                # 创建带权重的LightGBM数据集
                train_data = lgb.Dataset(X_train, label=y_train, weight=train_weights)
                val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

                # 训练模型
                callbacks = [lgb.early_stopping(20)]
                model = lgb.train(
                    param,
                    train_data,
                    num_boost_round=200,
                    valid_sets=[val_data],
                    callbacks=callbacks,
                )

                # 获取最佳迭代的验证分数
                scores.append(model.best_score["valid_0"][param["metric"]])

            # 返回平均验证分数
            return sum(scores) / len(scores)

        # 创建和运行优化研究
        study = optuna.create_study(
            direction="minimize", study_name="lgbm_optimization"
        )
        study.optimize(objective, n_trials=20)  # 可以调整trials数量

        # 获取最佳参数
        best_params = study.best_params
        logger.info(f"贝叶斯优化找到的最佳参数: {best_params}")

        # 更新模型参数
        for param, value in best_params.items():
            setattr(self, param, value)

        # 使用优化后的参数获取最终配置
        params = self._get_lgbm_params()
        logger.info(f"开始使用优化参数训练LGBMFinance模型...")

        # 创建最终的时间序列验证集
        tscv = TimeSeriesSplit(n_splits=5)
        train_idx, valid_idx = list(tscv.split(X))[-1]  # 使用最后一个分割
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y_mapped.iloc[train_idx], y_mapped.iloc[valid_idx]

        dtrain_final = lgb.Dataset(
            X_train,
            label=y_train,
            weight=sample_weight[train_idx] if sample_weight is not None else None,
        )
        dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain_final)

        valid_sets = [dtrain_final, dvalid]
        valid_names = ["train", "valid"]

        # 设置回调
        callbacks = []
        if self.early_stopping_rounds:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds))
        callbacks.append(lgb.log_evaluation(20))

        # 训练最终模型
        self.model = lgb.train(
            params,
            dtrain_final,
            num_boost_round=self.epochs,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        # 计算特征重要性
        self.feature_importance_ = pd.Series(
            self.model.feature_importance(importance_type="gain"),
            index=self.feature_names,
        )

        return self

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

        # 预测
        if self.prediction_type == "classification":
            # 对于分类，获取类别概率并选择最可能的类别
            raw_probs = self.model.predict(X)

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
            pred = self.model.predict(X)

        return pred

    def predict_proba(self, X):
        """
        预测类别概率（仅分类任务）

        Args:
            X: 特征数据

        Returns:
            类别概率
        """
        if self.prediction_type != "classification":
            raise ValueError("predict_proba()方法仅适用于分类任务")

        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        # 预测概率
        probs = self.model.predict(X)

        # 确保返回的是概率矩阵
        if len(probs.shape) == 1:
            raise ValueError("模型没有返回完整的概率矩阵")

        # 确保概率合法(非负且和为1)
        probs = np.maximum(probs, 0)  # 确保非负
        probs = probs / np.sum(probs, axis=1, keepdims=True)  # 归一化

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
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 确保预测数据框包含必要的列
        if actual_return is not None and "actual_return" not in pred_df:
            pred_df["actual_return"] = actual_return
        if actual_close is not None and "actual_close" not in pred_df:
            pred_df["actual_close"] = actual_close
        if timestamp is not None and "timestamp" not in pred_df:
            pred_df["timestamp"] = timestamp

        trading_results = evaluate_daily_classification_trading_strategy(
            prediction_df=pred_df,
            transaction_cost=transaction_cost,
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
        model_path = os.path.join(model_dir, "lgbm_model.txt")
        self.model.save_model(model_path)

        # 保存模型元数据
        meta = {
            "prediction_type": self.prediction_type,
            "epochs": self.epochs,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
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
            epochs=meta["epochs"],
            n_estimators=meta["n_estimators"],
            learning_rate=meta["learning_rate"],
            num_leaves=meta["num_leaves"],
            max_depth=meta["max_depth"],
            min_child_samples=meta["min_child_samples"],
            subsample=meta["subsample"],
            colsample_bytree=meta["colsample_bytree"],
            reg_alpha=meta["reg_alpha"],
            reg_lambda=meta["reg_lambda"],
        )

        # 恢复特征名称
        model_instance.feature_names = meta["feature_names"]

        # 加载模型
        model_path = os.path.join(model_dir, "lgbm_model.txt")
        if os.path.exists(model_path):
            model_instance.model = lgb.Booster(model_file=model_path)
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载特征重要性
        importance_path = os.path.join(model_dir, "feature_importance.csv")
        if os.path.exists(importance_path):
            model_instance.feature_importance_ = pd.read_csv(
                importance_path,
                index_col=0,
            ).iloc[:, 0]

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


class LGBMFinanceRegressor(LGBMFinanceModel):
    """LGBM金融回归模型"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "regression"
        super().__init__(**kwargs)


class LGBMFinanceClassifier(LGBMFinanceModel):
    """LGBM金融分类模型"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "classification"
        super().__init__(**kwargs)


def main():
    """主函数"""
    # 设置随机种子
    np.random.seed(42)

    # 导入所需模块
    import shutil
    from util.model_dataloader import FactorDataLoader

    # 保存模型和结果
    modeldir = config.modeldir
    # 删除并重新创建目录
    if os.path.exists(modeldir):
        shutil.rmtree(modeldir)  # 递归删除目录及其所有内容
    os.makedirs(modeldir)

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
        generate_features=True,
        force_recache=True,
    )

    # 创建对应类型的模型
    if prediction_type == "classification":
        model = LGBMFinanceClassifier(
            early_stopping_rounds=50,
            max_depth=5,
            num_leaves=31,
            reg_alpha=1,
            reg_lambda=0.1,
            epochs=200,  # 训练轮数/总迭代次数，控制模型训练时间和复杂度
            random_state=42,  # 随机数种子，确保结果可重现和实验一致性
            n_estimators=200,  # 决策树的数量，更多树通常提高精度但增加计算时间
            learning_rate=0.1,  # 学习率/步长，控制每次迭代的权重更新幅度，影响收敛速度
            min_child_samples=20,  # 叶节点最小样本数，防止过度分割和过拟合
            subsample=0.8,  # 样本采样比例(0-1)，每次训练使用的样本百分比，提高泛化能力
            colsample_bytree=0.8,  # 特征采样比例(0-1)，每棵树使用的特征百分比，增强模型鲁棒性
            verbose=1,  # 训练过程详细程度：-1静默，0警告，1信息，>1调试
        )

    # 获取模型训练所需数据
    X_all, y_all = data["X_all"], data["y_all"]
    # 用训练数据拆分出验证集
    X_train, X_val = data_loader.split_train_val(X_all, val_size=1 - config.train_size)
    y_train, y_val = data_loader.split_train_val(y_all, val_size=1 - config.train_size)
    X_test, y_test = data["test_data"]["X_test"], data["test_data"]["y_test"]

    # 训练模型
    logger.info("开始训练LGBMFinance模型...")
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
    # model.fit2(X_all, y_all)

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
        threshold=0.0005,
        transaction_cost=0.0005,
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
            model_name="lgbm_finance",
        )

    # 保存模型配置和结果摘要
    model_summary = {
        "model_type": "LGBMFinance",
        "prediction_type": prediction_type,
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
    with open(os.path.join(modeldir, "lgbm_finance_summary.json"), "w") as f:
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

    logger.info("LGBMFinance模型训练和评估完成!")

    return model, evaluation_results, trading_results


if __name__ == "__main__":
    main()
