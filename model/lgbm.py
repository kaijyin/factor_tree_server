#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多因子LightGBM预测模型
从mapping文件读取因子信息，使用LightGBM预测未来收益率
重构为scikit-learn兼容的接口风格
"""

import os
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
import logging
import sys
import joblib
from datetime import datetime
import warnings
import optuna

from model_helper import (
    analyze_feature_importance,
    plot_singnal,
    evaluate_trading_strategy,
    evaluate_classification_trading_strategy,
)
from model_dataloader import FactorDataLoader

# 忽略LightGBM的警告
warnings.filterwarnings("ignore", category=UserWarning)

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lgbm_model_training.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


class LGBMFinanceModel(BaseEstimator):
    """
    LightGBM金融预测模型基类，兼容scikit-learn接口
    """

    def __init__(
        self,
        prediction_type="classification",
        optimization_trials=20,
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
        early_stopping_rounds=50,
        verbose=100,
    ):
        """
        初始化LightGBM金融预测模型

        Args:
            prediction_type: 预测类型，'classification'或'regression'
            optimization_trials: 超参数优化的尝试次数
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
            early_stopping_rounds: 早停轮数
            verbose: 详细输出频率
        """
        self.prediction_type = prediction_type
        self.optimization_trials = optimization_trials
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
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose

        # 模型相关属性
        self.model = None
        self.feature_names = None
        self.scaler = None
        self.best_params = None
        self.feature_importance_ = None

    def optimize_hyperparams(self, X, y, sample_weight=None):
        """
        使用Optuna优化LightGBM超参数

        Args:
            X: 特征数据
            y: 目标变量
            sample_weight: 样本权重

        Returns:
            最优超参数字典
        """
        is_classification = self.prediction_type == "classification"
        logger.info(f"开始超参数优化... (预测类型: {self.prediction_type})")

        def objective(trial):
            # 共享的超参数搜索空间
            param = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "num_leaves": trial.suggest_int("num_leaves", 20, 150),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
                "random_state": self.random_state,
                "verbose": -1,
            }

            # 任务特定的参数
            if is_classification:
                param.update(
                    {
                        "objective": "multiclass",
                        "num_class": 3,  # -1, 0, 1 三个类别
                        "metric": "multi_logloss",
                    }
                )
            else:
                param.update({"objective": "regression", "metric": "rmse"})

            tscv = TimeSeriesSplit(n_splits=3)
            cv_scores = []

            # 对分类标签进行处理 (-1,0,1) -> (0,1,2)
            y_mapped = y + 1 if is_classification else y

            for train_idx, val_idx in tscv.split(X):
                # 获取CV划分的数据
                X_train_cv = X[train_idx]
                X_val_cv = X[val_idx]
                y_train_cv = y_mapped[train_idx]
                y_val_cv = y_mapped[val_idx]

                # 获取样本权重(如果有)
                sw_train_cv = None
                if sample_weight is not None:
                    sw_train_cv = sample_weight[train_idx]

                # 创建模型
                model = (
                    lgb.LGBMRegressor(**param)
                    if not is_classification
                    else lgb.LGBMClassifier(**param)
                )

                # 训练模型
                model.fit(
                    X_train_cv,
                    y_train_cv,
                    sample_weight=sw_train_cv,
                    eval_set=[(X_val_cv, y_val_cv)],
                    eval_metric="rmse" if not is_classification else "multi_logloss",
                    callbacks=[lgb.early_stopping(50)],
                )

                # 计算验证集得分
                if is_classification:
                    # 分类任务使用对数损失
                    y_pred_proba = model.predict_proba(X_val_cv)
                    from sklearn.metrics import log_loss

                    score = -log_loss(
                        y_val_cv, y_pred_proba
                    )  # 取负值，因为optuna最大化目标
                else:
                    # 回归任务使用RMSE
                    y_pred = model.predict(X_val_cv)
                    score = -np.sqrt(
                        mean_squared_error(y_val_cv, y_pred)
                    )  # 取负值，因为optuna最大化目标

                cv_scores.append(score)

            return np.mean(cv_scores)

        # 创建学习任务
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.optimization_trials)

        best_params = study.best_params

        # 添加任务特定的最佳参数
        if is_classification:
            best_params.update(
                {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss"}
            )
        else:
            best_params.update({"objective": "regression", "metric": "rmse"})

        best_params["boosting_type"] = "gbdt"
        best_params["random_state"] = self.random_state

        logger.info(f"最佳超参数: {best_params}")
        if is_classification:
            logger.info(f"最佳分类对数损失: {-study.best_value:.6f}")
        else:
            logger.info(f"最佳RMSE: {-study.best_value:.6f}")

        self.best_params = best_params
        return best_params

    def fit(self, X, y, sample_weight=None, eval_set=None, optimize_hyperparams=True):
        """
        训练LightGBM模型，支持超参数优化

        Args:
            X: 特征数据
            y: 目标变量
            sample_weight: 样本权重
            eval_set: 评估集
            optimize_hyperparams: 是否进行超参数优化

        Returns:
            self: 训练好的模型实例
        """
        is_classification = self.prediction_type == "classification"

        # 保存特征名称
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()

        # 优化超参数
        if optimize_hyperparams:
            self.best_params = self.optimize_hyperparams(X, y, sample_weight)
            params = self.best_params
            # {
            #     "n_estimators": 684,
            #     "learning_rate": 0.0588504931025277,
            #     "num_leaves": 20,
            #     "max_depth": 12,
            #     "min_child_samples": 72,
            #     "subsample": 0.7820389007184249,
            #     "colsample_bytree": 0.8969036846477706,
            #     "reg_alpha": 0.08269360640659228,
            #     "reg_lambda": 0.15971933577688913,
            #     "objective": "multiclass",
            #     "num_class": 3,
            #     "metric": "multi_logloss",
            #     "boosting_type": "gbdt",
            #     "random_state": 42,
            # }
        else:
            # 使用初始化时提供的参数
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
                "verbose": -1,
            }

            # 添加任务特定参数
            if is_classification:
                params.update(
                    {
                        "objective": "multiclass",
                        "num_class": 3,
                        "metric": "multi_logloss",
                    }
                )
            else:
                params.update({"objective": "regression", "metric": "rmse"})

        logger.info(f"开始训练LightGBM模型... (类型: {self.prediction_type})")

        # 对分类标签进行处理 (-1,0,1) -> (0,1,2)
        y_mapped = y + 1 if is_classification else y

        # TODO:使用f1_score作为评估指标
        # 如果没有提供权重，可以基于类别不平衡生成权重
        if sample_weight is None and is_classification:
            class_counts = np.bincount(y_mapped)
            class_weights = {
                i: len(y_mapped) / (3 * count) for i, count in enumerate(class_counts)
            }
            sample_weight = np.ones(len(y_mapped))
            for class_idx, weight in class_weights.items():
                sample_weight[y_mapped == class_idx] = weight

        # 创建数据集
        train_data = lgb.Dataset(
            X,
            label=y_mapped,
            weight=sample_weight,
            feature_name=self.feature_names if self.feature_names else None,
        )

        # 准备评估集
        valid_data = None
        if eval_set is not None:
            X_val, y_val = eval_set[0]  # 假设只有一个评估集
            y_val_mapped = y_val + 1 if is_classification else y_val
            valid_data = lgb.Dataset(X_val, label=y_val_mapped, reference=train_data)

        # 训练模型
        callbacks = [
            lgb.early_stopping(self.early_stopping_rounds),
            lgb.log_evaluation(self.verbose),
        ]

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=params.get("n_estimators", 1000),
            valid_sets=[valid_data] if valid_data else None,
            callbacks=callbacks,
        )

        # 记录特征重要性
        self.feature_importance_ = self.model.feature_importance(importance_type="gain")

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
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        is_classification = self.prediction_type == "classification"

        if is_classification:
            # 分类任务：预测类别概率
            raw_probs = self.model.predict(X, num_iteration=self.model.best_iteration)
            # 获取预测类别（0,1,2）
            pred_class = np.argmax(raw_probs, axis=1)
            # 映射回原始信号（-1,0,1）
            return pred_class - 1
        else:
            # 回归任务：预测数值
            return self.model.predict(X, num_iteration=self.model.best_iteration)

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

        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def evaluate(self, X, y):
        """
        评估模型性能

        Args:
            X: 特征数据
            y: 真实标签

        Returns:
            评估结果字典
        """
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
            probs = self.predict_proba(X)
            test_predictions["prob_class_0"] = probs[:, 0]  # 对应原始标签-1
            test_predictions["prob_class_1"] = probs[:, 1]  # 对应原始标签0
            test_predictions["prob_class_2"] = probs[:, 2]  # 对应原始标签1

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
            timestamps: 时间戳
            threshold: 交易信号阈值
            transaction_cost: 交易成本

        Returns:
            交易评估结果
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        pred_df["actual_return"] = actual_return
        pred_df["actual_close"] = actual_close
        pred_df["timestamp"] = timestamp

        # 评估交易策略
        trading_results = evaluate_trading_strategy(
            prediction_df=pred_df,
            threshold=threshold,
            transaction_cost=transaction_cost,
            prediction_type=self.prediction_type,
        )
        # trading_results = evaluate_classification_trading_strategy(
        #     prediction_df=pred_df,
        #     transaction_cost=transaction_cost,
        # )

        plot_singnal(prediction_df=pred_df)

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
            "params": self.best_params if self.best_params else self.get_params(),
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        # 如果有特征重要性，保存它
        if self.feature_importance_ is not None and self.feature_names is not None:
            importance_df = pd.DataFrame(
                {"Feature": self.feature_names, "Importance": self.feature_importance_}
            )
            importance_df.to_csv(
                os.path.join(model_dir, "feature_importance.csv"), index=False
            )

        # 保存特征名称和缩放器(如果有)
        if self.feature_names:
            joblib.dump(
                self.feature_names, os.path.join(model_dir, "feature_names.pkl")
            )

        if hasattr(self, "scaler") and self.scaler is not None:
            joblib.dump(self.scaler, os.path.join(model_dir, "feature_scaler.pkl"))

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
        model_instance = cls(prediction_type=meta["prediction_type"])

        # 加载LightGBM模型
        model_instance.model = lgb.Booster(
            model_file=os.path.join(model_dir, "lgbm_model.txt")
        )

        # 恢复参数和特征名称
        model_instance.best_params = meta.get("params")
        model_instance.feature_names = meta.get("feature_names")

        # 加载特征缩放器(如果存在)
        scaler_path = os.path.join(model_dir, "feature_scaler.pkl")
        if os.path.exists(scaler_path):
            model_instance.scaler = joblib.load(scaler_path)

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


class LGBMRegressorModel(LGBMFinanceModel, RegressorMixin):
    """LightGBM回归模型，用于金融时间序列预测"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "regression"
        super().__init__(**kwargs)


class LGBMClassifierModel(LGBMFinanceModel, ClassifierMixin):
    """LightGBM分类模型，用于金融时间序列预测"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "classification"
        super().__init__(**kwargs)


def main():
    """主函数"""
    # 设置随机种子
    np.random.seed(42)

    # 加载数据
    data_loader = FactorDataLoader(
        start_date=config.train_start_date,
        end_date=config.train_end_date,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    # 读取filtered_features.csv获取有效因子
    try:
        df = pd.read_csv(config.filtered_features_file_path)
        # 过滤掉标记为删除的因子
        if "delete" in df.columns:
            factors_to_use = df[df["delete"] == False]["expression"].tolist()
        else:
            factors_to_use = df["expression"].tolist()
        logger.info(f"从filtered_features.csv加载了 {len(factors_to_use)} 个有效因子")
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
        # force_recache=True,
        classification_threshold=classification_threshold,
        classification_tolerance=classification_tolerance,
    )

    # 创建对应类型的模型
    if prediction_type == "classification":
        model = LGBMClassifierModel(optimization_trials=15)
    else:
        model = LGBMRegressorModel(optimization_trials=15)

    # 获取模型训练所需数据
    X_train, y_train = data["X_train"], data[f"y_train_{prediction_type}"]
    X_val, y_val = data["X_val"], data[f"y_val_{prediction_type}"]
    X_test, y_test = data["X_test"], data[f"y_test_{prediction_type}"]

    # 保存特征名和缩放器
    model.feature_names = data["feature_names"]
    model.scaler = data["scaler"]

    # 训练模型（包含超参数优化）
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], optimize_hyperparams=True)

    # 评估模型
    evaluation_results = model.evaluate(
        X_test,
        y_test,
    )

    # 分析特征重要性
    feature_importance, _ = analyze_feature_importance(
        model.model, data["feature_names"]
    )

    # 评估交易策略
    trading_results = model.evaluate_trading(
        pred_df=evaluation_results["test_predictions"],
        actual_return=data["actual_return"],
        actual_close=data["actual_close"],
        timestamp=data["timestamp"],
        threshold=0.0005,
        transaction_cost=0.0005,
    )

    # 保存模型和结果
    model.save(config.logdir)

    # 保存模型配置和结果
    model_summary = {
        "model_config": model.best_params,
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "strategy_sharpe": float(trading_results["strategy_sharpe"]),
            "strategy_sharpe_net": float(trading_results["strategy_sharpe_net"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
        },
        "top_factors": feature_importance["Feature"].tolist()[:20],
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
    with open(os.path.join(config.logdir, "lgbm_results_summary.json"), "w") as f:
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
                    else x.tolist() if isinstance(x, np.ndarray) else x
                )
            ),
        )
    logger.info("LightGBM模型训练和评估完成!")

    return model, evaluation_results, trading_results


if __name__ == "__main__":
    main()
