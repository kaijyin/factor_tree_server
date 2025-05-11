#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
XGBFinanceModel - 基于XGBoost的金融预测模型
用于金融预测的轻量级XGBoost封装，接口与LGBMFinanceModel保持一致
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
        logging.FileHandler(f"{config.logdir}/xgb_finance_training.log"),
    ],
)
logger = logging.getLogger(__name__)


class XGBFinanceModel(BaseEstimator):
    """
    XGBFinanceModel - 基于XGBoost的金融预测模型

    针对金融市场的XGBoost模型封装，提供适合金融预测的接口和工具
    接口与LGBMFinanceModel保持一致，方便切换使用
    """

    def __init__(
        self,
        prediction_type="classification",
        epochs=100,
        early_stopping_rounds=50,
        random_state=42,
        n_estimators=500,
        learning_rate=0.1,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        gamma=0,
        verbose=1,
        **kwargs,
    ):
        """
        初始化XGBFinanceModel模型

        Args:
            prediction_type: 预测类型，'classification'或'regression'
            epochs: 训练轮数
            early_stopping_rounds: 早停轮数
            random_state: 随机数种子
            n_estimators: 树的数量
            learning_rate: 学习率
            max_depth: 树的最大深度
            min_child_weight: 最小子权重，类似于LightGBM的min_child_samples
            subsample: 样本采样比例
            colsample_bytree: 特征采样比例
            reg_alpha: L1正则化
            reg_lambda: L2正则化
            gamma: 分裂的最小损失减少，控制过拟合
            verbose: 详细输出频率
        """
        self.prediction_type = prediction_type

        # XGBoost相关参数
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
        self.verbose = verbose

        # 其他关键参数
        self.kwargs = kwargs

        # 模型相关属性
        self.model = None
        self.feature_names = None
        self.feature_importance_ = None

    def _get_xgb_params(self):
        """获取XGBoost模型参数"""
        is_classification = self.prediction_type == "classification"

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
            "early_stopping_rounds": self.early_stopping_rounds,
            "random_state": self.random_state,
            "verbosity": 1 if self.verbose > 0 else 0,
            "tree_method": "hist",  # 使用直方图算法，更快
            "use_label_encoder": False,  # 避免使用弃用的标签编码器
        }

        # 根据任务类型添加参数
        if is_classification:
            params.update(
                {
                    "objective": "multi:softproba",
                    "num_class": 3,  # 对应 -1, 0, 1
                    "eval_metric": "mlogloss",
                    "scale_pos_weight": 1,  # 可以根据类不平衡程度调整
                }
            )
        else:
            params.update({"objective": "reg:squarederror", "eval_metric": "rmse"})

        # 添加自定义参数
        params.update(self.kwargs)

        return params

    @staticmethod
    def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
        """针对不平衡分类的Focal Loss实现"""
        import tensorflow as tf

        # 确保预测值不包含极端值，防止数值问题
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        # 计算交叉熵
        cross_entropy = -y_true * tf.math.log(y_pred)

        # 应用focal loss因子
        weight = tf.pow(1.0 - y_pred, gamma) * y_true

        # 应用alpha平衡因子
        focal_loss = alpha * weight * cross_entropy

        # 返回样本的平均focal loss
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=1))

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """
        训练XGBFinance模型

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
        else:
            y_mapped = y.copy()

        # 获取XGB参数
        params = self._get_xgb_params()

        logger.info(f"开始训练XGBFinance模型...")

        # 准备验证集
        eval_sets = []
        eval_names = []
        if eval_set is not None:
            X_val, y_val = eval_set[0]
            if is_classification:
                y_val_mapped = y_val + 1
            else:
                y_val_mapped = y_val

            # 确保验证集是DataFrame
            if not isinstance(X_val, pd.DataFrame):
                X_val = pd.DataFrame(X_val, columns=self.feature_names)
            eval_set_xgb = [(X_val, y_val_mapped)]
        else:
            eval_set_xgb = None
        # 创建XGBoost模型
        if is_classification:
            self.model = xgb.XGBClassifier(
                **params,
            )
        else:
            self.model = xgb.XGBRegressor(**params)

        # 准备验证集参数
        fit_params = {
            "verbose": bool(self.verbose),
        }

        if eval_set is not None:
            fit_params["eval_set"] = eval_set_xgb

        # 添加样本权重
        if sample_weight is not None:
            fit_params["sample_weight"] = sample_weight

        # 训练模型
        self.model.fit(X, y_mapped, **fit_params)

        # 计算特征重要性
        if hasattr(self.model, "feature_importances_"):
            self.feature_importance_ = pd.Series(
                self.model.feature_importances_, index=self.feature_names
            )
        else:
            # 尝试其他方式获取特征重要性
            try:
                # 使用xgb.plot_importance的方法获取
                importance_type = "gain"
                booster = self.model.get_booster()
                importance = booster.get_score(importance_type=importance_type)

                # 转化为Series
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
            # 对于分类，获取类别预测
            pred_class = self.model.predict(X)

            # 映射回原始值(-1, 0, 1)
            pred = pred_class - 1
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
        probs = self.model.predict_proba(X)

        # 确保返回的是概率矩阵
        if len(probs.shape) == 1:
            raise ValueError("模型没有返回完整的概率矩阵")

        # 确保概率合法(非负且和为1)
        probs = np.maximum(probs, 0)  # 确保非负
        row_sums = probs.sum(axis=1)[:, np.newaxis]
        probs = probs / row_sums  # 归一化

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

        # 根据预测类型选择评估方法
        if self.prediction_type == "classification":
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
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        os.makedirs(model_dir, exist_ok=True)

        # 保存模型
        model_path = os.path.join(model_dir, "xgb_model.json")
        self.model.save_model(model_path)

        # 保存模型元数据
        meta = {
            "prediction_type": self.prediction_type,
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
            max_depth=meta["max_depth"],
            min_child_weight=meta["min_child_weight"],
            subsample=meta["subsample"],
            colsample_bytree=meta["colsample_bytree"],
            reg_alpha=meta["reg_alpha"],
            reg_lambda=meta["reg_lambda"],
            gamma=meta.get("gamma", 0),  # 兼容旧版本
        )

        # 恢复特征名称
        model_instance.feature_names = meta["feature_names"]

        # 加载模型
        model_path = os.path.join(model_dir, "xgb_model.json")
        if os.path.exists(model_path):
            # 根据任务类型创建合适的模型
            if meta["prediction_type"] == "classification":
                model_instance.model = xgb.XGBClassifier()
            else:
                model_instance.model = xgb.XGBRegressor()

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

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


class XGBFinanceRegressor(XGBFinanceModel):
    """XGB金融回归模型"""

    def __init__(self, **kwargs):
        kwargs["prediction_type"] = "regression"
        super().__init__(**kwargs)


class XGBFinanceClassifier(XGBFinanceModel):
    """XGB金融分类模型"""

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
    )

    # 创建对应类型的模型
    if prediction_type == "classification":
        model = XGBFinanceClassifier(
            early_stopping_rounds=30,
            max_depth=10,
            gamma=0.1,
        )
    else:
        model = XGBFinanceRegressor(
            early_stopping_rounds=30,
            max_depth=10,
        )

    # 获取模型训练所需数据
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # 训练模型
    logger.info("开始训练XGBFinance模型...")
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

    modeldir = os.path.join(config.modeldir, "xgboost")
    os.makedirs(modeldir, exist_ok=True)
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
            model_name="xgb_finance",
        )

    # 保存模型配置和结果摘要
    model_summary = {
        "model_type": "XGBFinance",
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
    with open(os.path.join(modeldir, "xgb_finance_summary.json"), "w") as f:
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

    logger.info("XGBFinance模型训练和评估完成!")

    return model, evaluation_results, trading_results


if __name__ == "__main__":
    main()
