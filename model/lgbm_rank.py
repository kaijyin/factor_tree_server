#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多因子LightGBM排序预测模型
从mapping文件读取因子信息，使用LightGBM预测多品种的收益率排名
重构为scikit-learn兼容的接口风格
"""

import os
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import ndcg_score
from sklearn.base import BaseEstimator
import logging
import sys
import joblib
from datetime import datetime
import warnings
import optuna

# 导入相关辅助函数
from model_helper import analyze_feature_importance
from model_dataloader import FactorDataLoader

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 忽略LightGBM的警告
warnings.filterwarnings("ignore", category=UserWarning)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lgbm_rank_model_training.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


class LGBMRankModel(BaseEstimator):
    """
    LightGBM排序模型，用于预测多品种的收益率排名
    """

    def __init__(
        self,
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
        初始化LightGBM排序预测模型

        Args:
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

    def optimize_hyperparams(self, X, y, group_info, sample_weight=None):
        """
        使用Optuna优化LightGBM排序超参数

        Args:
            X: 特征数据
            y: 目标变量（收益率）
            group_info: 分组信息，每个组包含多少样本
            sample_weight: 样本权重

        Returns:
            最优超参数字典
        """
        logger.info("开始超参数优化...")

        def objective(trial):
            # 排序任务的超参数搜索空间
            param = {
                "objective": "lambdarank",
                "metric": "ndcg",
                "eval_at": "5,10,20",  # 评估NDCG@k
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

            tscv = TimeSeriesSplit(n_splits=3)
            cv_scores = []

            # 将数据转换为DataFrame以便更容易操作
            df = pd.DataFrame(X)
            df["target"] = y
            df["group"] = np.repeat(range(len(group_info)), group_info)

            for train_idx, val_idx in tscv.split(np.unique(df["group"])):
                # 获取训练集和验证集的组索引
                train_groups = np.unique(df["group"])[train_idx]
                val_groups = np.unique(df["group"])[val_idx]

                # 根据组索引筛选数据
                train_mask = df["group"].isin(train_groups)
                val_mask = df["group"].isin(val_groups)

                X_train_cv = df[train_mask].drop(["target", "group"], axis=1).values
                y_train_cv = df[train_mask]["target"].values
                groups_train = group_info[train_groups]

                X_val_cv = df[val_mask].drop(["target", "group"], axis=1).values
                y_val_cv = df[val_mask]["target"].values
                groups_val = group_info[val_groups]

                # 获取样本权重(如果有)
                sw_train_cv = None
                if sample_weight is not None:
                    sw_train_cv = sample_weight[train_mask]

                # 创建排序模型的训练数据
                train_data = lgb.Dataset(
                    X_train_cv, label=y_train_cv, group=groups_train, weight=sw_train_cv
                )

                val_data = lgb.Dataset(
                    X_val_cv, label=y_val_cv, group=groups_val, reference=train_data
                )

                # 训练模型
                model = lgb.train(
                    param,
                    train_data,
                    num_boost_round=param["n_estimators"],
                    valid_sets=[val_data],
                    callbacks=[lgb.early_stopping(50)],
                )

                # 获取最佳迭代的NDCG@10分数
                best_score = model.best_score["valid_0"]["ndcg@10"]
                cv_scores.append(best_score)

            return np.mean(cv_scores)

        # 创建学习任务
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.optimization_trials)

        best_params = study.best_params

        # 添加排序任务特定参数
        best_params.update(
            {
                "objective": "lambdarank",
                "metric": "ndcg",
                "eval_at": "5,10,20",
                "boosting_type": "gbdt",
                "random_state": self.random_state,
            }
        )

        logger.info(f"最佳超参数: {best_params}")
        logger.info(f"最佳NDCG@10: {study.best_value:.6f}")

        self.best_params = best_params
        return best_params

    def fit(
        self,
        X,
        y,
        group_info,
        sample_weight=None,
        eval_set=None,
        optimize_hyperparams=True,
    ):
        """
        训练LightGBM排序模型

        Args:
            X: 特征数据
            y: 目标变量（收益率）
            group_info: 分组信息，指示每个组（如时间点）包含多少样本
            sample_weight: 样本权重
            eval_set: 评估集，格式为[(X_val, y_val, groups_val)]
            optimize_hyperparams: 是否进行超参数优化

        Returns:
            self: 训练好的模型实例
        """
        # 保存特征名称
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()

        # 优化超参数
        if optimize_hyperparams:
            self.best_params = self.optimize_hyperparams(
                X, y, group_info, sample_weight
            )
            params = self.best_params
        else:
            # 使用初始化时提供的参数
            params = {
                "objective": "lambdarank",
                "metric": "ndcg",
                "eval_at": "5,10,20",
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

        logger.info("开始训练LightGBM排序模型...")

        # 创建数据集
        train_data = lgb.Dataset(
            X,
            label=y,
            group=group_info,
            weight=sample_weight,
            feature_name=self.feature_names if self.feature_names else None,
        )

        # 准备评估集
        valid_data = None
        if eval_set is not None:
            X_val, y_val, groups_val = eval_set[0]  # 假设只有一个评估集
            valid_data = lgb.Dataset(
                X_val, label=y_val, group=groups_val, reference=train_data
            )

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
        使用模型进行预测（返回排序分数）

        Args:
            X: 特征数据

        Returns:
            排序分数，用于确定排名
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def evaluate(self, X, y, group_info):
        """
        评估排序模型性能

        Args:
            X: 特征数据
            y: 真实收益率
            group_info: 分组信息

        Returns:
            评估结果字典
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用fit()方法")

        # 获取预测排序分数
        y_pred = self.predict(X)

        # 初始化结果字典
        results = {}

        # 计算每个时间点的NDCG分数
        ndcg_scores = []
        ndcg5_scores = []
        ndcg10_scores = []

        # 转换为DataFrame以便分组计算
        df = pd.DataFrame({"y_true": y, "y_pred": y_pred})

        # 添加组索引
        start = 0
        group_indices = []
        for size in group_info:
            group_indices.extend([start] * size)
            start += 1
        df["group"] = group_indices

        # 对每个组计算NDCG分数
        for group_idx, group_df in df.groupby("group"):
            y_true = group_df["y_true"].values.reshape(1, -1)
            y_score = group_df["y_pred"].values.reshape(1, -1)

            # 计算不同K值的NDCG
            if len(y_true[0]) >= 5:
                ndcg5 = ndcg_score(y_true, y_score, k=5)
                ndcg5_scores.append(ndcg5)

            if len(y_true[0]) >= 10:
                ndcg10 = ndcg_score(y_true, y_score, k=10)
                ndcg10_scores.append(ndcg10)

            # 全部数据的NDCG
            ndcg = ndcg_score(y_true, y_score, k=len(y_true[0]))
            ndcg_scores.append(ndcg)

        # 计算平均NDCG分数
        results["ndcg_mean"] = np.mean(ndcg_scores)

        if ndcg5_scores:
            results["ndcg5_mean"] = np.mean(ndcg5_scores)

        if ndcg10_scores:
            results["ndcg10_mean"] = np.mean(ndcg10_scores)

        # 计算Spearman相关系数
        spearman_corrs = []
        for group_idx, group_df in df.groupby("group"):
            spearman = group_df[["y_true", "y_pred"]].corr(method="spearman").iloc[0, 1]
            spearman_corrs.append(spearman)

        results["spearman_mean"] = np.mean(spearman_corrs)

        # 记录评估结果
        logger.info(f"平均NDCG: {results['ndcg_mean']:.6f}")
        if "ndcg5_mean" in results:
            logger.info(f"平均NDCG@5: {results['ndcg5_mean']:.6f}")
        if "ndcg10_mean" in results:
            logger.info(f"平均NDCG@10: {results['ndcg10_mean']:.6f}")
        logger.info(f"平均Spearman相关系数: {results['spearman_mean']:.6f}")

        # 添加预测结果
        results["predictions"] = df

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
        model_path = os.path.join(model_dir, "lgbm_rank_model.txt")
        self.model.save_model(model_path)

        # 保存模型元数据
        meta = {
            "prediction_type": "rank",
            "params": self.best_params if self.best_params else self.get_params(),
            "feature_names": self.feature_names,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(os.path.join(model_dir, "rank_model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        # 保存特征重要性
        if self.feature_importance_ is not None and self.feature_names is not None:
            importance_df = pd.DataFrame(
                {"Feature": self.feature_names, "Importance": self.feature_importance_}
            )
            importance_df = importance_df.sort_values("Importance", ascending=False)
            importance_df.to_csv(
                os.path.join(model_dir, "rank_feature_importance.csv"), index=False
            )

        # 保存特征名称和缩放器(如果有)
        if self.feature_names:
            joblib.dump(
                self.feature_names, os.path.join(model_dir, "rank_feature_names.pkl")
            )

        if hasattr(self, "scaler") and self.scaler is not None:
            joblib.dump(self.scaler, os.path.join(model_dir, "rank_feature_scaler.pkl"))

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
        with open(os.path.join(model_dir, "rank_model_metadata.json"), "r") as f:
            meta = json.load(f)

        # 创建模型实例
        model_instance = cls()

        # 加载LightGBM模型
        model_instance.model = lgb.Booster(
            model_file=os.path.join(model_dir, "lgbm_rank_model.txt")
        )

        # 恢复参数和特征名称
        model_instance.best_params = meta.get("params")
        model_instance.feature_names = meta.get("feature_names")

        # 加载特征缩放器(如果存在)
        scaler_path = os.path.join(model_dir, "rank_feature_scaler.pkl")
        if os.path.exists(scaler_path):
            model_instance.scaler = joblib.load(scaler_path)

        logger.info(f"从 {model_dir} 加载模型成功")
        return model_instance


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

    # 准备模型数据
    # 注意：这里需要修改FactorDataLoader来处理排序任务的数据
    # 这个函数需要返回每个时间点的多个品种数据
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        prediction_type="regression",  # 使用回归数据用于排序任务
        force_recache=True,
    )

    # 构建排序任务所需的分组信息
    # 这里假设数据已经按时间点分组，我们需要提取每个时间点包含的样本数
    # 例如：[5, 5, 5, 5]表示有4个时间点，每个时间点有5个样本（不同品种）

    # 从数据中提取时间点信息
    timestamps = data["timestamp"]
    unique_times = np.unique(timestamps)

    group_info = []
    for time in unique_times:
        group_size = np.sum(timestamps == time)
        group_info.append(group_size)

    group_info = np.array(group_info)

    # 创建排序模型
    model = LGBMRankModel(optimization_trials=15)

    # 获取模型训练所需数据
    X_train, y_train = data["X_train"], data["y_train_regression"]
    X_val, y_val = data["X_val"], data["y_val_regression"]
    X_test, y_test = data["X_test"], data["y_test_regression"]

    # 提取训练集、验证集和测试集的分组信息
    # 这里需要根据数据集的划分方式获取对应的分组信息
    train_timestamps = data["train_df"]["timestamp"].values
    val_timestamps = data["val_df"]["timestamp"].values
    test_timestamps = data["test_df"]["timestamp"].values

    # 计算每个时间点在每个数据集中的样本数
    train_groups = []
    for time in np.unique(train_timestamps):
        train_groups.append(np.sum(train_timestamps == time))
    train_groups = np.array(train_groups)

    val_groups = []
    for time in np.unique(val_timestamps):
        val_groups.append(np.sum(val_timestamps == time))
    val_groups = np.array(val_groups)

    test_groups = []
    for time in np.unique(test_timestamps):
        test_groups.append(np.sum(test_timestamps == time))
    test_groups = np.array(test_groups)

    # 保存特征名和缩放器
    model.feature_names = data["feature_names"]
    model.scaler = data["scaler"]

    # 训练模型（包含超参数优化）
    model.fit(
        X_train,
        y_train,
        group_info=train_groups,
        eval_set=[(X_val, y_val, val_groups)],
        optimize_hyperparams=True,
    )

    # 评估模型
    evaluation_results = model.evaluate(X_test, y_test, group_info=test_groups)

    # 分析特征重要性
    feature_importance, _ = analyze_feature_importance(
        model.model, data["feature_names"]
    )

    # 保存模型和结果
    model.save(config.logdir)

    # 保存模型配置和结果
    model_summary = {
        "model_config": model.best_params,
        "evaluation_results": {
            "ndcg_mean": float(evaluation_results["ndcg_mean"]),
            "spearman_mean": float(evaluation_results["spearman_mean"]),
        },
        "top_factors": feature_importance["Feature"].tolist()[:20],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if "ndcg5_mean" in evaluation_results:
        model_summary["evaluation_results"]["ndcg5_mean"] = float(
            evaluation_results["ndcg5_mean"]
        )
    if "ndcg10_mean" in evaluation_results:
        model_summary["evaluation_results"]["ndcg10_mean"] = float(
            evaluation_results["ndcg10_mean"]
        )

    # 保存结果摘要
    with open(os.path.join(config.logdir, "lgbm_rank_results_summary.json"), "w") as f:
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
    logger.info("LightGBM排序模型训练和评估完成!")

    return model, evaluation_results


if __name__ == "__main__":
    main()
