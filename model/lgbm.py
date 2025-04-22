#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多因子LightGBM预测模型
从mapping文件读取因子信息，使用LightGBM预测未来收益率
"""

import os
import json
import pandas as pd
import pickle
import numpy as np
import lightgbm as lgb
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import logging
from typing import List, Dict, Tuple, Optional
import sys
from tqdm import tqdm
import joblib
from datetime import datetime
import warnings

from model_helper import (
    analyze_feature_importance,
    plot_prediction_vs_actual,
    evaluate_trading_strategy,
)
from factor_dataloader import FactorDataLoader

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


def optimize_lgbm_hyperparams(data: dict, random_state: int = 42, n_trials: int = 20):
    """
    使用Optuna优化LightGBM超参数
    """
    import optuna
    from optuna.integration import LightGBMTunerCV

    # 确定是回归还是分类任务
    is_classification = data["prediction_type"] == "classification"
    logger.info(f"开始超参数优化... (预测类型: {data['prediction_type']})")

    # 定义目标函数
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
            "random_state": random_state,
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

        for train_idx, val_idx in tscv.split(data["X_train"]):
            # 检查X_train的类型并使用适当的索引方法
            if isinstance(data["X_train"], pd.DataFrame):
                X_train_cv = data["X_train"].iloc[train_idx]
                X_val_cv = data["X_train"].iloc[val_idx]
            else:
                X_train_cv = data["X_train"][train_idx]
                X_val_cv = data["X_train"][val_idx]

            # 同样处理y_train
            if isinstance(data["y_train"], pd.Series):
                y_train_cv = data["y_train"].iloc[train_idx]
                y_val_cv = data["y_train"].iloc[val_idx]
            else:
                y_train_cv = data["y_train"][train_idx]
                y_val_cv = data["y_train"][val_idx]

            # 对分类标签进行处理 (-1,0,1) -> (0,1,2)
            if is_classification:
                y_train_cv = y_train_cv + 1
                y_val_cv = y_val_cv + 1

            model = (
                lgb.LGBMRegressor(**param)
                if not is_classification
                else lgb.LGBMClassifier(**param)
            )
            # 训练模型
            model.fit(
                X_train_cv,
                y_train_cv,
                eval_set=[(X_val_cv, y_val_cv)],
                eval_metric="rmse" if not is_classification else "multi_logloss",
                callbacks=[lgb.early_stopping(50)],
            )

            # 计算验证集得分
            if is_classification:
                # 分类任务使用对数损失
                from sklearn.metrics import log_loss

                y_pred_proba = model.predict_proba(X_val_cv)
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
    # 因为scores是负值，所以我们需要最大化它
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params

    # 添加任务特定的最佳参数
    if is_classification:
        best_params.update(
            {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss"}
        )
    else:
        best_params.update({"objective": "regression", "metric": "rmse"})

    best_params["boosting_type"] = "gbdt"
    best_params["random_state"] = random_state

    logger.info(f"最佳超参数: {best_params}")
    if is_classification:
        logger.info(f"最佳分类对数损失: {-study.best_value:.6f}")
    else:
        logger.info(f"最佳RMSE: {-study.best_value:.6f}")

    return best_params


def train_lgbm_model(data: dict, params: dict = None, save_model: bool = True):
    """
    训练LightGBM模型，支持回归和分类任务

    Args:
        data: 准备好的数据字典
        params: LightGBM参数字典，如果为None则使用默认参数
        save_model: 是否保存模型

    Returns:
        训练好的LightGBM模型和结果字典
    """
    # 确定是回归还是分类任务
    is_classification = data["prediction_type"] == "classification"

    # 如果没有提供参数，使用默认参数
    if params is None:
        if is_classification:
            params = {
                "objective": "multiclass",
                "num_class": 3,  # -1, 0, 1 三个类别
                "metric": "multi_logloss",
                "boosting_type": "gbdt",
                "n_estimators": 500,
                "learning_rate": 0.05,
                "num_leaves": 50,
                "max_depth": 8,
                "min_child_samples": 30,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "random_state": 42,
            }
        else:
            params = {
                "objective": "regression",
                "metric": "rmse",
                "boosting_type": "gbdt",
                "n_estimators": 500,
                "learning_rate": 0.05,
                "num_leaves": 50,
                "max_depth": 8,
                "min_child_samples": 30,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "random_state": 42,
            }

    logger.info(f"开始训练LightGBM模型... (类型: {data['prediction_type']})")
    logger.info(f"模型参数: {params}")

    # 选择对应任务的标签
    y_train = data[f"y_train_{data['prediction_type']}"]
    y_val = data[f"y_val_{data['prediction_type']}"]
    y_test = data[f"y_test_{data['prediction_type']}"]

    # 训练前，对分类任务的标签进行处理 (-1,0,1) -> (0,1,2)
    if is_classification:
        y_train_mapped = y_train + 1
        y_val_mapped = y_val + 1
    else:
        y_train_mapped = y_train
        y_val_mapped = y_val

    # 创建数据集
    train_data = lgb.Dataset(
        data["X_train"], label=y_train_mapped, feature_name=data["feature_names"]
    )
    valid_data = lgb.Dataset(data["X_val"], label=y_val_mapped, reference=train_data)

    # 训练模型
    callbacks = [lgb.early_stopping(50), lgb.log_evaluation(100)]
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[valid_data],
        callbacks=callbacks,
    )

    # 在测试集上评估模型
    if is_classification:
        # 分类任务：预测类别概率
        y_pred_proba = model.predict(data["X_test"], num_iteration=model.best_iteration)
        # 获取预测类别（0,1,2）
        y_pred_class = np.argmax(y_pred_proba, axis=1)
        # 训练后,预测结果需映射回原始交易信号（-1,0,1）
        y_pred = y_pred_class - 1

        # 计算分类评估指标
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
        )

        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)

        logger.info(f"测试集准确率: {accuracy:.6f}")
        logger.info(f"分类报告:\n{report}")
        logger.info(f"混淆矩阵:\n{conf_matrix}")

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame(
            {
                "actual": y_test,
                "predicted": y_pred,
                # 原始收益率信息
                "actual_return": data["actual_return"],
                "prob_class_0": y_pred_proba[:, 0],  # 对应于原始标签-1
                "prob_class_1": y_pred_proba[:, 1],  # 对应于原始标签0
                "prob_class_2": y_pred_proba[:, 2],  # 对应于原始标签1
            }
        )

        results = {
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": conf_matrix,
            "test_predictions": test_predictions,
            "feature_importance": model.feature_importance(importance_type="gain"),
        }

    else:
        # 回归任务：预测数值
        y_pred = model.predict(data["X_test"], num_iteration=model.best_iteration)

        y_pred_clean = y_pred
        y_test_clean = y_test

        # 计算回归评估指标
        rmse = np.sqrt(mean_squared_error(y_test_clean, y_pred_clean))
        r2 = r2_score(y_test_clean, y_pred_clean)
        ic = (
            np.corrcoef(y_pred_clean, y_test_clean)[0, 1]
            if len(y_test_clean) > 1
            else 0
        )

        logger.info(f"测试集RMSE: {rmse:.6f}")
        logger.info(f"测试集R²: {r2:.6f}")
        logger.info(f"测试集IC: {ic:.6f}")

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame(
            {
                "actual": y_test,
                "predicted": y_pred,
            }
        )

        results = {
            "rmse": rmse,
            "r2": r2,
            "ic": ic,
            "test_predictions": test_predictions,
            "feature_importance": model.feature_importance(importance_type="gain"),
        }

    # 保存模型
    if save_model:
        # 确保目录存在
        os.makedirs(config.logdir, exist_ok=True)
        model_path = os.path.join(config.logdir, "best_lgbm_model.txt")
        model.save_model(model_path)
        logger.info(f"模型已保存到: {model_path}")
        # 保存特征名称和缩放器
        joblib.dump(
            data["feature_names"], os.path.join(config.logdir, "feature_names.pkl")
        )
        joblib.dump(data["scaler"], os.path.join(config.logdir, "feature_scaler.pkl"))
        logger.info("特征名称和标准化器已保存")

    return model, results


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

    # 添加命令行参数或配置项用于选择模型类型
    prediction_type = "classification"  # 或 "regression"
    classification_threshold = 0.005  # 分类阈值

    # 准备模型数据
    data, used_factors = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,  # 传递预测类型
        classification_threshold=classification_threshold,  # 传递阈值
    )

    # best_params = optimize_lgbm_hyperparams(data, n_trials=15)

    best_params = {
        "n_estimators": 861,
        "learning_rate": 0.2968416024387808,
        "num_leaves": 20,
        "max_depth": 7,
        "min_child_samples": 10,
        "subsample": 0.6586384270204502,
        "colsample_bytree": 0.5781030666140657,
        "reg_alpha": 0.050795541967692286,
        "reg_lambda": 1.4654079902028414,
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "random_state": 42,
    }

    # 训练模型
    model, results = train_lgbm_model(data, params=best_params)

    # 分析特征重要性
    feature_importance, factor_group_importance = analyze_feature_importance(
        model, data["feature_names"]
    )

    # 评估交易策略
    trading_results = evaluate_trading_strategy(
        prediction_df=results["test_predictions"],
        threshold=0.0005,  # 设置阈值
        transaction_cost=0.0005,  # 设置交易成本
        prediction_type=prediction_type,  # 传递预测类型
    )

    # 绘制预测vs实际对比图
    plot_prediction_vs_actual(results["test_predictions"])

    # 保存模型配置和结果
    model_summary = {
        "model_config": best_params,
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "strategy_return": float(trading_results["strategy_return"]),
            "strategy_return_net": float(trading_results["strategy_return_net"]),
            "strategy_sharpe": float(trading_results["strategy_sharpe"]),
            "strategy_sharpe_net": float(trading_results["strategy_sharpe_net"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
        },
        "top_factors": feature_importance["Feature"].tolist()[:20],
        "used_factors": used_factors,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 根据预测类型添加不同的性能指标
    if prediction_type == "classification":
        model_summary["performance"] = {
            "accuracy": float(results["accuracy"]),
            "confusion_matrix": str(
                results["confusion_matrix"]
            ),  # 转为字符串以便JSON序列化
        }
    else:  # regression
        model_summary["performance"] = {
            "rmse": float(results["rmse"]),
            "r2": float(results["r2"]),
            "ic": float(results["ic"]),
        }

    # 保存结果摘要
    with open(os.path.join(config.logdir, "lgbm_results_summary.json"), "w") as f:
        # 使用自定义默认转换器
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

    # 返回模型和结果
    return model, results, trading_results, used_factors


if __name__ == "__main__":
    main()
