#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用已训练的LightGBM模型在指定时间段进行交易评估
"""

import os
import json
import pandas as pd
import numpy as np
from lgbm import LGBMFinanceModel, LGBMClassifierModel, LGBMRegressorModel
import matplotlib.pyplot as plt
import logging
import sys
import joblib
from datetime import datetime
import warnings

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 导入辅助函数
from model_helper import evaluate_trading_strategy, plot_prediction_vs_actual
from model_dataloader import FactorDataLoader

# 忽略警告
warnings.filterwarnings("ignore", category=UserWarning)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lgbm_model_eval.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def load_model_and_metadata():
    """
    加载已保存的模型和相关元数据

    Returns:
        tuple: (model, feature_names, scaler, prediction_type, used_factors)
            - model: 加载的LightGBM模型
            - feature_names: 模型使用的特征名称列表
            - scaler: 特征标准化缩放器
            - prediction_type: 预测类型 ('classification' 或 'regression')
            - used_factors: 用于训练模型的因子列表
    """
    model_dir = os.path.join(config.logdir)
    logger.info(f"从 {model_dir} 加载模型...")

    # 加载模型元数据文件，确认预测类型
    with open(os.path.join(model_dir, "model_metadata.json"), "r") as f:
        metadata = json.load(f)

    prediction_type = metadata.get("prediction_type", "classification")

    # 根据预测类型选择正确的模型类
    model_class = (
        LGBMClassifierModel
        if prediction_type == "classification"
        else LGBMRegressorModel
    )

    # 使用类方法加载模型
    model = model_class.load(model_dir)

    # 获取特征名称和缩放器
    feature_names = model.feature_names
    scaler = model.scaler

    # 加载使用的因子列表
    try:
        factors_df = pd.read_csv(config.filtered_features_file_path)
        # 过滤掉标记为删除的因子
        if "delete" in factors_df.columns:
            used_factors = factors_df[factors_df["delete"] == False][
                "expression"
            ].tolist()
        else:
            used_factors = factors_df["expression"].tolist()
        logger.info(f"加载了 {len(used_factors)} 个因子用于评估")
    except Exception as e:
        logger.warning(f"无法加载因子列表: {e}，将使用所有可用因子")
        used_factors = None

    logger.info(f"模型加载成功: {prediction_type} 类型, {len(feature_names)} 个特征")

    return model, feature_names, scaler, prediction_type, used_factors


def evaluate_model_trading():
    """
    加载模型并在新的时间段评估交易表现

    Returns:
        dict: 评估结果
    """
    # 加载模型和元数据
    model, feature_names, scaler, prediction_type, used_factors = (
        load_model_and_metadata()
    )

    logger.info(
        f"开始在新时间段评估模型交易表现... ({config.eval_start_date} 到 {config.eval_end_date})"
    )

    # 加载评估数据
    data_loader = FactorDataLoader(
        start_date=config.eval_start_date,
        end_date=config.eval_end_date,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    # 准备模型评估数据 - 使用与训练相同的因子和预处理
    eval_data = data_loader.prepare_eval_data(
        factors_to_use=used_factors,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        scaler=scaler,
        classification_threshold=config.min_return,
        force_recache=True,
    )

    X_eval = eval_data["X_eval"]
    y_true = eval_data[f"y_eval"]

    # 进行预测
    if prediction_type == "classification":
        # 分类模型预测
        y_pred = model.predict(X_eval)

        # 创建预测结果DataFrame
        predictions_df = pd.DataFrame(
            {
                "actual": y_true,
                "predicted": y_pred,
                "actual_return": eval_data["actual_return"],
            }
        )

        # 计算分类指标
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
        )

        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred)
        conf_matrix = confusion_matrix(y_true, y_pred)

        logger.info(f"评估集准确率: {accuracy:.6f}")
        logger.info(f"分类报告:\n{report}")
        logger.info(f"混淆矩阵:\n{conf_matrix}")

        performance_metrics = {
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": conf_matrix,
        }

    else:
        # 回归模型预测
        y_pred = model.predict(X_eval)

        # 创建预测结果DataFrame
        predictions_df = pd.DataFrame(
            {
                "actual": y_true,
                "predicted": y_pred,
                "actual_return": eval_data["actual_return"],
            }
        )

        # 计算回归指标
        from sklearn.metrics import mean_squared_error, r2_score

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        ic = np.corrcoef(y_pred, y_true)[0, 1] if len(y_true) > 1 else 0

        logger.info(f"评估集RMSE: {rmse:.6f}")
        logger.info(f"评估集R²: {r2:.6f}")
        logger.info(f"评估集IC: {ic:.6f}")

        performance_metrics = {
            "rmse": rmse,
            "r2": r2,
            "ic": ic,
        }
    # 加上timestamp列，方便分析
    predictions_df["timestamp"] = eval_data["timestamp"]

    # 评估交易策略
    trading_results = evaluate_trading_strategy(
        prediction_df=predictions_df,
        threshold=0.0005,  # 交易阈值
        transaction_cost=0.0005,  # 交易成本
        prediction_type=prediction_type,
    )

    # 可视化预测结果
    plot_prediction_vs_actual(predictions_df)

    # 保存评估结果摘要
    evaluation_summary = {
        "evaluation_period": {
            "start_date": config.eval_start_date,
            "end_date": config.eval_end_date,
        },
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "strategy_return": float(trading_results["strategy_return"]),
            "strategy_return_net": float(trading_results["strategy_return_net"]),
            "strategy_sharpe": float(trading_results["strategy_sharpe"]),
            "strategy_sharpe_net": float(trading_results["strategy_sharpe_net"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
        },
        "prediction_type": prediction_type,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 添加特定于预测类型的性能指标
    if prediction_type == "classification":
        evaluation_summary["performance"] = {
            "accuracy": float(accuracy),
        }
    else:
        evaluation_summary["performance"] = {
            "rmse": float(rmse),
            "r2": float(r2),
            "ic": float(ic),
        }

    with open(os.path.join(config.logdir, "lgbm_eval_summary.json"), "w") as f:
        json.dump(
            evaluation_summary,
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

    return trading_results, predictions_df, performance_metrics


if __name__ == "__main__":
    try:
        trading_results, predictions, metrics = evaluate_model_trading()

    except Exception as e:
        logger.error(f"评估过程中出现错误: {e}")
        import traceback

        logger.error(traceback.format_exc())
