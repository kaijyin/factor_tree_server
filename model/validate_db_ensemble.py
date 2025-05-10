#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用已训练的Double Ensemble模型在指定时间段进行交易评估
"""

import os
import json
import pandas as pd
import numpy as np
from double_ensemble import (
    DoubleEnsembleLGBM,
    DoubleEnsembleClassifier,
    DoubleEnsembleRegressor,
)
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
from util.model_helper import (
    evaluate_trading_strategy,
    evaluate_classification_trading_strategy,
    plot_singnal,
)
from util.model_dataloader import FactorDataLoader

# 忽略警告
warnings.filterwarnings("ignore", category=UserWarning)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/double_ensemble_eval.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def load_model_and_metadata():
    """
    加载已保存的Double Ensemble模型和相关元数据

    Returns:
        tuple: (model, feature_names, prediction_type, used_factors)
            - model: 加载的Double Ensemble模型
            - feature_names: 模型使用的特征名称列表
            - prediction_type: 预测类型 ('classification' 或 'regression')
            - used_factors: 用于训练模型的因子列表
    """
    model_dir = os.path.join(config.modeldir)
    logger.info(f"从 {model_dir} 加载Double Ensemble模型...")

    # 加载模型元数据文件，确认预测类型
    with open(os.path.join(model_dir, "model_metadata.json"), "r") as f:
        metadata = json.load(f)

    prediction_type = metadata.get("prediction_type", "classification")

    # 根据预测类型选择正确的模型类
    model_class = (
        DoubleEnsembleClassifier
        if prediction_type == "classification"
        else DoubleEnsembleRegressor
    )

    # 使用类方法加载模型
    model = model_class.load(model_dir)

    # 获取特征名称
    feature_names = model.feature_names

    # 加载使用的因子列表
    try:
        factors_df = pd.read_csv(config.gen_normalized_features_file_path)
        # 过滤掉标记为删除的因子
        if config.filter_deleted and "delete" in factors_df.columns:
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

    return model, feature_names, prediction_type, used_factors


def evaluate_model_trading():
    """
    加载Double Ensemble模型并在新的时间段评估交易表现

    Returns:
        dict: 评估结果
    """
    # 加载模型和元数据
    model, feature_names, prediction_type, used_factors = load_model_and_metadata()

    logger.info(
        f"开始在新时间段评估Double Ensemble模型交易表现... ({config.eval_start_date} 到 {config.eval_end_date})"
    )

    # 加载评估数据
    data_loader = FactorDataLoader(
        # start_date=config.eval_start_date,
        # end_date=config.eval_end_date,
        start_month=config.eval_start_month,
        end_month=config.eval_end_month,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    # 准备模型评估数据 - 使用与训练相同的因子和预处理
    eval_data = data_loader.prepare_eval_data(
        factors_to_use=used_factors,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        classification_threshold=config.min_return,
        classification_tolerance=config.max_loss,
        # generate_features=True,
        # force_recache=True,
    )

    X_eval = eval_data["X_eval"]
    y_eval = eval_data[f"y_eval"]

    # 评估模型性能
    evaluation_results = model.evaluate(
        X_eval,
        y_eval,
        actual_return=eval_data["actual_return"],
        actual_close=eval_data["actual_close"],
        timestamp=eval_data["timestamp"],
    )

    # 评估交易策略
    trading_results = model.evaluate_trading(
        pred_df=evaluation_results["test_predictions"],
        threshold=0.0005,  # 交易阈值
        transaction_cost=config.transaction_cost,  # 交易成本
    )

    # 保存评估结果摘要
    evaluation_summary = {
        "evaluation_period": {
            "start_date": config.eval_start_date,
            "end_date": config.eval_end_date,
        },
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
            "annual_return": float(trading_results.get("annual_return", 0.0)),
            "sharpe_ratio": float(trading_results.get("sharpe_ratio", 0.0)),
            "profit_loss_ratio": float(trading_results.get("profit_loss_ratio", 0.0)),
            "avg_win": float(trading_results.get("avg_win", 0.0)),
            "avg_loss": float(trading_results.get("avg_loss", 0.0)),
        },
        "prediction_type": prediction_type,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 添加特定于预测类型的性能指标
    if prediction_type == "classification":
        evaluation_summary["performance"] = {
            "accuracy": float(evaluation_results["accuracy"]),
            "classification_report": str(evaluation_results["classification_report"]),
            "confusion_matrix": str(evaluation_results["confusion_matrix"]),
        }
    else:  # regression
        evaluation_summary["performance"] = {
            "rmse": float(evaluation_results["rmse"]),
            "r2": float(evaluation_results["r2"]),
            "ic": float(evaluation_results["ic"]),
        }

    # 保存结果到JSON文件
    with open(
        os.path.join(config.logdir, "double_ensemble_eval_summary.json"), "w"
    ) as f:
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

    logger.info(
        f"详细结果已保存到: {os.path.join(config.logdir, 'double_ensemble_eval_summary.json')}"
    )

    return trading_results, evaluation_results, evaluation_summary


if __name__ == "__main__":
    try:
        trading_results, evaluation_results, evaluation_summary = (
            evaluate_model_trading()
        )

    except Exception as e:
        logger.error(f"评估过程中出现错误: {e}")
        import traceback

        logger.error(traceback.format_exc())
