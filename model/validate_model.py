#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用已训练的LightGBM模型在指定时间段进行交易评估
"""

import os
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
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
from factor_dataloader import FactorDataLoader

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
    加载保存的LightGBM模型、特征名称和缩放器

    Returns:
        tuple: (模型, 特征名称, 缩放器, 预测类型, 使用的因子)
    """
    logger.info("加载模型和元数据...")

    # 加载模型
    model_path = os.path.join(config.logdir, "best_lgbm_model.txt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    model = lgb.Booster(model_file=model_path)

    # 加载特征名称
    feature_names_path = os.path.join(config.logdir, "feature_names.pkl")
    if os.path.exists(feature_names_path):
        feature_names = joblib.load(feature_names_path)
    else:
        # 尝试从模型中获取特征名称
        feature_names = model.feature_name()
        if not feature_names:
            raise ValueError("无法获取特征名称，模型训练时可能未保存特征信息")

    # 加载缩放器
    scaler_path = os.path.join(config.logdir, "feature_scaler.pkl")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    else:
        logger.warning("特征缩放器不存在，将使用原始特征值")
        scaler = None

    # 加载模型元数据确定预测类型和使用的因子
    results_path = os.path.join(config.logdir, "lgbm_results_summary.json")
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            results_summary = json.load(f)

        # 从结果摘要获取预测类型
        if (
            "model_config" in results_summary
            and "num_class" in results_summary["model_config"]
        ):
            prediction_type = "classification"
        else:
            prediction_type = "regression"

        # 获取使用的因子
        used_factors = results_summary.get("used_factors", None)
    else:
        # 从模型参数推断预测类型
        model_params = model.params if hasattr(model, "params") else {}
        prediction_type = (
            "classification" if "num_class" in model_params else "regression"
        )
        used_factors = None
        logger.warning("未找到模型结果摘要，根据模型参数推断预测类型")

    logger.info(f"成功加载模型 (预测类型: {prediction_type})")
    logger.info(f"特征数量: {len(feature_names)}")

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

    # 准备模型评估数据 - 使用与训练相同的因子和预处理
    eval_data_tuple = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=config.target_symbol,
        prediction_type=prediction_type,
        classification_threshold=config.min_return,
        force_recache=True,
    )

    # 正确处理元组返回值
    eval_data = eval_data_tuple[0]  # 第一个元素是数据字典
    loaded_factors = eval_data_tuple[1]  # 第二个元素是实际加载的因子列表

    # 记录实际加载的因子数量
    logger.info(f"成功加载 {len(loaded_factors)} 个因子进行评估")
    # 确保特征列与模型训练时完全一致
    if isinstance(eval_data["X_test"], pd.DataFrame):
        # 检查是否有缺失或额外的特征
        model_features = set(feature_names)
        data_features = set(eval_data["X_test"].columns)

        missing_features = model_features - data_features
        extra_features = data_features - model_features

        if missing_features:
            logger.warning(f"发现 {len(missing_features)} 个缺失特征，用0填充")
            for feat in missing_features:
                eval_data["X_test"][feat] = 0

        if extra_features:
            logger.warning(f"发现 {len(extra_features)} 个额外特征，将忽略")

        # 确保特征顺序一致
        X_eval = eval_data["X_test"][feature_names]
    else:
        X_eval = eval_data["X_test"]

    # 获取真实值
    y_true = eval_data[f"y_test_{prediction_type}"]

    # 进行预测
    if prediction_type == "classification":
        # 分类模型预测
        y_pred_proba = model.predict(X_eval)

        # LightGBM的多分类输出可能需要重塑
        if len(y_pred_proba.shape) == 1:
            n_samples = len(y_pred_proba) // 3  # 假设有3个类别
            y_pred_proba = y_pred_proba.reshape(n_samples, 3)

        # 获取预测类别并映射回-1,0,1
        y_pred_class = np.argmax(y_pred_proba, axis=1)
        y_pred = y_pred_class - 1  # 映射回原始交易信号

        # 创建预测结果DataFrame
        predictions_df = pd.DataFrame(
            {
                "actual": y_true,
                "predicted": y_pred,
                "actual_return": eval_data["actual_return"],
                "prob_class_0": y_pred_proba[:, 0],  # -1类概率
                "prob_class_1": y_pred_proba[:, 1],  # 0类概率
                "prob_class_2": y_pred_proba[:, 2],  # 1类概率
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

    # 添加时间戳信息(如果有)
    if "timestamp" in eval_data:
        predictions_df["timestamp"] = eval_data["timestamp"]
    elif hasattr(eval_data, "test_df") and "timestamp" in eval_data["test_df"]:
        predictions_df["timestamp"] = eval_data["test_df"]["timestamp"].values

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

    # 保存预测结果和评估摘要
    predictions_df.to_csv(
        os.path.join(config.logdir, "lgbm_eval_predictions.csv"), index=False
    )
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

    # 打印关键指标
    logger.info("===== 模型评估摘要 =====")
    logger.info(
        f"策略年化收益率 (考虑成本): {trading_results['strategy_return_net']:.6f}"
    )
    logger.info(
        f"策略Sharpe比率 (考虑成本): {trading_results['strategy_sharpe_net']:.4f}"
    )
    logger.info(f"总交易次数: {trading_results['total_trades']}")
    logger.info(f"胜率: {trading_results['win_ratio']:.2f}%")
    logger.info(f"最大回撤: {trading_results['max_drawdown']:.4f}")
    logger.info("模型交易评估完成!")

    return trading_results, predictions_df, performance_metrics


if __name__ == "__main__":
    try:
        trading_results, predictions, metrics = evaluate_model_trading()

    except Exception as e:
        logger.error(f"评估过程中出现错误: {e}")
        import traceback

        logger.error(traceback.format_exc())
