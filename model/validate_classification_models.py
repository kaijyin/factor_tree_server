#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
分类模型验证脚本 - 支持验证LGBM、Meta Labeling和Double Ensemble模型
使用已训练的模型在指定时间段进行交易评估
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys
import argparse
from datetime import datetime
import warnings

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 导入各模型类
from lgbm import LGBMFinanceModel, LGBMFinanceClassifier
from double_ensemble import DoubleEnsembleClassifier
from metalabling import MetaLabelingModel

# 导入辅助函数
from util.model_helper import (
    evaluate_daily_classification_trading_strategy,
    plot_daily_trades,
)
from util.model_dataloader import FactorDataLoader

# 忽略警告
warnings.filterwarnings("ignore", category=UserWarning)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/classification_model_validation.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """
    解析命令行参数

    Returns:
        argparse.Namespace: 包含所有命令行参数
    """
    parser = argparse.ArgumentParser(description="验证分类模型的交易表现")
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["lgbm", "metalabling", "double_ensemble"],
        default="metalabling",
        help="要验证的模型类型: lgbm, metalabling 或 double_ensemble",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=config.modeldir,
        help="模型目录，默认使用config.modeldir",
    )
    parser.add_argument(
        "--draw_trades", action="store_true", help="是否绘制每日交易记录图"
    )

    return parser.parse_args()


def load_model_and_metadata(model_type, model_dir=None):
    """
    根据模型类型加载相应的模型和元数据

    Args:
        model_type: 模型类型 ('lgbm', 'metalabling', 'double_ensemble')
        model_dir: 模型目录，默认为None时使用config.modeldir

    Returns:
        tuple: (model, feature_names, used_factors)
            - model: 加载的模型
            - feature_names: 模型使用的特征名称列表
            - used_factors: 用于训练模型的因子列表
    """
    # 使用指定的模型目录或默认目录
    model_dir = model_dir or config.modeldir
    logger.info(f"从 {model_dir} 加载 {model_type} 模型...")

    # 根据模型类型选择正确的模型类和加载方法
    if model_type == "lgbm":
        # 加载LGBM模型
        model = LGBMFinanceClassifier.load(model_dir)
        feature_names = model.feature_names

    elif model_type == "metalabling":
        # 加载Meta Labeling模型
        model = MetaLabelingModel.load(model_dir)
        feature_names = model.feature_names

    elif model_type == "double_ensemble":
        # 加载Double Ensemble模型
        model = DoubleEnsembleClassifier.load(model_dir)
        feature_names = model.feature_names

    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 加载使用的因子列表
    try:
        factors_df = pd.read_csv(config.model_feature_path)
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

    logger.info(f"模型加载成功: {model_type} 类型, {len(feature_names)} 个特征")

    return model, feature_names, used_factors


def evaluate_model_trading(model_type, model=None, model_dir=None, draw_trades=False):
    """
    加载模型并在指定时间段评估交易表现

    Args:
        model_type: 模型类型
        model: 预加载的模型(可选)
        model_dir: 模型目录(可选)
        draw_trades: 是否绘制交易记录图

    Returns:
        dict: 评估结果
    """
    # 如果没有提供模型，则加载模型
    if model is None:
        model, feature_names, used_factors = load_model_and_metadata(
            model_type, model_dir
        )
    else:
        # 获取模型的特征名称
        feature_names = model.feature_names

        # 加载使用的因子列表
        try:
            factors_df = pd.read_csv(config.model_feature_path)
            if config.filter_deleted and "delete" in factors_df.columns:
                used_factors = factors_df[factors_df["delete"] == False][
                    "expression"
                ].tolist()
            else:
                used_factors = factors_df["expression"].tolist()
        except Exception as e:
            logger.warning(f"无法加载因子列表: {e}，将使用所有可用因子")
            used_factors = None

    logger.info(
        f"开始在测试时间段评估 {model_type} 模型交易表现... ({config.eval_start_month} 到 {config.eval_end_month})"
    )

    # 加载评估数据
    data_loader = FactorDataLoader(
        start_month=config.eval_start_month,
        end_month=config.eval_end_month,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    # 准备模型评估数据
    eval_data = data_loader.prepare_eval_data(
        factors_to_use=used_factors,
        target_symbol=config.target_symbol,
        prediction_type="classification",
        classification_threshold=config.min_return,
        classification_tolerance=config.max_loss,
    )

    X_eval = eval_data["X_eval"]
    y_eval = eval_data["y_eval"]

    # 评估模型性能
    logger.info("评估模型预测性能...")
    evaluation_results = model.evaluate(
        X_eval,
        y_eval,
        actual_return=eval_data["actual_return"],
        actual_close=eval_data["actual_close"],
        timestamp=eval_data["timestamp"],
    )

    # 评估交易策略
    logger.info("评估模型交易表现...")
    trading_results = model.evaluate_trading(
        pred_df=evaluation_results["test_predictions"],
        transaction_cost=config.transaction_cost,
    )

    # 如果需要绘制交易记录图
    if draw_trades:
        logger.info("生成交易记录图...")
        trades_count = plot_daily_trades(
            trading_results["stats_df"],
            evaluation_results["test_predictions"],
            output_dir=os.path.join(config.logdir, f"{model_type}_trades"),
        )
        logger.info(f"已生成 {trades_count} 张交易记录图")

    # 保存评估结果摘要
    evaluation_summary = {
        "model_type": model_type,
        "evaluation_period": {
            "start_month": config.eval_start_month,
            "end_month": config.eval_end_month,
        },
        "trading_results": {
            "total_trades": trading_results["total_trades"],
            "win_ratio": float(trading_results["win_ratio"]),
            "max_drawdown": float(trading_results["max_drawdown"]),
            "sharpe_ratio": float(trading_results["sharpe_ratio"]),
            "cumulative_return": float(trading_results["cumulative_return"]),
            "annual_return": float(trading_results.get("annual_return", 0.0)),
            "profit_loss_ratio": float(trading_results.get("profit_loss_ratio", 0.0)),
            "avg_win": float(trading_results.get("avg_win", 0.0)),
            "avg_loss": float(trading_results.get("avg_loss", 0.0)),
        },
        "performance": {
            "accuracy": float(evaluation_results["accuracy"]),
            "confusion_matrix": str(evaluation_results["confusion_matrix"]),
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 保存结果到JSON文件
    output_file = os.path.join(config.logdir, f"{model_type}_validation_summary.json")
    with open(output_file, "w") as f:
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

    logger.info(f"详细结果已保存到: {output_file}")

    return trading_results, evaluation_results, evaluation_summary


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_arguments()

    try:
        # 验证模型
        logger.info(f"开始验证 {args.model_type} 模型...")
        trading_results, evaluation_results, evaluation_summary = (
            evaluate_model_trading(
                model_type=args.model_type,
                model_dir=args.model_dir,
                draw_trades=args.draw_trades,
            )
        )

        # 输出关键结果
        logger.info(f"验证结果摘要:")
        logger.info(f"总交易次数: {trading_results['total_trades']}")
        logger.info(f"胜率: {trading_results['win_ratio']:.2%}")
        logger.info(f"最大回撤: {trading_results['max_drawdown']:.2%}")
        logger.info(f"夏普比率: {trading_results['sharpe_ratio']:.4f}")
        logger.info(f"累积收益: {trading_results['cumulative_return']:.2%}")
        logger.info(f"准确率: {evaluation_results['accuracy']:.4f}")

        logger.info(f"{args.model_type} 模型验证完成!")

    except Exception as e:
        logger.error(f"验证过程中出现错误: {e}")
        import traceback

        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()
