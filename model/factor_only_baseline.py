#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FactorOnlyBaseline - 截面因子标准化基线策略
基于截面标准化的因子等权重评分进行股票排名的简单交易策略
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.model_helper import evaluate_daily_regression_trading_strategy
from util.model_dataloader import FactorDataLoader

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/factor_baseline_training.log"),
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


class FactorOnlyBaseline:
    """
    FactorOnlyBaseline - 截面因子标准化基线策略

    对所有标的的同一因子数据进行截面标准化，等权重求和得到评分，
    按评分排名做多前long_ratio，做空后short_ratio的股票
    """

    def __init__(
        self,
        rebalance_minutes: int = 30,  # 重新平衡间隔（分钟）
    ):
        """
        初始化FactorOnlyBaseline

        Args:
            rebalance_minutes: 重新平衡间隔（分钟）
        """
        self.rebalance_minutes = rebalance_minutes

        # 模型状态
        self.feature_names = None
        self.train_symbols = None

    def _calculate_composite_score(self, factors_df: pd.DataFrame) -> pd.Series:
        """
        计算复合评分（所有因子值的等权重和）

        Args:
            factors_df: 因子数据框，列为因子名，行为股票

        Returns:
            复合评分序列
        """
        # 等权重求和
        composite_score = factors_df[self.feature_names].sum(axis=1)

        # 保持symbol信息
        composite_score.index = factors_df.index
        return composite_score

    def fit(self, cross_section_data: pd.DataFrame, train_symbols: List[str]):
        """
        拟合模型（实际上只是保存特征名称）

        Args:
            cross_section_data: 截面数据，包含所有股票的因子数据
            train_symbols: 训练股票列表
        """
        self.feature_names = [col for col in cross_section_data.keys()]
        self.train_symbols = train_symbols

        logger.info(f"模型已拟合，使用 {len(self.feature_names)} 个因子")
        logger.info(f"训练股票数量: {len(self.train_symbols)}")

        return self

    def evaluate(
        self,
        cross_section_factors: Dict[str, pd.DataFrame],
        cross_section_returns: pd.DataFrame,
    ) -> Dict:
        """
        评估模型性能 - 计算截面因子评分与真实收益率的相关性

        Args:
            cross_section_factors: 字典，每个因子对应一个DataFrame(时间x股票)
            cross_section_returns: 收益率DataFrame(时间x股票)

        Returns:
            评估结果字典
        """
        logger.info("开始评估模型性能...")

        # 确保因子的股票名和收益率的列名一致
        for factor_name, factor_df in cross_section_factors.items():
            if not factor_df.columns.equals(cross_section_returns.columns):
                logger.warning(f"因子 {factor_name} 的股票列名与收益率不一致，将被忽略")
                continue

        # 计算重新平衡的时间步长
        ret_step = int(
            pd.Timedelta(config.ret_frequency).total_seconds()
            / pd.Timedelta(config.frequency).total_seconds()
        )

        # 获取所有时间戳
        timestamps = cross_section_returns.index

        # 按step跳跃选择重新平衡时间点
        rebalance_indices = range(0, len(timestamps), ret_step)
        rebalance_times = timestamps[rebalance_indices]

        correlations = []
        rank_correlations = []

        # 对每个重新平衡时间点计算相关性
        for timestamp in rebalance_times:
            try:
                # 获取该时间点的收益率数据
                returns_at_time = cross_section_returns.loc[timestamp]

                # 计算该时间点所有股票的复合因子评分（等权重累加）
                composite_scores = pd.Series(0.0, index=returns_at_time.index)

                # 等权重累加所有因子的评分
                for factor_name in self.feature_names:
                    factor_scores = cross_section_factors[factor_name].loc[timestamp]
                    composite_scores += factor_scores

                # 移除NaN值，只保留同时有因子评分和收益率的股票
                valid_mask = ~(composite_scores.isna() | returns_at_time.isna())
                valid_scores = composite_scores[valid_mask]
                valid_returns = returns_at_time[valid_mask]

                # 至少需要3只股票才能计算相关性
                if len(valid_scores) < 3:
                    continue

                # 计算皮尔逊相关系数
                correlation = np.corrcoef(valid_scores.values, valid_returns.values)[
                    0, 1
                ]

                if not np.isnan(correlation):
                    correlations.append(correlation)

                # 计算排名相关系数（斯皮尔曼）
                try:
                    from scipy.stats import spearmanr

                    rank_correlation, _ = spearmanr(
                        valid_scores.values, valid_returns.values
                    )
                    if not np.isnan(rank_correlation):
                        rank_correlations.append(rank_correlation)
                except ImportError:
                    # 如果没有scipy，使用简化的排名相关计算
                    score_ranks = valid_scores.rank()
                    return_ranks = valid_returns.rank()
                    rank_correlation = np.corrcoef(
                        score_ranks.values, return_ranks.values
                    )[0, 1]
                    if not np.isnan(rank_correlation):
                        rank_correlations.append(rank_correlation)

            except Exception as e:
                logger.warning(f"时间点 {timestamp} 计算相关性时出错: {e}")
                continue

        # 计算统计指标
        mean_correlation = np.mean(correlations) if correlations else 0.0
        mean_rank_correlation = np.mean(rank_correlations) if rank_correlations else 0.0
        std_correlation = np.std(correlations) if correlations else 0.0
        std_rank_correlation = np.std(rank_correlations) if rank_correlations else 0.0

        # 计算信息系数（IC）和信息比率（IR）
        ic = mean_correlation
        ir = mean_correlation / std_correlation if std_correlation > 0 else 0.0

        # 计算排名信息系数（RankIC）和排名信息比率（RankIR）
        rank_ic = mean_rank_correlation
        rank_ir = (
            mean_rank_correlation / std_rank_correlation
            if std_rank_correlation > 0
            else 0.0
        )

        results = {
            "ic": float(ic),
            "ir": float(ir),
            "rank_ic": float(rank_ic),
            "rank_ir": float(rank_ir),
            "ic_std": float(std_correlation),
            "rank_ic_std": float(std_rank_correlation),
            "valid_periods": len(correlations),
            "total_periods": len(rebalance_times),
            "correlations": correlations,
            "rank_correlations": rank_correlations,
        }

        # 日志输出
        logger.info(f"评估完成，有效期数: {len(correlations)}/{len(rebalance_times)}")
        logger.info(f"信息系数(IC): {ic:.4f}")
        logger.info(f"信息比率(IR): {ir:.4f}")
        logger.info(f"排名信息系数(RankIC): {rank_ic:.4f}")
        logger.info(f"排名信息比率(RankIR): {rank_ir:.4f}")

        # 创建预测结果DataFrame
        if correlations:
            test_predictions = pd.DataFrame(
                {
                    "timestamp": rebalance_times[: len(correlations)],
                    "ic": correlations,
                    "rank_ic": (
                        rank_correlations[: len(correlations)]
                        if rank_correlations
                        else [0] * len(correlations)
                    ),
                }
            )
        else:
            test_predictions = pd.DataFrame(
                {
                    "timestamp": [],
                    "ic": [],
                    "rank_ic": [],
                }
            )

        results["test_predictions"] = test_predictions

        return results

    def save(self, model_dir: str):
        """
        保存模型配置

        Args:
            model_dir: 模型保存目录
        """
        os.makedirs(model_dir, exist_ok=True)

        # 保存模型配置
        config_data = {
            "model_type": "FactorOnlyBaseline",
            "rebalance_minutes": self.rebalance_minutes,
            "feature_names": self.feature_names,
            "train_symbols": self.train_symbols,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        config_path = os.path.join(model_dir, "factor_baseline_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=4, ensure_ascii=False)

        logger.info(f"模型配置已保存到: {config_path}")

    @classmethod
    def load(cls, model_dir: str):
        """
        加载模型配置

        Args:
            model_dir: 模型保存目录

        Returns:
            加载的模型实例
        """
        config_path = os.path.join(model_dir, "factor_baseline_config.json")

        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        # 创建模型实例
        model = cls(
            rebalance_minutes=config_data["rebalance_minutes"],
        )

        # 恢复状态
        model.feature_names = config_data["feature_names"]
        model.train_symbols = config_data["train_symbols"]

        logger.info(f"从 {model_dir} 加载模型成功")
        return model


def prepare_cross_sectional_data(
    data_loader: FactorDataLoader,
    factors_to_use: List[str],
):
    """
    准备截面数据，包含所有股票的因子和收益率数据

    Args:
        data_loader: 数据加载器
        factors_to_use: 要使用的因子列表

    Returns:
        (cross_section_factors, cross_section_returns): 截面因子数据和收益率数据
    """
    logger.info("开始准备截面数据...")

    # 加载所有股票的因子数据
    all_factors_data = data_loader.load_factor_data(factors_to_use)

    all_factors_data.set_index("timestamp", inplace=True)

    # 加载所有股票的收益率数据
    all_returns_data = data_loader.load_target_returns(config.ret_frequency)

    all_returns_data.set_index("timestamp", inplace=True)

    if all_factors_data.index.equals(all_returns_data.index):
        logger.info("因子数据和收益率数据的时间戳已经对齐")
    else:
        logger.info("因子数据和收益率数据的时间戳不一致，将进行对齐处理")
        # 将factor_data和returns_data按照时间戳对齐
        # 找到两个数据集的公共时间戳
        common_timestamps = all_factors_data.index.intersection(all_returns_data.index)

        if len(common_timestamps) == 0:
            logger.error("因子数据和收益率数据没有公共时间戳")
            return None, None

        # 按照公共时间戳对齐数据
        all_factors_data = all_factors_data.loc[common_timestamps]
        all_returns_data = all_returns_data.loc[common_timestamps]

        logger.info(f"对齐后的公共时间戳数量: {len(common_timestamps)}")
        logger.info(
            f"对齐后时间范围: {common_timestamps.min()} ~ {common_timestamps.max()}"
        )

    logger.info(
        f"加载了 {len(all_factors_data.columns)} 个因子列和 {len(all_returns_data.columns)} 个收益率列"
    )

    # 把factor的同一个因子的截面的列都提取出来,每一个因子一个单独的df
    cross_section_factors = {}
    for factor in factors_to_use:
        # 预先收集所有列，然后一次性构建DataFrame
        factor_columns = {}
        for symbol in data_loader.train_symbols:
            symbol_key = symbol.lower().replace("/", "_")
            factor_col = f"{data_loader.expression_mapping[factor]}_{symbol_key}"
            factor_columns[symbol] = all_factors_data.pop(factor_col)

        # 一次性构建DataFrame
        cross_section_factors[factor] = pd.DataFrame(
            factor_columns, index=all_factors_data.index
        )

        # 并且将该因子在截面标准化
        # factor_mean = cross_section_factors[factor].mean(axis=1)
        # factor_std = cross_section_factors[factor].std(axis=1)

        # # 避免除零，当标准差为0时保持原值（或设为0）
        # # 使用pandas的div和sub方法进行广播
        # cross_section_factors[factor] = (
        #     cross_section_factors[factor]
        #     .sub(factor_mean, axis=0)
        #     .div(factor_std.replace(0, np.nan), axis=0)
        #     .fillna(0)
        # )

    # 预先收集所有收益率列，然后一次性构建DataFrame
    return_columns = {}
    for symbol in data_loader.train_symbols:
        symbol_key = symbol.lower().replace("/", "_")
        return_col = f"{symbol_key}_next_return"
        return_columns[symbol] = all_returns_data.pop(return_col)

    # 一次性构建DataFrame
    cross_section_returns = pd.DataFrame(return_columns, index=all_returns_data.index)

    # 把因子的列与收益率的列的列号按照symbol对齐
    for factor in factors_to_use:
        cross_section_factors[factor] = cross_section_factors[factor].reindex(
            columns=cross_section_returns.columns
        )

    # 确定因子时间戳和收益率时间戳完全一样
    if not cross_section_factors:
        logger.error("没有因子数据")
        return None, None

    # 取任意一个因子的DataFrame来检查时间戳
    sample_factor_df = next(iter(cross_section_factors.values()))
    if not sample_factor_df.index.equals(cross_section_returns.index):
        logger.error("因子时间戳和收益率时间戳不一致")
        return None, None

    # 找到return为nan的timestamp
    nan_timestamps = cross_section_returns[
        cross_section_returns.isna().any(axis=1)
    ].index
    if not nan_timestamps.empty:
        logger.warning(
            f"以下时间戳的收益率数据为NaN，将被删除: {nan_timestamps.tolist()}"
        )
        cross_section_returns.drop(nan_timestamps, inplace=True)
        for factor in cross_section_factors:
            cross_section_factors[factor].drop(nan_timestamps, inplace=True)

    logger.info("截面数据准备完成")
    return cross_section_factors, cross_section_returns


def main():
    """主函数"""

    # 创建模型目录
    os.makedirs(config.modeldir, exist_ok=True)

    # 保存模型和结果
    time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
    modeldir = os.path.join(config.modeldir, f"factor_baseline_{time_seed}")

    # 加载数据
    data_loader = FactorDataLoader(
        start_month=config.train_start_month,
        end_month=config.train_end_month,
        frequency=config.train_frequency,
        train_symbols=config.train_symbols,
    )

    # 读取cross_session_features_filtered.csv获取有效因子
    try:
        features_file = config.normalized_features_file_path
        df = pd.read_csv(features_file)
        # 过滤掉标记为删除的因子
        factors_to_use = df[df["delete"] == False]["expression"].tolist()
        logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")
    except Exception as e:
        logger.error(f"未能从CSV文件加载因子: {e}")
        return

    # 准备截面数据
    cross_section_factors, cross_section_returns = prepare_cross_sectional_data(
        data_loader, factors_to_use
    )

    # 创建因子基线模型
    model = FactorOnlyBaseline(
        rebalance_minutes=30,  # 30分钟重新平衡
    )

    # 拟合模型
    logger.info("开始拟合截面因子基线模型...")
    model.fit(
        cross_section_data=cross_section_factors, train_symbols=config.train_symbols
    )

    # # 保存模型
    # model.save(model_dir=modeldir)

    # 评估模型
    evaluation_results = model.evaluate(cross_section_factors, cross_section_returns)


if __name__ == "__main__":
    main()
