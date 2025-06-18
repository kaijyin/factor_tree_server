#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FactorOnlyModel - 纯因子排名模型
基于因子值排名的简单交易策略，每30分钟更新一次仓位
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
        logging.FileHandler(f"{config.logdir}/factor_only_training.log"),
        logging.StreamHandler(),  # 输出到终端
    ],
)
logger = logging.getLogger(__name__)


class FactorOnlyModel:
    """
    FactorOnlyModel - 纯因子排名模型

    基于所有因子值的简单加权和进行股票排名，
    做多排名前10%的股票，做空排名后10%的股票
    """

    def __init__(
        self,
        long_ratio: float = 0.1,  # 做多比例
        short_ratio: float = 0.1,  # 做空比例
        rebalance_minutes: int = 30,  # 重新平衡间隔（分钟）
        factor_weights: Optional[Dict[str, float]] = None,  # 因子权重，默认等权
        min_stocks: int = 5,  # 最少股票数量
        max_stocks: int = 50,  # 最大股票数量
    ):
        """
        初始化FactorOnlyModel

        Args:
            long_ratio: 做多股票比例
            short_ratio: 做空股票比例
            rebalance_minutes: 重新平衡间隔（分钟）
            factor_weights: 因子权重字典，如果为None则等权
            min_stocks: 每个方向最少股票数量
            max_stocks: 每个方向最大股票数量
        """
        self.long_ratio = long_ratio
        self.short_ratio = short_ratio
        self.rebalance_minutes = rebalance_minutes
        self.factor_weights = factor_weights
        self.min_stocks = min_stocks
        self.max_stocks = max_stocks

        # 模型状态
        self.feature_names = None
        self.is_fitted = False
        self.factor_weights_used = None
        self.train_symbols = None

    def _calculate_composite_factor(self, factors_df: pd.DataFrame) -> pd.Series:
        """
        计算复合因子值（所有因子值的加权和）

        Args:
            factors_df: 因子数据框，列为因子名，行为股票

        Returns:
            复合因子值序列
        """
        # 只选择因子列（排除symbol列）
        factor_cols = [col for col in factors_df.columns if col != "symbol"]

        if self.factor_weights_used is None:
            # 等权重
            composite_factor = factors_df[factor_cols].sum(axis=1)
        else:
            # 使用指定权重
            available_weights = {
                k: v for k, v in self.factor_weights_used.items() if k in factor_cols
            }
            weighted_factors = factors_df[factor_cols] * pd.Series(available_weights)
            composite_factor = weighted_factors.sum(axis=1)

        # 保持symbol信息
        composite_factor.index = (
            factors_df["symbol"] if "symbol" in factors_df.columns else factors_df.index
        )
        return composite_factor

    def _rank_stocks_cross_sectional(
        self, factors_at_time: pd.DataFrame
    ) -> Tuple[List[str], List[str]]:
        """
        在某个时间点对所有股票进行截面排名并选择多空股票

        Args:
            factors_at_time: 某个时间点的因子数据，每行代表一个股票

        Returns:
            (long_stocks, short_stocks): 做多和做空的股票列表
        """
        # 计算复合因子值
        composite_factor = self._calculate_composite_factor(factors_at_time)

        # 去除NaN值
        valid_stocks = composite_factor.dropna()

        if len(valid_stocks) == 0:
            return [], []

        # 按因子值排序（降序）
        ranked_stocks = valid_stocks.sort_values(ascending=False)

        # 计算选择的股票数量
        total_stocks = len(ranked_stocks)
        long_count = max(
            self.min_stocks, min(self.max_stocks, int(total_stocks * self.long_ratio))
        )
        short_count = max(
            self.min_stocks, min(self.max_stocks, int(total_stocks * self.short_ratio))
        )

        # 选择做多和做空的股票
        long_stocks = ranked_stocks.head(long_count).index.tolist()
        short_stocks = ranked_stocks.tail(short_count).index.tolist()

        return long_stocks, short_stocks

    def fit(self, cross_section_data: pd.DataFrame, train_symbols: List[str]):
        """
        拟合模型（实际上只是保存特征名称和设置权重）

        Args:
            cross_section_data: 截面数据，包含所有股票的因子数据
            train_symbols: 训练股票列表
        """
        if not isinstance(cross_section_data, pd.DataFrame):
            raise ValueError("cross_section_data必须是DataFrame格式")

        # 获取因子列名（排除timestamp, symbol等非因子列）
        non_factor_cols = ["timestamp", "symbol"]
        self.feature_names = [
            col for col in cross_section_data.columns if col not in non_factor_cols
        ]
        self.train_symbols = train_symbols

        # 设置因子权重
        if self.factor_weights is None:
            # 等权重
            self.factor_weights_used = {name: 1.0 for name in self.feature_names}
        else:
            # 使用指定权重，对于未指定的因子使用权重1.0
            self.factor_weights_used = {}
            for name in self.feature_names:
                self.factor_weights_used[name] = self.factor_weights.get(name, 1.0)

        self.is_fitted = True
        logger.info(f"模型已拟合，使用 {len(self.feature_names)} 个因子")
        logger.info(f"训练股票数量: {len(self.train_symbols)}")

        return self

    def predict_positions(self, cross_section_data: pd.DataFrame) -> pd.DataFrame:
        """
        基于截面因子值预测仓位

        Args:
            cross_section_data: 截面数据，包含timestamp, symbol和因子列

        Returns:
            仓位预测结果DataFrame，包含timestamp, symbol, position, weight列
        """
        if not self.is_fitted:
            raise ValueError("模型尚未拟合，请先调用fit()方法")

        positions = []

        # 获取所有时间戳
        timestamps = cross_section_data["timestamp"].unique()

        # 计算重新平衡的时间间隔
        ret_step = int(
            pd.Timedelta(config.ret_frequency).total_seconds()
            / pd.Timedelta(config.frequency).total_seconds()
        )

        # 找到重新平衡的时间点，每ret_step添加一个timestamp
        rebalance_times = []
        for idx in range(0, len(timestamps) - ret_step, ret_step):
            rebalance_times.append(timestamps[idx])

        logger.info(f"找到 {len(rebalance_times)} 个重新平衡时间点")

        # 对每个重新平衡时间点计算仓位
        for rebalance_time in rebalance_times:
            # 获取该时间点的所有股票因子数据
            time_data = cross_section_data[
                cross_section_data["timestamp"] == rebalance_time
            ]

            if time_data.empty:
                continue

            # 重构数据：每行代表一个股票，列为因子
            factors_at_time = time_data.set_index("symbol")[self.feature_names]

            # 只保留训练时用到的股票
            available_symbols = [
                s for s in self.train_symbols if s in factors_at_time.index
            ]
            if len(available_symbols) == 0:
                continue

            factors_at_time = factors_at_time.loc[available_symbols]

            # 添加symbol列到factors_at_time用于计算
            factors_with_symbol = factors_at_time.reset_index()

            # 选择多空股票
            long_stocks, short_stocks = self._rank_stocks_cross_sectional(
                factors_with_symbol
            )

            # 记录做多仓位
            for symbol in long_stocks:
                positions.append(
                    {
                        "timestamp": rebalance_time,
                        "symbol": symbol,
                        "position": 1.0,  # 做多
                        "weight": 1.0 / len(long_stocks) if long_stocks else 0.0,
                    }
                )

            # 记录做空仓位
            for symbol in short_stocks:
                positions.append(
                    {
                        "timestamp": rebalance_time,
                        "symbol": symbol,
                        "position": -1.0,  # 做空
                        "weight": 1.0 / len(short_stocks) if short_stocks else 0.0,
                    }
                )

        positions_df = pd.DataFrame(positions)
        logger.info(f"生成了 {len(positions_df)} 条仓位记录")
        return positions_df

    def _calculate_strategy_returns(
        self, positions_df: pd.DataFrame, returns_data: pd.DataFrame
    ) -> pd.Series:
        """
        计算策略收益率

        Args:
            positions_df: 仓位数据，包含timestamp, symbol, position, weight
            returns_data: 收益率数据，包含timestamp, symbol, return

        Returns:
            策略收益率序列，索引为时间戳
        """
        # 获取所有时间戳
        all_timestamps = sorted(returns_data["timestamp"].unique())
        strategy_returns = pd.Series(0.0, index=all_timestamps)

        # 按时间戳分组处理
        positions_grouped = positions_df.groupby("timestamp")

        for timestamp, pos_group in positions_grouped:
            # 获取该时间点的收益率数据
            returns_at_time = returns_data[returns_data["timestamp"] == timestamp]

            if returns_at_time.empty:
                continue

            # 计算策略收益率
            total_return = 0.0

            for _, pos in pos_group.iterrows():
                symbol = pos["symbol"]
                weight = pos["weight"]
                position = pos["position"]
                # 找到对应股票的收益率
                symbol_return_data = returns_at_time[
                    returns_at_time["symbol"] == symbol
                ]
                stock_return = symbol_return_data.iloc[0]["return"]
                total_return += weight * position * stock_return

            strategy_returns[timestamp] = total_return

        return strategy_returns

    def _calculate_metrics(
        self, strategy_returns: pd.Series, market_returns: Optional[pd.Series] = None
    ) -> Dict:
        """
        计算评估指标

        Args:
            strategy_returns: 策略收益率
            market_returns: 市场收益率（基准）

        Returns:
            评估指标字典
        """
        results = {}

        # 基本统计指标
        results["mean_return"] = float(strategy_returns.mean())
        results["std_return"] = float(strategy_returns.std())
        results["sharpe_ratio"] = (
            float(results["mean_return"] / results["std_return"])
            if results["std_return"] > 0
            else 0.0
        )

        # 累计收益率
        results["cumulative_return"] = float((1 + strategy_returns).prod() - 1)

        # 最大回撤
        cumulative = (1 + strategy_returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        results["max_drawdown"] = float(drawdown.min())

        # 信息比率（如果有基准）
        if market_returns is not None:
            excess_returns = strategy_returns - market_returns
            results["information_ratio"] = (
                float(excess_returns.mean() / excess_returns.std())
                if excess_returns.std() > 0
                else 0.0
            )

        # 胜率
        positive_returns = strategy_returns > 0
        results["win_ratio"] = float(positive_returns.mean())

        # 平均盈利和亏损
        winning_returns = strategy_returns[positive_returns]
        losing_returns = strategy_returns[~positive_returns]

        results["avg_win"] = (
            float(winning_returns.mean()) if len(winning_returns) > 0 else 0.0
        )
        results["avg_loss"] = (
            float(losing_returns.mean()) if len(losing_returns) > 0 else 0.0
        )

        # 盈亏比
        results["profit_factor"] = (
            abs(results["avg_win"] / results["avg_loss"])
            if results["avg_loss"] != 0
            else float("inf")
        )

        logger.info(f"策略平均收益率: {results['mean_return']:.6f}")
        logger.info(f"策略收益率标准差: {results['std_return']:.6f}")
        logger.info(f"策略夏普比率: {results['sharpe_ratio']:.6f}")
        logger.info(f"策略累计收益率: {results['cumulative_return']:.6f}")
        logger.info(f"策略最大回撤: {results['max_drawdown']:.6f}")
        logger.info(f"策略胜率: {results['win_ratio']:.6f}")

        return results

    def evaluate(
        self,
        cross_section_data: pd.DataFrame,
        returns_data: pd.DataFrame,
    ) -> Dict:
        """
        评估模型性能

        Args:
            cross_section_data: 截面因子数据
            returns_data: 收益率数据

        Returns:
            评估结果字典
        """
        if not self.is_fitted:
            raise ValueError("模型尚未拟合，请先调用fit()方法")

        # 生成仓位预测
        positions_df = self.predict_positions(cross_section_data)

        # 计算策略收益率
        strategy_returns = self._calculate_strategy_returns(positions_df, returns_data)

        target_returns_series = None

        # 计算评估指标
        results = self._calculate_metrics(strategy_returns, target_returns_series)

        # 创建预测结果DataFrame
        test_predictions = pd.DataFrame(
            {
                "timestamp": strategy_returns.index,
                "strategy_return": strategy_returns.values,
                "target_return": (
                    target_returns_series.values
                    if target_returns_series is not None
                    else np.zeros(len(strategy_returns))
                ),
            }
        )

        results["test_predictions"] = test_predictions
        results["positions"] = positions_df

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
            "model_type": "FactorOnlyModel",
            "long_ratio": self.long_ratio,
            "short_ratio": self.short_ratio,
            "rebalance_minutes": self.rebalance_minutes,
            "factor_weights": self.factor_weights,
            "factor_weights_used": self.factor_weights_used,
            "min_stocks": self.min_stocks,
            "max_stocks": self.max_stocks,
            "feature_names": self.feature_names,
            "train_symbols": self.train_symbols,
            "is_fitted": self.is_fitted,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        config_path = os.path.join(model_dir, "factor_only_config.json")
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
        config_path = os.path.join(model_dir, "factor_only_config.json")

        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        # 创建模型实例
        model = cls(
            long_ratio=config_data["long_ratio"],
            short_ratio=config_data["short_ratio"],
            rebalance_minutes=config_data["rebalance_minutes"],
            factor_weights=config_data["factor_weights"],
            min_stocks=config_data["min_stocks"],
            max_stocks=config_data["max_stocks"],
        )

        # 恢复状态
        model.feature_names = config_data["feature_names"]
        model.factor_weights_used = config_data["factor_weights_used"]
        model.train_symbols = config_data["train_symbols"]
        model.is_fitted = config_data["is_fitted"]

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

    # 加载所有股票的收益率数据
    all_returns_data = data_loader.load_target_returns(config.ret_frequency)

    # 重构因子数据为截面格式
    # 原始数据格式：每行一个时间点，列为各股票的因子值
    # 目标格式：每行一个(时间点，股票)组合
    cross_section_factors = []

    for _, row in all_factors_data.iterrows():
        timestamp = row["timestamp"]

        for symbol in data_loader.train_symbols:
            symbol_key = symbol.lower().replace("/", "_")

            # 构建该股票在该时间点的记录
            record = {"timestamp": timestamp, "symbol": symbol}
            for factor_expr in factors_to_use:
                # 查找因子对应的列名
                factor_idx = data_loader.expression_mapping.get(factor_expr)
                factor_col = f"{factor_idx}_{symbol_key}"
                record[factor_expr] = row[factor_col]

            cross_section_factors.append(record)

    cross_section_factors = pd.DataFrame(cross_section_factors)

    # 重构收益率数据为截面格式
    cross_section_returns = []

    for _, row in all_returns_data.iterrows():
        timestamp = row["timestamp"]

        for symbol in data_loader.train_symbols:
            symbol_key = symbol.lower().replace("/", "_")
            return_col = f"{symbol_key}_next_return"

            cross_section_returns.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "return": row[return_col],
                }
            )

    cross_section_returns = pd.DataFrame(cross_section_returns)

    # 去除NaN值
    cross_section_factors = cross_section_factors.dropna()
    cross_section_returns = cross_section_returns.dropna()

    logger.info(f"截面因子数据: {len(cross_section_factors)} 行")
    logger.info(f"截面收益率数据: {len(cross_section_returns)} 行")

    return cross_section_factors, cross_section_returns


def main():
    """主函数"""

    # 创建模型目录
    os.makedirs(config.modeldir, exist_ok=True)

    # 保存模型和结果
    time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
    modeldir = os.path.join(config.modeldir, f"factor_only_{time_seed}")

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

    # 准备截面数据
    cross_section_factors, cross_section_returns = prepare_cross_sectional_data(
        data_loader, factors_to_use
    )

    # 创建因子排名模型
    model = FactorOnlyModel(
        long_ratio=0.1,  # 做多前10%
        short_ratio=0.1,  # 做空后10%
        rebalance_minutes=30,  # 30分钟重新平衡
        factor_weights=None,  # 等权重
        min_stocks=5,
        max_stocks=50,
    )

    # 拟合模型
    logger.info("开始拟合因子排名模型...")
    model.fit(
        cross_section_data=cross_section_factors, train_symbols=config.train_symbols
    )

    # 保存模型
    model.save(model_dir=modeldir)

    # 评估模型
    evaluation_results = model.evaluate(cross_section_factors, cross_section_returns)

    # 保存结果摘要
    model_summary = {
        "model_type": "FactorOnlyModel",
        "long_ratio": model.long_ratio,
        "short_ratio": model.short_ratio,
        "rebalance_minutes": model.rebalance_minutes,
        "performance": {
            "mean_return": evaluation_results["mean_return"],
            "std_return": evaluation_results["std_return"],
            "sharpe_ratio": evaluation_results["sharpe_ratio"],
            "cumulative_return": evaluation_results["cumulative_return"],
            "max_drawdown": evaluation_results["max_drawdown"],
            "win_ratio": evaluation_results["win_ratio"],
            "avg_win": evaluation_results["avg_win"],
            "avg_loss": evaluation_results["avg_loss"],
            "profit_factor": evaluation_results["profit_factor"],
        },
        "factor_count": len(model.feature_names),
        "symbol_count": len(config.train_symbols),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 保存结果摘要
    summary_path = os.path.join(modeldir, "factor_only_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(model_summary, f, indent=4, ensure_ascii=False)

    # 保存预测结果
    predictions_path = os.path.join(modeldir, "predictions.csv")
    evaluation_results["test_predictions"].to_csv(predictions_path, index=False)

    # 保存仓位数据
    positions_path = os.path.join(modeldir, "positions.csv")
    evaluation_results["positions"].to_csv(positions_path, index=False)

    logger.info("因子排名模型训练和评估完成!")
    logger.info(f"结果保存在: {modeldir}")


if __name__ == "__main__":
    main()
