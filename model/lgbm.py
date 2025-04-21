#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多因子LightGBM预测模型
从mapping文件读取因子信息，使用LightGBM预测未来收益率
"""

import os
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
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


class FactorDataLoader:
    """因子数据加载器"""

    def __init__(
        self,
        start_date: str,
        end_date: str,
        frequency: str,
        symbols: List[str],
        data_format: str = "parquet",
    ):
        """
        初始化因子数据加载器

        Args:
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            frequency: 数据频率
            symbols: 品种列表
            data_format: 数据格式
        """
        self.start_date = start_date
        self.end_date = end_date
        self.frequency = frequency
        self.symbols = symbols
        self.data_format = data_format

        # 生成日期范围
        self.date_range = (
            pd.date_range(start=start_date, end=end_date, freq="D")
            .strftime("%Y%m%d")
            .tolist()
        )

        # 加载映射文件
        self.mapping_file = os.path.join(
            config.datadir, "future/kline", "expression_mapping.json"
        )
        if not os.path.exists(self.mapping_file):
            raise FileNotFoundError(f"映射文件不存在: {self.mapping_file}")

        with open(self.mapping_file, "r", encoding="utf-8") as f:
            self.expression_mapping = json.load(f)

        # 表达式到索引的反向映射
        self.idx_to_expression = {
            idx: expr for expr, idx in self.expression_mapping.items()
        }

        logger.info(f"加载了 {len(self.expression_mapping)} 个因子表达式")

    def load_factor_data(
        self, factors_to_use: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        加载指定因子的所有数据,把因子数据按照timestamp为索引合并成一个数据框,
        [timestamp,factor1_symbol1,factor1_symbol2,factor2_symbol1,...]

        Args:
            factors_to_use: 要加载的因子列表，如果为None则加载所有因子

        Returns:
            合并后的因子数据框和实际使用的因子列表
        """
        if factors_to_use is None:
            factors_to_use = list(self.expression_mapping.keys())

        # 获取因子索引
        factor_indices = {
            expr: idx
            for expr, idx in self.expression_mapping.items()
            if expr in factors_to_use
        }

        if not factor_indices:
            raise ValueError("没有有效的因子可加载")

        # 存储每个因子每个日期的数据
        all_factor_dfs = []

        # 遍历日期加载数据
        for day in tqdm(self.date_range, desc="加载因子数据"):
            day_dfs = []
            for expr, idx in factor_indices.items():
                # 构建因子文件路径
                factor_path = os.path.join(
                    config.datadir,
                    "future/kline",
                    day,
                    self.frequency,
                    f"factor_{idx}.{self.data_format}",
                )

                # 检查文件是否存在
                if not os.path.exists(factor_path):
                    continue

                # 读取因子数据
                try:
                    # TODO:一次训练需要加载所有symbol的因子数据吗?是否可以只取部分symbol数据来训练
                    if self.data_format == "parquet":
                        df = pd.read_parquet(factor_path)
                    else:
                        df = pd.read_csv(factor_path)

                    # 重置索引，确保时间戳是列
                    if df.index.name == "timestamp":
                        df = df.reset_index()

                    # 重命名列，使其包含因子信息
                    for col in df.columns:
                        if col != "timestamp":
                            df = df.rename(columns={col: f"{expr}_{col}"})

                    # 确保时间戳是datetime类型
                    if "timestamp" in df.columns:
                        df["timestamp"] = pd.to_datetime(df["timestamp"])
                        df["date"] = day  # 添加日期列
                        day_dfs.append(df)

                except Exception as e:
                    logger.warning(f"读取因子文件失败: {factor_path}, 错误: {e}")
                    continue

            # 合并当天的所有因子数据
            if day_dfs:
                # 按时间戳合并所有因子
                day_df = day_dfs[0]
                for i in range(1, len(day_dfs)):
                    day_df = pd.merge(
                        day_df, day_dfs[i], on=["timestamp", "date"], how="outer"
                    )
                all_factor_dfs.append(day_df)

        # 合并所有日期的数据
        if not all_factor_dfs:
            raise ValueError("没有加载到任何因子数据")

        combined_df = pd.concat(all_factor_dfs, ignore_index=True)
        combined_df = combined_df.sort_values(by=["timestamp"]).reset_index()

        # 获取成功加载的因子列表
        loaded_factors = []
        symbol_columns = []
        for col in combined_df.columns:
            if col != "timestamp" and col != "date":
                for expr in factors_to_use:
                    if col.startswith(f"{expr}_"):
                        if expr not in loaded_factors:
                            loaded_factors.append(expr)
                        symbol_columns.append(col)

        logger.info(
            f"成功加载 {len(loaded_factors)}/{len(factors_to_use)} 个因子, {len(combined_df)} 行数据"
        )

        return combined_df, loaded_factors, symbol_columns

    def load_target_returns(self, ret_frequency: str) -> pd.DataFrame:
        """
        加载目标收益率数据，正确处理跨天K线

        Args:
            ret_frequency: 收益率频率，如"30m"

        Returns:
            收益率数据框
        """
        # 计算收益率的时间步长
        ret_step = int(
            pd.Timedelta(ret_frequency).total_seconds()
            / pd.Timedelta(self.frequency).total_seconds()
        )

        # 存储所有K线数据，以便按时间排序处理
        all_klines = []

        for symbol in tqdm(self.symbols, desc="加载收益率数据"):
            for day in self.date_range:
                try:
                    # 构建K线文件路径
                    kline_path = os.path.join(
                        config.datadir,
                        "future/kline",
                        day,
                        self.frequency,
                        f"{symbol.lower().replace('/', '_')}.parquet",
                    )

                    if not os.path.exists(kline_path):
                        continue

                    # 读取K线数据
                    df = pd.read_parquet(kline_path)

                    # 保留原始索引中的时间戳信息
                    if df.index.name == "timestamp":
                        df = df.reset_index()

                    # 确保时间戳是datetime类型，但保留其原始日期时间信息
                    if "timestamp" in df.columns:
                        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                            df["timestamp"] = pd.to_datetime(df["timestamp"])

                        # 添加来源日期信息，用于调试和验证
                        df["source_date"] = day
                        df["symbol"] = symbol

                        # 只保留需要的列
                        all_klines.append(
                            df[["timestamp", "source_date", "symbol", "close"]]
                        )

                except Exception as e:
                    logger.warning(f"读取{symbol} {day}的K线数据失败: {e}")

        if not all_klines:
            raise ValueError("没有加载到任何K线数据")

        # 合并所有K线数据
        combined_df = pd.concat(all_klines, ignore_index=True)

        # 按时间戳和品种排序，确保时间序列正确
        combined_df = combined_df.sort_values(["timestamp", "symbol"]).reset_index(
            drop=True
        )

        # 计算每个品种的未来收益率
        returns_df = pd.DataFrame()
        returns_df["timestamp"] = combined_df["timestamp"].unique()
        returns_df = returns_df.sort_values("timestamp").reset_index()

        # 为每个品种单独计算收益率
        for symbol in self.symbols:
            symbol_data = combined_df[combined_df["symbol"] == symbol].copy()
            symbol_data["next_return"] = (
                symbol_data["close"].pct_change(ret_step).shift(-ret_step)
            )

            # 使用正确排序的时间戳作为基准进行合并
            symbol_returns = symbol_data[["timestamp", "next_return"]].rename(
                columns={"next_return": f"{symbol}_next_return"}
            )
            returns_df = pd.merge(
                returns_df, symbol_returns, on="timestamp", how="left"
            )

        # 添加日期列（基于时间戳），便于后续处理
        returns_df["date"] = returns_df["timestamp"].dt.strftime("%Y%m%d")

        logger.info(
            f"成功加载 {len(self.symbols)} 个品种的收益率数据, {len(returns_df)} 行"
        )

        return returns_df

    def generate_features(
        self, factor_df: pd.DataFrame, windows: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """
        基于原始因子生成额外特征

        Args:
            factor_df: 因子数据框
            windows: 移动窗口大小列表

        Returns:
            增强后的特征数据框
        """
        logger.info("开始生成衍生特征...")

        # 复制原始数据框以避免修改原始数据
        df = factor_df.copy()
        factor_columns = [col for col in df.columns if col not in ["timestamp", "date"]]

        # 按symbol分组生成特征
        for symbol in tqdm(self.symbols, desc="生成衍生特征"):
            symbol_cols = [
                col for col in factor_columns if symbol.lower().replace("/", "_") in col
            ]

            if not symbol_cols:
                continue

            # 为每个因子生成移动平均、标准差、变化率等特征
            for col in symbol_cols:
                for window in windows:
                    # 移动平均
                    df[f"{col}_ma_{window}"] = (
                        df[col].rolling(window=window, min_periods=1).mean()
                    )

                    # 移动标准差
                    df[f"{col}_std_{window}"] = (
                        df[col].rolling(window=window, min_periods=1).std()
                    )

                    # Z-Score
                    df[f"{col}_zscore_{window}"] = (
                        df[col] - df[f"{col}_ma_{window}"]
                    ) / df[f"{col}_std_{window}"].replace(0, 1)

                    # 动量（变化率）
                    df[f"{col}_mom_{window}"] = df[col] / df[col].shift(window) - 1

                    # 相对强度
                    df[f"{col}_rs_{window}"] = df[col] / df[f"{col}_ma_{window}"]

        # 填充NaN值
        df = df.fillna(method="bfill").fillna(method="ffill").fillna(0)

        # 移除无穷大值
        df = df.replace([np.inf, -np.inf], 0)

        logger.info(
            f"特征生成完成，从 {len(factor_columns)} 个原始特征生成 {len(df.columns) - len(factor_df.columns)} 个衍生特征"
        )

        return df

    def prepare_model_data(
        self,
        factors_to_use: Optional[List[str]] = None,
        target_symbol: Optional[str] = None,
        lookback_periods: int = 10,
        generate_features: bool = True,
    ) -> Tuple[dict, List[str]]:
        """
        准备用于模型训练的数据

        Args:
            factors_to_use: 要使用的因子列表，如果为None则使用所有因子
            target_symbol: 目标品种，如果为None则使用所有品种的平均收益率
            lookback_periods: 向前看的时间步数
            generate_features: 是否生成衍生特征

        Returns:
            准备好的数据和实际使用的因子列表
        """
        # 获取因子数据
        factor_df, loaded_factors, factor_columns = self.load_factor_data(
            factors_to_use
        )

        # 获取收益率数据
        returns_df = self.load_target_returns(config.ret_frequency)

        # 合并因子和收益率数据
        merged_df = pd.merge(
            factor_df, returns_df, on=["timestamp", "date"], how="inner"
        )
        logger.info(f"合并后的数据: {len(merged_df)} 行")

        # 生成衍生特征（如果需要）
        if generate_features:
            merged_df = self.generate_features(merged_df)

        # 去除包含NaN的行
        nan_count_before = len(merged_df)
        merged_df = merged_df.dropna()
        logger.info(
            f"去除NaN后的数据: {len(merged_df)} 行 (删除了 {nan_count_before - len(merged_df)} 行)"
        )

        # 准备目标变量
        if target_symbol is None:
            # 使用所有品种的平均收益率
            return_columns = [
                col for col in merged_df.columns if col.endswith("_next_return")
            ]
            merged_df["target"] = merged_df[return_columns].mean(axis=1)
        else:
            merged_df["target"] = merged_df[f"{target_symbol}_next_return"]

        # 特征列和目标列
        feature_columns = [
            col
            for col in merged_df.columns
            if col not in ["timestamp", "date", "target"] + return_columns
        ]

        # 为LightGBM模型添加时间特征
        merged_df["hour"] = merged_df["timestamp"].dt.hour
        merged_df["minute"] = merged_df["timestamp"].dt.minute
        merged_df["day_of_week"] = merged_df["timestamp"].dt.dayofweek
        merged_df["day_of_month"] = merged_df["timestamp"].dt.day
        merged_df["week_of_year"] = merged_df["timestamp"].dt.isocalendar().week
        merged_df["month"] = merged_df["timestamp"].dt.month

        # 添加时间特征后，更新特征列
        time_features = [
            "hour",
            "minute",
            "day_of_week",
            "day_of_month",
            "week_of_year",
            "month",
        ]
        feature_columns = feature_columns + time_features

        # 划分训练、验证和测试集（按时间顺序）
        merged_df = merged_df.sort_values("timestamp")

        # 使用最后15%的数据作为测试集
        train_val_size = int(len(merged_df) * 0.85)
        train_size = int(train_val_size * 0.8)

        # 划分数据集
        train_df = merged_df.iloc[:train_size]
        val_df = merged_df.iloc[train_size:train_val_size]
        test_df = merged_df.iloc[train_val_size:]

        logger.info(
            f"训练集: {len(train_df)} 行, 验证集: {len(val_df)} 行, 测试集: {len(test_df)} 行"
        )

        # 标准化特征（使用训练集的均值和标准差）
        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_df[feature_columns])
        val_features = scaler.transform(val_df[feature_columns])
        test_features = scaler.transform(test_df[feature_columns])

        # 准备LGBM数据集
        X_train = train_features
        y_train = train_df["target"].values

        X_val = val_features
        y_val = val_df["target"].values

        X_test = test_features
        y_test = test_df["target"].values

        # 保存数据
        data = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "feature_names": feature_columns,
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "scaler": scaler,
        }

        return data, loaded_factors


def optimize_lgbm_hyperparams(data: dict, random_state: int = 42, n_trials: int = 20):
    """
    使用Optuna优化LightGBM超参数
    """
    import optuna
    from optuna.integration import LightGBMTunerCV

    logger.info("开始超参数优化...")

    # 创建数据集
    train_data = lgb.Dataset(data["X_train"], label=data["y_train"])
    valid_data = lgb.Dataset(data["X_val"], label=data["y_val"], reference=train_data)

    # 定义目标函数
    def objective(trial):
        param = {
            "boosting_type": "gbdt",
            "objective": "regression",
            "metric": "rmse",
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "random_state": random_state,
        }

        # 时间序列交叉验证
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = []

        for train_idx, val_idx in tscv.split(data["X_train"]):
            X_train_cv, y_train_cv = (
                data["X_train"][train_idx],
                data["y_train"][train_idx],
            )
            X_val_cv, y_val_cv = data["X_train"][val_idx], data["y_train"][val_idx]

            model = lgb.LGBMRegressor(**param)
            model.fit(
                X_train_cv,
                y_train_cv,
                eval_set=[(X_val_cv, y_val_cv)],
                eval_metric="rmse",
                early_stopping_rounds=50,
                verbose=False,
            )

            preds = model.predict(X_val_cv)
            rmse = np.sqrt(mean_squared_error(y_val_cv, preds))
            cv_scores.append(rmse)

        return np.mean(cv_scores)

    # 创建学习任务
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    # 获取最佳参数
    best_params = study.best_params
    best_params["objective"] = "regression"
    best_params["metric"] = "rmse"
    best_params["boosting_type"] = "gbdt"
    best_params["random_state"] = random_state

    logger.info(f"最佳超参数: {best_params}")
    logger.info(f"最佳RMSE: {study.best_value:.6f}")

    return best_params


def train_lgbm_model(data: dict, params: dict = None, save_model: bool = True):
    """
    训练LightGBM模型

    Args:
        data: 准备好的数据字典
        params: LightGBM参数字典，如果为None则使用默认参数
        save_model: 是否保存模型

    Returns:
        训练好的模型和评估结果
    """
    if params is None:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 7,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
        }

    logger.info("开始训练LightGBM模型...")
    logger.info(f"模型参数: {params}")

    # 创建训练和验证数据集
    train_data = lgb.Dataset(
        data["X_train"], label=data["y_train"], feature_name=data["feature_names"]
    )
    valid_data = lgb.Dataset(data["X_val"], label=data["y_val"], reference=train_data)

    # 训练模型
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, valid_data],
        valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(100)],
    )

    # 在测试集上评估模型
    y_pred = model.predict(data["X_test"], num_iteration=model.best_iteration)

    # 计算评估指标
    rmse = np.sqrt(mean_squared_error(data["y_test"], y_pred))
    r2 = r2_score(data["y_test"], y_pred)

    # 计算IC（信息系数）
    ic = np.corrcoef(y_pred, data["y_test"])[0, 1]

    logger.info(f"测试集RMSE: {rmse:.6f}")
    logger.info(f"测试集R²: {r2:.6f}")
    logger.info(f"测试集IC: {ic:.6f}")

    # 保存模型
    if save_model:
        model_path = os.path.join(config.logdir, "best_lgbm_model.txt")
        model.save_model(model_path)
        logger.info(f"模型已保存到: {model_path}")

        # 保存特征名称和缩放器
        joblib.dump(
            data["feature_names"], os.path.join(config.logdir, "feature_names.pkl")
        )
        joblib.dump(data["scaler"], os.path.join(config.logdir, "feature_scaler.pkl"))

    # 创建预测结果DataFrame
    test_df = data["test_df"].copy()
    test_df["predicted"] = y_pred

    return model, {
        "rmse": rmse,
        "r2": r2,
        "ic": ic,
        "test_predictions": test_df[["timestamp", "target", "predicted"]],
        "feature_importance": model.feature_importance(importance_type="gain"),
    }


def analyze_feature_importance(model, feature_names: List[str], top_n: int = 20):
    """
    分析和可视化特征重要性

    Args:
        model: 训练好的LightGBM模型
        feature_names: 特征名称列表
        top_n: 显示前N个最重要特征
    """
    # 获取特征重要性
    importance = model.feature_importance(importance_type="gain")

    # 创建特征重要性DataFrame
    feature_importance = pd.DataFrame(
        {"Feature": feature_names, "Importance": importance}
    ).sort_values("Importance", ascending=False)

    # 保存特征重要性
    feature_importance.to_csv(
        os.path.join(config.logdir, "lgbm_feature_importance.csv"), index=False
    )

    # 可视化特征重要性
    plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance", y="Feature", data=feature_importance.head(top_n))
    plt.title(f"Top {top_n} Feature Importance (Gain)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "lgbm_feature_importance.png"), dpi=300)
    plt.close()

    # 按原始因子分组的特征重要性
    factor_groups = {}

    for feature, importance_value in zip(feature_names, importance):
        # 提取原始因子名称（如果是衍生特征）
        parts = feature.split("_")
        if len(parts) > 2 and parts[-2] in ["ma", "std", "zscore", "mom", "rs"]:
            # 衍生特征，格式为：原始因子_特征类型_窗口大小
            base_name = "_".join(parts[:-2])
        else:
            # 原始特征
            base_name = feature

        if base_name not in factor_groups:
            factor_groups[base_name] = 0
        factor_groups[base_name] += importance_value

    # 创建因子组重要性DataFrame
    factor_group_importance = pd.DataFrame(
        {
            "Factor": list(factor_groups.keys()),
            "Importance": list(factor_groups.values()),
        }
    ).sort_values("Importance", ascending=False)

    # 保存因子组重要性
    factor_group_importance.to_csv(
        os.path.join(config.logdir, "lgbm_factor_group_importance.csv"), index=False
    )

    # 可视化因子组重要性
    plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance", y="Factor", data=factor_group_importance.head(top_n))
    plt.title(f"Top {top_n} Factor Group Importance")
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.logdir, "lgbm_factor_group_importance.png"), dpi=300
    )
    plt.close()

    return feature_importance, factor_group_importance


def evaluate_trading_strategy(
    prediction_df: pd.DataFrame,
    threshold: float = 0.0005,
    transaction_cost: float = 0.0005,
):
    """
    评估简单的交易策略：
    - 预测收益率 > threshold: 做多
    - 预测收益率 < -threshold: 做空
    - 其他: 不交易
    """
    df = prediction_df.copy()

    # 生成信号
    df["signal"] = 0
    df.loc[df["predicted"] > threshold, "signal"] = 1  # 多头信号
    df.loc[df["predicted"] < -threshold, "signal"] = -1  # 空头信号

    # 计算策略收益率（考虑交易成本）
    df["strategy_return"] = df["signal"] * df["target"]

    # 计算交易次数和交易成本
    df["signal_diff"] = df["signal"].diff().fillna(0)
    df["trade"] = (df["signal_diff"] != 0).astype(int)
    df["cost"] = df["trade"] * transaction_cost

    # 考虑交易成本后的策略收益
    df["strategy_return_net"] = df["strategy_return"] - df["cost"]

    # 计算累积收益
    df["cum_actual"] = (1 + df["target"]).cumprod() - 1
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1
    df["cum_strategy_net"] = (1 + df["strategy_return_net"]).cumprod() - 1

    # 计算绩效指标
    total_trades = df["trade"].sum()
    win_ratio = (
        df.loc[df["strategy_return"] > 0, "strategy_return"].count() / total_trades
        if total_trades > 0
        else 0
    )

    strategy_return = df["strategy_return"].mean() * 252  # 年化收益
    strategy_return_net = df["strategy_return_net"].mean() * 252

    strategy_sharpe = (
        df["strategy_return"].mean() / df["strategy_return"].std() * np.sqrt(252)
        if df["strategy_return"].std() > 0
        else 0
    )
    strategy_sharpe_net = (
        df["strategy_return_net"].mean()
        / df["strategy_return_net"].std()
        * np.sqrt(252)
        if df["strategy_return_net"].std() > 0
        else 0
    )

    # 计算最大回撤
    def calculate_max_drawdown(returns):
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns / running_max) - 1
        return drawdown.min()

    max_drawdown = calculate_max_drawdown(df["strategy_return_net"])

    # 打印结果
    logger.info(f"总交易次数: {total_trades}")
    logger.info(f"胜率: {win_ratio:.4f}")
    logger.info(f"年化策略收益率 (不考虑成本): {strategy_return:.6f}")
    logger.info(f"年化策略收益率 (考虑成本): {strategy_return_net:.6f}")
    logger.info(f"策略Sharpe比率 (不考虑成本): {strategy_sharpe:.4f}")
    logger.info(f"策略Sharpe比率 (考虑成本): {strategy_sharpe_net:.4f}")
    logger.info(f"最大回撤: {max_drawdown:.4f}")

    # 可视化策略收益
    plt.figure(figsize=(12, 6))
    plt.plot(df["timestamp"], df["cum_actual"], label="Benchmark (Buy & Hold)")
    plt.plot(df["timestamp"], df["cum_strategy"], label="Strategy (before costs)")
    plt.plot(df["timestamp"], df["cum_strategy_net"], label="Strategy (after costs)")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.title("Trading Strategy Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.logdir, "lgbm_trading_strategy_performance.png"), dpi=300
    )
    plt.close()

    # 保存交易结果
    df.to_csv(os.path.join(config.logdir, "lgbm_trading_results.csv"), index=False)

    return {
        "total_trades": total_trades,
        "win_ratio": win_ratio,
        "strategy_return": strategy_return,
        "strategy_return_net": strategy_return_net,
        "strategy_sharpe": strategy_sharpe,
        "strategy_sharpe_net": strategy_sharpe_net,
        "max_drawdown": max_drawdown,
        "results_df": df,
    }


def plot_prediction_vs_actual(prediction_df: pd.DataFrame):
    """
    绘制预测值与实际值的比较图
    """
    # 计算预测值和实际值之间的相关性
    correlation = np.corrcoef(prediction_df["predicted"], prediction_df["target"])[0, 1]

    plt.figure(figsize=(10, 6))
    plt.scatter(prediction_df["target"], prediction_df["predicted"], alpha=0.5)
    plt.xlabel("Actual Returns")
    plt.ylabel("Predicted Returns")
    plt.title(f"Predicted vs Actual Returns (Correlation: {correlation:.4f})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "lgbm_prediction_vs_actual.png"), dpi=300)
    plt.close()

    # 绘制预测值和实际值随时间的变化
    plt.figure(figsize=(12, 6))
    plt.plot(
        prediction_df["timestamp"], prediction_df["target"], label="Actual", alpha=0.7
    )
    plt.plot(
        prediction_df["timestamp"],
        prediction_df["predicted"],
        label="Predicted",
        alpha=0.7,
    )
    plt.xlabel("Date")
    plt.ylabel("Returns")
    plt.title("Predicted and Actual Returns Over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "lgbm_returns_over_time.png"), dpi=300)
    plt.close()


def main():
    """主函数"""
    # 设置随机种子
    np.random.seed(42)

    # 加载数据
    data_loader = FactorDataLoader(
        start_date=config.start_date,
        end_date=config.end_date,
        frequency=config.frequency,
        symbols=config.symbols,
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
    data, used_factors = data_loader.prepare_model_data(
        factors_to_use=factors_to_use, generate_features=False  # 生成衍生特征
    )

    # TODO:优化超参数（可选）
    # best_params = optimize_lgbm_hyperparams(data, n_trials=20)

    # 使用预设参数训练模型
    best_params = {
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
    )

    # 绘制预测vs实际对比图
    plot_prediction_vs_actual(results["test_predictions"])

    # 保存模型配置和结果
    model_summary = {
        "model_config": best_params,
        "performance": {
            "rmse": float(results["rmse"]),
            "r2": float(results["r2"]),
            "ic": float(results["ic"]),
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
        "top_factors": feature_importance["Feature"].tolist()[:20],
        "used_factors": used_factors,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 保存结果摘要
    with open(os.path.join(config.logdir, "lgbm_results_summary.json"), "w") as f:
        json.dump(model_summary, f, indent=4)

    logger.info("LightGBM模型训练和评估完成!")

    # 返回模型和结果
    return model, results, trading_results, used_factors


if __name__ == "__main__":
    main()
