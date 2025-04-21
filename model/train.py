#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多因子LSTM预测模型
从mapping文件读取因子信息，使用LSTM预测未来收益率
"""

import os
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import logging
from typing import List, Dict, Tuple, Optional
import sys
from tqdm import tqdm

# 导入项目配置
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/model_training.log"),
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
        加载指定因子的所有数据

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
        combined_df = combined_df.sort_values(by=["timestamp"]).reset_index(drop=True)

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
        加载目标收益率数据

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

        # 存储每个symbol的收益率数据
        symbol_returns = {}

        for symbol in tqdm(self.symbols, desc="加载收益率数据"):
            dfs = []
            for day in self.date_range:
                try:
                    # 获取当天的K线数据
                    df = pd.read_parquet(
                        os.path.join(
                            config.datadir,
                            "future/kline",
                            day,
                            self.frequency,
                            f"{symbol.lower().replace('/', '_')}.parquet",
                        )
                    )
                    # 确保时间戳是datetime类型
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    df["date"] = day
                    # 计算未来收益率
                    df[f"{symbol}_next_return"] = (
                        df["close"].pct_change(ret_step).shift(-ret_step)
                    )
                    dfs.append(df[["timestamp", "date", f"{symbol}_next_return"]])
                except Exception as e:
                    logger.warning(f"读取{symbol} {day}的K线数据失败: {e}")
                    continue

            if dfs:
                symbol_returns[symbol] = pd.concat(dfs, ignore_index=True)

        # 合并所有symbol的收益率数据
        returns_df = None
        for symbol, df in symbol_returns.items():
            if returns_df is None:
                returns_df = df
            else:
                returns_df = pd.merge(
                    returns_df, df, on=["timestamp", "date"], how="outer"
                )

        if returns_df is None:
            raise ValueError("没有加载到任何收益率数据")

        returns_df = returns_df.sort_values(by=["timestamp"]).reset_index(drop=True)

        logger.info(
            f"成功加载 {len(self.symbols)} 个品种的收益率数据, {len(returns_df)} 行"
        )

        return returns_df

    def prepare_model_data(
        self,
        factors_to_use: Optional[List[str]] = None,
        sequence_length: int = 10,
        target_symbol: Optional[str] = None,
    ) -> Tuple[dict, List[str]]:
        """
        准备用于模型训练的数据

        Args:
            factors_to_use: 要使用的因子列表，如果为None则使用所有因子
            sequence_length: LSTM序列长度
            target_symbol: 目标品种，如果为None则使用所有品种的平均收益率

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

        # 数据标准化（按时间排序后的滚动标准化）
        merged_df = merged_df.sort_values(by="timestamp").reset_index(drop=True)

        # 准备特征和目标数据
        features = merged_df[factor_columns].values
        targets = merged_df["target"].values
        timestamps = merged_df["timestamp"].values

        # 创建序列数据
        X, y, ts = [], [], []
        for i in range(len(features) - sequence_length):
            X.append(features[i : i + sequence_length])
            y.append(targets[i + sequence_length])
            ts.append(timestamps[i + sequence_length])

        X = np.array(X)
        y = np.array(y)
        ts = np.array(ts)

        # 划分训练、验证和测试集（按时间顺序）
        train_size = int(len(X) * 0.7)
        val_size = int(len(X) * 0.15)

        X_train, y_train = X[:train_size], y[:train_size]
        X_val, y_val = (
            X[train_size : train_size + val_size],
            y[train_size : train_size + val_size],
        )
        X_test, y_test = X[train_size + val_size :], y[train_size + val_size :]
        ts_test = ts[train_size + val_size :]

        # 特征标准化（使用训练集的均值和标准差）
        train_mean = np.mean(X_train.reshape(-1, X_train.shape[-1]), axis=0)
        train_std = np.std(X_train.reshape(-1, X_train.shape[-1]), axis=0)
        train_std[train_std == 0] = 1  # 避免除以零

        X_train = (X_train - train_mean) / train_std
        X_val = (X_val - train_mean) / train_std
        X_test = (X_test - train_mean) / train_std

        # 转换为PyTorch张量
        X_train = torch.FloatTensor(X_train)
        y_train = torch.FloatTensor(y_train)
        X_val = torch.FloatTensor(X_val)
        y_val = torch.FloatTensor(y_val)
        X_test = torch.FloatTensor(X_test)
        y_test = torch.FloatTensor(y_test)

        logger.info(
            f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}"
        )

        data = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "ts_test": ts_test,
            "feature_names": factor_columns,
            "means": train_mean,
            "stds": train_std,
        }

        return data, loaded_factors


class LSTMModel(nn.Module):
    """LSTM收益率预测模型"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        """
        初始化LSTM模型

        Args:
            input_dim: 输入特征维度
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            dropout: Dropout比例
        """
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 输出层
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        # LSTM层
        lstm_out, _ = self.lstm(x)  # [batch_size, seq_len, hidden_dim]

        # 注意力权重
        attn_weights = torch.softmax(
            self.attention(lstm_out), dim=1
        )  # [batch_size, seq_len, 1]

        # 应用注意力
        context = torch.sum(attn_weights * lstm_out, dim=1)  # [batch_size, hidden_dim]

        # 输出层
        output = self.fc(context).squeeze(-1)  # [batch_size]

        return output


class EarlyStopping:
    """早停机制"""

    def __init__(
        self, patience: int = 10, min_delta: float = 0, path: str = "best_model.pt"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float, model: nn.Module):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                logger.info(f"早停! 验证集损失在 {self.patience} 轮内没有改善")


def train_model(
    data: dict,
    model: nn.Module,
    epochs: int = 100,
    lr: float = 0.001,
    batch_size: int = 64,
    weight_decay: float = 1e-5,
    patience: int = 10,
    model_path: str = "best_lstm_model.pt",
):
    """训练LSTM模型"""

    # 准备数据加载器
    train_dataset = TensorDataset(data["X_train"], data["y_train"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = TensorDataset(data["X_val"], data["y_val"])
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience // 2, verbose=True
    )

    # 早停机制
    early_stopping = EarlyStopping(patience=patience, path=model_path)

    # 训练循环
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()

            # 梯度裁剪以防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        # 验证阶段
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        # 更新学习率
        scheduler.step(val_loss)

        # 检查早停
        early_stopping(val_loss, model)

        logger.info(
            f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
        )

        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            break

    # 加载最佳模型
    model.load_state_dict(torch.load(model_path))

    # 评估
    model.eval()
    with torch.no_grad():
        train_preds = model(data["X_train"]).numpy()
        val_preds = model(data["X_val"]).numpy()
        test_preds = model(data["X_test"]).numpy()

    # 计算性能指标
    train_mse = np.mean((train_preds - data["y_train"].numpy()) ** 2)
    val_mse = np.mean((val_preds - data["y_val"].numpy()) ** 2)
    test_mse = np.mean((test_preds - data["y_test"].numpy()) ** 2)

    logger.info(f"训练集MSE: {train_mse:.6f}")
    logger.info(f"验证集MSE: {val_mse:.6f}")
    logger.info(f"测试集MSE: {test_mse:.6f}")

    # 计算测试集的IC
    test_corr = np.corrcoef(test_preds, data["y_test"].numpy())[0, 1]
    logger.info(f"测试集IC: {test_corr:.6f}")

    # 可视化训练过程
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")

    plt.subplot(1, 2, 2)
    plt.scatter(data["y_test"].numpy(), test_preds, alpha=0.5)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Test Set: Actual vs Predicted (IC={test_corr:.4f})")

    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "lstm_training_results.png"), dpi=300)

    # 存储预测结果
    prediction_df = pd.DataFrame(
        {
            "timestamp": data["ts_test"],
            "actual": data["y_test"].numpy(),
            "predicted": test_preds,
        }
    )
    prediction_df["timestamp"] = pd.to_datetime(prediction_df["timestamp"])
    prediction_df = prediction_df.sort_values("timestamp")
    prediction_df.to_csv(
        os.path.join(config.logdir, "lstm_predictions.csv"), index=False
    )

    return {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_mse": train_mse,
        "val_mse": val_mse,
        "test_mse": test_mse,
        "test_ic": test_corr,
        "prediction_df": prediction_df,
    }


def evaluate_trading_strategy(
    prediction_df: pd.DataFrame,
    threshold: float = 0.0,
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
    df["strategy_return"] = df["signal"] * df["actual"]

    # 计算交易次数和交易成本
    df["signal_diff"] = df["signal"].diff().fillna(0)
    df["trade"] = (df["signal_diff"] != 0).astype(int)
    df["cost"] = df["trade"] * transaction_cost

    # 考虑交易成本后的策略收益
    df["strategy_return_net"] = df["strategy_return"] - df["cost"]

    # 计算累积收益
    df["cum_actual"] = (1 + df["actual"]).cumprod() - 1
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod() - 1
    df["cum_strategy_net"] = (1 + df["strategy_return_net"]).cumprod() - 1

    # 计算绩效指标
    total_trades = df["trade"].sum()
    win_ratio = (
        df.loc[df["strategy_return"] > 0, "strategy_return"].count() / total_trades
        if total_trades > 0
        else 0
    )

    strategy_return = df["strategy_return"].mean()
    strategy_return_net = df["strategy_return_net"].mean()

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
        max_dd = 0
        peak = cum_returns.iloc[0]

        for value in cum_returns:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd

        return max_dd

    max_drawdown = calculate_max_drawdown(df["strategy_return_net"])

    # 打印结果
    logger.info(f"总交易次数: {total_trades}")
    logger.info(f"胜率: {win_ratio:.4f}")
    logger.info(f"策略平均收益率 (不考虑成本): {strategy_return:.6f}")
    logger.info(f"策略平均收益率 (考虑成本): {strategy_return_net:.6f}")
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
        os.path.join(config.logdir, "trading_strategy_performance.png"), dpi=300
    )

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


def feature_importance_analysis(model: nn.Module, data: dict, feature_names: List[str]):
    """分析特征重要性"""
    model.eval()
    X_test = data["X_test"].clone()

    # 基准预测误差
    with torch.no_grad():
        baseline_preds = model(X_test).numpy()
    baseline_mse = np.mean((baseline_preds - data["y_test"].numpy()) ** 2)

    # 计算每个特征的重要性
    feature_importance = {}
    feature_count = X_test.shape[2]

    for i in range(feature_count):
        # 保存原始值
        original_values = X_test[:, :, i].clone()

        # 打乱该特征的值
        X_test[:, :, i] = torch.roll(original_values, shifts=1, dims=0)

        # 预测并计算新的MSE
        with torch.no_grad():
            shuffled_preds = model(X_test).numpy()
        shuffled_mse = np.mean((shuffled_preds - data["y_test"].numpy()) ** 2)

        # 计算MSE增加量作为重要性
        importance = (shuffled_mse - baseline_mse) / baseline_mse
        feature_importance[feature_names[i]] = importance

        # 恢复原始值
        X_test[:, :, i] = original_values

    # 排序并绘制特征重要性
    sorted_importance = {
        k: v
        for k, v in sorted(
            feature_importance.items(), key=lambda item: item[1], reverse=True
        )
    }

    # 绘制前20个最重要特征
    top_n = 20
    top_features = list(sorted_importance.keys())[:top_n]
    top_values = list(sorted_importance.values())[:top_n]

    plt.figure(figsize=(12, 8))
    plt.barh(top_features, top_values)
    plt.xlabel("Importance Score")
    plt.title(f"Top {top_n} Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(config.logdir, "feature_importance.png"), dpi=300)

    return sorted_importance


def main():
    """主函数"""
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
    except:
        factors_to_use = None
        logger.info("未能从CSV文件加载因子，将使用所有可用因子")

    # 准备模型数据
    sequence_length = 20  # LSTM序列长度
    data, used_factors = data_loader.prepare_model_data(
        factors_to_use=factors_to_use, sequence_length=sequence_length
    )

    # 初始化模型
    input_dim = data["X_train"].shape[2]
    hidden_dim = 128
    num_layers = 2
    dropout = 0.3

    model = LSTMModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )

    logger.info(
        f"初始化LSTM模型: 输入维度 {input_dim}, 隐藏层维度 {hidden_dim}, LSTM层数 {num_layers}"
    )

    # 训练模型
    model_path = os.path.join(config.logdir, "best_lstm_model.pt")
    training_results = train_model(
        data=data,
        model=model,
        epochs=200,
        lr=0.001,
        batch_size=64,
        weight_decay=1e-5,
        patience=20,
        model_path=model_path,
    )

    # 评估交易策略
    strategy_results = evaluate_trading_strategy(
        prediction_df=training_results["prediction_df"],
        threshold=0.0005,  # 设置阈值
        transaction_cost=0.0005,  # 设置交易成本
    )

    # 分析特征重要性
    importance = feature_importance_analysis(
        model=model, data=data, feature_names=data["feature_names"]
    )

    # 保存重要特征
    importance_df = pd.DataFrame(
        [(k, v) for k, v in importance.items()], columns=["feature", "importance"]
    )
    importance_df.to_csv(
        os.path.join(config.logdir, "feature_importance.csv"), index=False
    )

    # 保存模型配置和结果
    results_summary = {
        "model_config": {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "sequence_length": sequence_length,
        },
        "training_results": {
            "train_mse": training_results["train_mse"],
            "val_mse": training_results["val_mse"],
            "test_mse": training_results["test_mse"],
            "test_ic": training_results["test_ic"],
        },
        "strategy_results": {
            "total_trades": strategy_results["total_trades"],
            "win_ratio": strategy_results["win_ratio"],
            "strategy_return": strategy_results["strategy_return"],
            "strategy_return_net": strategy_results["strategy_return_net"],
            "strategy_sharpe": strategy_results["strategy_sharpe"],
            "strategy_sharpe_net": strategy_results["strategy_sharpe_net"],
            "max_drawdown": strategy_results["max_drawdown"],
        },
        "used_factors": used_factors,
    }

    # 保存结果摘要
    import json

    with open(os.path.join(config.logdir, "lstm_results_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=4)

    logger.info("LSTM模型训练和评估完成!")


if __name__ == "__main__":
    main()
