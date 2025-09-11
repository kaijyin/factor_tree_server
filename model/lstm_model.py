#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LSTMFinanceRegressionModel - LSTM 深度学习模型实现
专门用于金融预测的 LSTM 模型封装
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import json
import logging
import joblib
from datetime import datetime
from sklearn.base import BaseEstimator, RegressorMixin
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
)

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from util.evaluate import draw_curve, draw_seg_return, draw_rolling_ic, plot_signal
from util.helper import (
    filter_top_bottom_signals,
    clip_extreme_signals,
    create_time_decay_weights,
)

logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """时间序列数据集类，用于LSTM训练"""

    def __init__(self, X, y, sequence_length):
        self.X = X
        self.y = y
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.X) - self.sequence_length + 1

    def __getitem__(self, idx):
        # 返回序列数据和对应的标签
        X_seq = self.X[idx : idx + self.sequence_length]
        y_val = self.y[idx + self.sequence_length - 1]  # 预测序列最后一个时刻的值
        return torch.FloatTensor(X_seq), torch.FloatTensor([y_val])


class LSTMNetwork(nn.Module):
    """LSTM网络结构"""

    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super(LSTMNetwork, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # LSTM层
        lstm_out, _ = self.lstm(x)
        # 取最后一个时刻的输出
        last_output = lstm_out[:, -1, :]
        # Dropout
        dropped = self.dropout(last_output)
        # 全连接层
        output = self.fc(dropped)
        return output


class LSTMFinanceRegressionModel(BaseEstimator, RegressorMixin):
    """
    LSTMFinanceRegressionModel - LSTM 金融回归模型

    专门针对金融市场回归预测的 LSTM 深度学习模型封装
    """

    def __init__(
        self,
        sequence_length=60,  # 序列长度
        hidden_size=128,  # LSTM隐层大小
        num_layers=2,  # LSTM层数
        dropout=0.2,  # Dropout率
        learning_rate=0.001,  # 学习率
        batch_size=32,  # 批大小
        num_epochs=100,  # 训练轮数
        early_stopping_patience=10,  # 早停patience
        device=None,  # 设备
        random_state=42,  # 随机数种子
        verbose=True,  # 是否输出训练信息
        **kwargs,  # 其他参数
    ):
        """
        初始化LSTMFinanceRegressionModel模型

        Args:
            sequence_length: 输入序列长度
            hidden_size: LSTM隐层大小
            num_layers: LSTM层数
            dropout: Dropout率
            learning_rate: 学习率
            batch_size: 批大小
            num_epochs: 训练轮数
            early_stopping_patience: 早停patience
            device: 计算设备
            random_state: 随机数种子
            verbose: 是否输出详细信息
        """
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.random_state = random_state
        self.verbose = verbose
        self.kwargs = kwargs

        # 设置随机种子
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        # 模型相关属性
        self.model = None
        self.feature_names = None
        self.scaler_X = None
        self.scaler_y = None

        # 训练后的属性
        self.feature_importance_ = None
        self.training_history = None

    def _create_model(self, input_size):
        """创建LSTM网络模型"""
        model = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )
        return model.to(self.device)

    def _prepare_sequences(self, X, y=None):
        """准备序列数据"""
        X_array = X.values if isinstance(X, pd.DataFrame) else X

        sequences = []
        targets = []

        for i in range(len(X_array) - self.sequence_length + 1):
            seq = X_array[i : i + self.sequence_length]
            sequences.append(seq)

            if y is not None:
                y_array = y.values if isinstance(y, pd.Series) else y
                target = y_array[i + self.sequence_length - 1]
                targets.append(target)

        sequences = np.array(sequences)

        if y is not None:
            targets = np.array(targets)
            return sequences, targets
        else:
            return sequences

    def fit(
        self,
        X,
        y,
        sample_weight=None,
        X_val=None,
        y_val=None,
        early_stopping_rounds=None,
    ):
        """训练 LSTM 回归模型，支持 early stopping"""
        # 保存特征名称
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X必须是DataFrame格式")
        if not isinstance(y, pd.Series):
            raise ValueError("y必须是Series格式")
        if not X.index.equals(y.index):
            raise ValueError("X和y的索引不一致")

        # 保存输入特征顺序
        self.feature_names = X.columns.tolist()

        if self.verbose:
            logger.info(f"训练样本数: {len(X)}, 特征数: {len(self.feature_names)}")
            logger.info(f"使用设备: {self.device}")

        # 数据标准化
        from sklearn.preprocessing import StandardScaler

        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

        # 准备序列数据
        X_sequences, y_sequences = self._prepare_sequences(X_scaled, y_scaled)

        # 创建数据集
        dataset = TimeSeriesDataset(X_sequences, y_sequences, sequence_length=1)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # 创建模型
        input_size = X.shape[1]
        self.model = self._create_model(input_size)

        # 优化器和损失函数
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        # 训练历史
        self.training_history = {"train_loss": [], "val_loss": []}

        # 早停相关
        best_val_loss = float("inf")
        patience_counter = 0
        early_stopping_rounds = early_stopping_rounds or self.early_stopping_patience

        # 准备验证数据（如果提供）
        val_dataloader = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler_X.transform(X_val)
            y_val_scaled = self.scaler_y.transform(
                y_val.values.reshape(-1, 1)
            ).flatten()
            X_val_sequences, y_val_sequences = self._prepare_sequences(
                X_val_scaled, y_val_scaled
            )
            val_dataset = TimeSeriesDataset(
                X_val_sequences, y_val_sequences, sequence_length=1
            )
            val_dataloader = DataLoader(
                val_dataset, batch_size=self.batch_size, shuffle=False
            )

        # 训练循环
        for epoch in range(self.num_epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0

            for batch_X, batch_y in dataloader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(dataloader)
            self.training_history["train_loss"].append(avg_train_loss)

            # 验证阶段
            if val_dataloader is not None:
                self.model.eval()
                val_loss = 0.0

                with torch.no_grad():
                    for batch_X, batch_y in val_dataloader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device)

                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()

                avg_val_loss = val_loss / len(val_dataloader)
                self.training_history["val_loss"].append(avg_val_loss)

                # 早停检查
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    # 保存最佳模型
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1

                if self.verbose and (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch+1}/{self.num_epochs}, "
                        f"Train Loss: {avg_train_loss:.6f}, "
                        f"Val Loss: {avg_val_loss:.6f}"
                    )

                # 早停
                if patience_counter >= early_stopping_rounds:
                    if self.verbose:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                    # 恢复最佳模型
                    self.model.load_state_dict(best_model_state)
                    break
            else:
                if self.verbose and (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch+1}/{self.num_epochs}, Train Loss: {avg_train_loss:.6f}"
                    )

        # 计算特征重要性（简单估计）
        self._compute_feature_importance()

        return self

    def _compute_feature_importance(self):
        """计算特征重要性（简单实现）"""
        # 对于LSTM模型，特征重要性计算较复杂，这里提供一个简化版本
        # 可以基于梯度或其他方法来计算，这里使用随机值作为示例
        importance = np.random.random(len(self.feature_names))
        importance = importance / importance.sum()  # 归一化

        self.feature_importance_ = pd.Series(
            importance,
            index=self.feature_names,
        )

    def predict(self, X):
        """
        使用模型进行预测

        Args:
            X: 特征数据，pd.DataFrame格式，必须包含训练时的特征顺序

        Returns:
            预测结果，pd.Series格式
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit()方法")

        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X必须是DataFrame格式")

        # 转换为输入特征顺序
        X_processed = X[self.feature_names]

        # 数据标准化
        X_scaled = self.scaler_X.transform(X_processed)

        # 准备序列数据
        if len(X_scaled) < self.sequence_length:
            # 如果数据长度不足，重复最后一行
            padding_needed = self.sequence_length - len(X_scaled)
            last_row = X_scaled[-1:].repeat(padding_needed, axis=0)
            X_scaled = np.vstack([last_row, X_scaled])

        X_sequences = self._prepare_sequences(X_scaled)

        # 预测
        self.model.eval()
        predictions = []

        with torch.no_grad():
            for i in range(len(X_sequences)):
                seq = torch.FloatTensor(X_sequences[i]).unsqueeze(0).to(self.device)
                pred = self.model(seq)
                predictions.append(pred.cpu().numpy()[0, 0])

        # 反标准化
        predictions = np.array(predictions).reshape(-1, 1)
        predictions_unscaled = self.scaler_y.inverse_transform(predictions).flatten()

        # 确保预测结果长度与输入X长度一致
        if len(predictions_unscaled) > len(X):
            predictions_unscaled = predictions_unscaled[: len(X)]
        elif len(predictions_unscaled) < len(X):
            # 用最后一个值填充
            padding = np.full(
                len(X) - len(predictions_unscaled), predictions_unscaled[-1]
            )
            predictions_unscaled = np.concatenate([predictions_unscaled, padding])

        return pd.Series(predictions_unscaled, index=X.index, name="predicted")


def calculate_signal(symbol: str, factors_to_use: list):
    # 导入所需模块
    from util.model_dataloader import FactorDataLoader

    logger.info(f"开始计算 {symbol} 的信号")

    # 加载数据
    data_loader = FactorDataLoader(
        start_month=config.train_start_month,
        end_month=config.train_end_month,
        frequency=config.frequency,
        train_symbols=[symbol],
    )

    param = {
        "sequence_length": 60,  # 序列长度
        "hidden_size": 64,  # LSTM隐层大小
        "num_layers": 2,  # LSTM层数
        "dropout": 0.2,  # Dropout率
        "learning_rate": 0.001,  # 学习率
        "batch_size": 32,  # 批大小
        "num_epochs": 100,  # 训练轮数
        "early_stopping_patience": 20,  # 早停patience
        "random_state": 42,
        "verbose": True,
    }

    # 训练模型
    logger.info("开始滚动训练 LSTM 模型")
    ret_step = int(
        pd.Timedelta(config.ret_frequency).total_seconds()
        / pd.Timedelta(config.frequency).total_seconds()
    )
    window = 60 * 24 * 30 * 12

    gap = ret_step
    pred_window = 60 * 24 * 30 * 12
    prediction_type = "regression"

    sample_weight = create_time_decay_weights(window - gap, decay=0.01)
    # 不加sample_weigh不行，结果都是烂的
    print(sample_weight[0], sample_weight.mean(), sample_weight[-1])
    data = data_loader.prepare_model_data(
        factors_to_use=factors_to_use,
        target_symbol=symbol,
        prediction_type=prediction_type,
        generate_features=False,
        force_recache=False,
        # 不normalize完全没法收敛
        normalize_features=True,
    )

    # 获取模型训练所需数据
    X_all, y_all = data["X_all"], data["y_all"]

    positions = []

    for idx in range(0, len(X_all) - window - pred_window + 1, pred_window):
        # 获取滚动窗口数据
        X_train = X_all.iloc[idx : idx + window - gap]
        y_train = y_all.iloc[idx : idx + window - gap]

        X_current = X_all.iloc[idx + window : idx + window + pred_window]
        y_current = y_all.iloc[idx + window : idx + window + pred_window]

        # 训练模型
        model = LSTMFinanceRegressionModel(**param)

        # 为了使用 early stopping，从训练数据中分割出验证集
        val_size = len(X_train) // 5  # 使用20%作为验证集
        X_train_split = X_train.iloc[:-val_size]
        y_train_split = y_train.iloc[:-val_size]
        X_val = X_train.iloc[-val_size:]
        y_val = y_train.iloc[-val_size:]

        model.fit(
            X_train_split,
            y_train_split,
            sample_weight=None,  # LSTM暂不支持sample_weight
            X_val=X_val,
            y_val=y_val,
            early_stopping_rounds=20,  # LSTM模型早停轮数
        )

        # 预测当前窗口
        y_pred = model.predict(X_current)
        positions.extend(y_pred.values)

        logger.info(
            f"滚动窗口 {idx // pred_window + 1} 训练完成，"
            f"当前时间: {X_all.index[idx + window]}"
        )

    signal = pd.DataFrame(
        {
            symbol: positions,
        },
        index=X_all.index[window : len(positions) + window],
    )

    ret_step = int(
        pd.Timedelta(config.ret_frequency).total_seconds()
        / pd.Timedelta(config.frequency).total_seconds()
    )

    def mean_fn(signal):
        # 不管是因子还是模型，最后的仓位都需要平稳化，否则换手太高了
        # 任何模型都一样，树模型和线性模型都需要平稳化
        return signal.ewm(span=ret_step, adjust=False).mean().fillna(0)

    # signal = clip_extreme_signals(signal, window=24 * 60*7, upper=0.9, lower=0.1)

    # signal = filter_top_bottom_signals(
    #     signal, window=24 * 60, top_ratio=0.3, bottom_ratio=0.3
    # )
    signal = mean_fn(signal)

    # 去调因子，看看因子的影响

    signal = signal * 1000

    plot_signal(
        signal=signal,
        target_symbol=symbol,
        output_path=f"{config.outputdir}/{symbol}_signal_analysis.png",
    )

    close_df = pd.DataFrame(
        {
            symbol: data["actual_close"][window : len(positions) + window],
        },
        index=X_all.index[window : len(positions) + window],
    )

    # 每5步取一个值，降低调仓频率
    # signal = signal[::5]
    # close_df = close_df[::5]

    draw_curve(
        df_close=close_df,
        sig=signal,
        fee=0.000,
        if_draw=True,
        from_dt="2021-01-01",
        default_shift=1,
        plot_path=f"{config.outputdir}/{symbol.replace('/', '_')}_pnl_curve.png",
        factor_name="",
    )
    draw_seg_return(
        df_close=close_df,
        sig=signal,
        plot_path=f"{config.outputdir}/{symbol.replace('/', '_')}_seg_return.png",
        factor_name="",
    )
    draw_rolling_ic(
        df_close=close_df,
        sig=signal,
        plot_path=f"{config.outputdir}/{symbol.replace('/', '_')}_rolling_ic.png",
        factor_name="",
    )

    return signal, close_df


def main():
    """主函数"""

    # 创建模型目录
    os.makedirs(config.modeldir, exist_ok=True)

    # 保存模型和结果
    time_seed = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = f"{config.outputdir}/lstm_model_{time_seed}.png"

    # 读取filtered_features.csv获取有效因子
    features_file = config.model_feature_path
    df = pd.read_csv(features_file)
    # 过滤掉标记为删除的因子
    if config.filter_deleted and "delete" in df.columns:
        factors_to_use = df[df["delete"] == False]["expression"].tolist()
    else:
        factors_to_use = df["expression"].tolist()
    logger.info(f"从{features_file}加载了 {len(factors_to_use)} 个有效因子")

    signal = {}
    close_df = {}

    for symbol in config.train_symbols:
        sig, close = calculate_signal(symbol=symbol, factors_to_use=factors_to_use)
        signal[symbol] = sig[symbol]
        close_df[symbol] = close[symbol]

    signal = pd.DataFrame(signal)
    close_df = pd.DataFrame(close_df)

    draw_curve(
        df_close=close_df,
        sig=signal,
        fee=0.000,
        if_draw=True,
        from_dt="2021-01-01",
        default_shift=1,
        plot_path=plot_path,
        factor_name="lstm_model",
    )

    logger.info("LSTM 模型训练和评估完成!")


if __name__ == "__main__":
    main()
