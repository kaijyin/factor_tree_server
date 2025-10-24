"""
时间序列Transformer模型 - 因子维度注意力

===================== 时间序列Transformer vs 截面Transformer =====================

【时间序列Transformer】
- 将因子作为token，在因子维度做attention
- 输入: (batch, factor_num) - 每个时间点有多个因子值
- 输出: (batch, 1) - 预测该时间点的收益率
- 学习因子间的关系和重要性

【截面Transformer】
- 将标的作为token，在标的维度做attention
- 输入: (batch, n_factors, n_vars) - 多个标的的因子数据
- 输出: (batch, n_vars) - 每个标的的预测收益率

【数据流对比】
时间序列Transformer:
输入: (batch, factor_num) = (64, 10)
     ↓ 扩展为序列 (batch, factor_num, 1) 然后映射到d_model
处理: 10个因子之间计算attention权重
输出: (batch, 1) = (64, 1)

截面Transformer:
输入: (batch, n_factors, n_vars) = (64, 10, 50)
     ↓ 转置为 (batch, n_vars, n_factors) = (64, 50, 10)
处理: 50个标的之间计算attention权重
输出: (batch, n_vars) = (64, 50)
"""

import os
import sys
import logging
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.util.model_dataloader_cs import prepare_cs_model_data

from util.evaluate import PortfolioMetrics


class TimeSeriesDataset(Dataset):
    """
    时间序列数据集类

    将numpy数组转换为PyTorch Dataset，支持批量加载
    """

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        """
        初始化数据集

        Args:
            factor_data: 因子数据，shape (T, F)
            returns: 收益率数据，shape (T,)
        """
        self.factor_data = torch.FloatTensor(factor_data)  # (T, F)
        self.returns = torch.FloatTensor(returns)  # (T,)

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        return self.factor_data[idx], self.returns[idx]  # (F,), scalar


class TransformerTS(nn.Module):
    """
    时间序列Transformer: 在因子维度做attention

    深度学习模型，用于预测时间序列收益率

    核心思想：
    - 将因子作为token，在因子维度做attention
    - 学习不同因子之间的关系和重要性
    - 预测单个时间点的收益率

    例如：10个因子
    - 输入：每个时间点的10个因子值 -> (batch, 10)
    - 处理：在10个因子之间做attention，学习因子的重要性
    - 输出：该时间点的预测收益率 -> (batch, 1)
    """

    def __init__(
        self,
        factor_num: int,  # 因子数量（例如：10个因子）
        d_model: int = 128,  # Transformer内部的特征维度（隐藏层大小）
        n_heads: int = 8,  # 多头注意力的头数（并行计算8组attention）
        n_layers: int = 3,  # Transformer层数（堆叠3层）
        d_ff: int = 512,  # 前馈网络的隐藏层大小
        dropout: float = 0.1,  # Dropout概率，防止过拟合（随机丢弃10%的神经元）
        activation: str = "gelu",  # 激活函数类型（GELU是改进的ReLU）
    ):
        super().__init__()  # 调用父类nn.Module的初始化

        self.factor_num = factor_num  # 保存因子数量
        self.d_model = d_model  # 保存特征维度

        # ============ 1. 位置编码 ============
        # nn.Parameter: 可学习的参数（会在训练中更新）
        # 为每个因子学习一个位置向量，帮助模型区分不同因子
        # shape: (1, factor_num, d_model) = (1, 10, 128)
        # 例如：第1个因子的位置编码是pos_embedding[0, 0, :]
        self.pos_embedding = nn.Parameter(torch.randn(1, factor_num, d_model))

        # ============ 2. 因子嵌入层 ============
        # 将1维因子值映射到d_model维特征空间
        # 输入: (batch, factor_num) 输出: (batch, factor_num, d_model)
        self.factor_embedding = nn.Linear(1, d_model)

        # ============ 3. Transformer编码器 ============
        # TransformerEncoderLayer: Transformer的一层
        # 包含：Multi-Head Attention + Feed Forward Network + LayerNorm + Dropout
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,  # 输入和输出的特征维度（128）
            nhead=n_heads,  # 多头注意力的头数（8个头并行计算）
            dim_feedforward=d_ff,  # 前馈网络的中间层大小（512）
            dropout=dropout,  # Dropout比例（0.1表示随机丢弃10%）
            activation=activation,  # 激活函数（GELU）
            batch_first=True,  # 第一个维度是batch（方便处理）
        )

        # TransformerEncoder: 堆叠多层encoder_layer
        # 类似于堆叠多层卷积，每层提取更高级的特征
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,  # 单层的定义
            num_layers=n_layers,  # 堆叠3层
        )

        # ============ 4. 输出层 ============
        # 将Transformer输出的特征聚合为单个预测值
        # 使用平均池化 + 线性变换
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),  # (128, 64)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),  # (64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：数据在网络中的流动过程

        深度学习的核心：将输入数据经过多层变换，得到预测结果

        Args:
            x: 输入的因子数据
               shape (batch_size, factor_num)
               例如：(64, 10) 表示：
                 - 64个时间点（一个batch）
                 - 10个因子（如均线、成交量等）

        Returns:
            predictions: 预测的收益率
                        shape (batch_size, 1)
                        例如：(64, 1) 表示64个时间点的预测收益率
        """
        # ============ 步骤0: 获取数据维度 ============
        batch_size, factor_num = x.shape
        # 例如：batch_size=64, factor_num=10

        # ============ 步骤1: 因子嵌入 ============
        # 将每个因子值从1维扩展到d_model维
        # 输入: (64, 10) -> 重塑为 (64, 10, 1)
        x = x.unsqueeze(-1)  # (batch, factor_num, 1)

        # 线性变换: 将1维映射到d_model维
        # 输入: (64, 10, 1)  输出: (64, 10, 128)
        x = self.factor_embedding(x)  # (batch, factor_num, d_model)

        # ============ 步骤2: 添加位置编码 ============
        # 位置编码帮助模型区分不同的因子
        # pos_embedding shape: (1, 10, 128)
        # x shape: (64, 10, 128)
        # 广播相加：每个batch的每个因子都加上相同的位置编码
        # 例如：第1个因子总是加上pos_embedding[0, 0, :]
        x = x + self.pos_embedding

        # ============ 步骤3: Transformer编码 ============
        # 这是最核心的部分！
        # Transformer通过self-attention机制让每个因子"看到"其他所有因子
        # 例如：计算均线因子的新表示时，会考虑成交量、RSI等其他因子的信息
        #
        # Multi-Head Attention过程（简化理解）：
        # 1. 对于每个因子，计算它与其他因子的相关性（attention weights）
        # 2. 根据相关性，对其他因子的特征进行加权求和
        # 3. 通过前馈网络进一步变换
        # 4. 重复3次（n_layers=3）
        #
        # 输入: (64, 10, 128)  输出: (64, 10, 128)
        # 维度不变，但每个因子的特征向量已经融合了其他因子的信息
        x = self.transformer_encoder(x)  # (batch, factor_num, d_model)

        # ============ 步骤4: 聚合预测输出 ============
        # 将10个因子的特征聚合为单个预测值
        # 方法1: 平均池化 + 线性变换
        pooled_features = x.mean(dim=1)  # (batch, d_model) = (64, 128)
        predictions = self.output_layer(pooled_features)  # (batch, 1) = (64, 1)

        return predictions


def train_model(
    model: TransformerTS,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int = 100,
    lr: float = 0.001,
    patience: int = 10,
) -> Dict:
    """
    训练时间序列Transformer模型

    Args:
        model: 时间序列Transformer模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 计算设备（CPU或GPU）
        n_epochs: 训练轮数
        lr: 学习率
        patience: 早停耐心值

    Returns:
        training_history: 训练历史记录
    """
    logger.info("开始训练时间序列Transformer模型...")

    # 将模型移到设备上
    model = model.to(device)

    # 定义优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()  # 均方误差损失

    # 训练历史记录
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(n_epochs):
        # ============ 训练阶段 ============
        model.train()  # 设置为训练模式
        train_loss = 0.0
        train_count = 0

        for batch_idx, (factor_data, returns) in enumerate(train_loader):
            # 将数据移到设备上
            factor_data = factor_data.to(device)  # (batch, factor_num)
            returns = returns.to(device).unsqueeze(-1)  # (batch, 1)

            # 前向传播
            optimizer.zero_grad()  # 清零梯度
            predictions = model(factor_data)  # (batch, 1)

            # 计算损失
            loss = criterion(predictions, returns)

            # 反向传播
            loss.backward()  # 计算梯度
            optimizer.step()  # 更新参数

            train_loss += loss.item()
            train_count += 1

        avg_train_loss = train_loss / train_count
        train_losses.append(avg_train_loss)

        # ============ 验证阶段 ============
        model.eval()  # 设置为评估模式
        val_loss = 0.0
        val_count = 0

        with torch.no_grad():  # 验证时不计算梯度
            for factor_data, returns in val_loader:
                factor_data = factor_data.to(device)
                returns = returns.to(device).unsqueeze(-1)

                predictions = model(factor_data)
                loss = criterion(predictions, returns)

                val_loss += loss.item()
                val_count += 1

        avg_val_loss = val_loss / val_count
        val_losses.append(avg_val_loss)

        # ============ 早停检查 ============
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        # 打印进度
        if (epoch + 1) % 10 == 0:
            logger.info(
                f"Epoch {epoch+1}/{n_epochs}: "
                f"Train Loss: {avg_train_loss:.6f}, "
                f"Val Loss: {avg_val_loss:.6f}"
            )

        # 早停
        if patience_counter >= patience:
            logger.info(f"早停于第 {epoch+1} 轮")
            break

    logger.info("训练完成!")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
    }


def evaluate_model(
    model: TransformerTS,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict:
    """
    评估时间序列Transformer模型

    Args:
        model: 训练好的时间序列Transformer模型
        test_loader: 测试数据加载器
        device: 计算设备

    Returns:
        evaluation_results: 评估结果
    """
    logger.info("开始评估时间序列Transformer模型...")

    model.eval()
    all_predictions = []
    all_returns = []

    with torch.no_grad():
        for factor_data, returns in test_loader:
            factor_data = factor_data.to(device)
            returns = returns.to(device)

            predictions = model(factor_data)  # (batch, 1)
            predictions = predictions.squeeze(-1)  # (batch,)

            all_predictions.append(predictions.cpu().numpy())
            all_returns.append(returns.cpu().numpy())

    # 合并所有预测和真实值
    predictions = np.concatenate(all_predictions, axis=0)  # (T,)
    returns = np.concatenate(all_returns, axis=0)  # (T,)

    # 计算评估指标
    # 对于时间序列预测，我们计算相关性、MSE等指标
    mse = np.mean((predictions - returns) ** 2)
    mae = np.mean(np.abs(predictions - returns))

    # 计算相关系数
    correlation = np.corrcoef(predictions, returns)[0, 1] if len(predictions) > 1 else 0

    # 计算方向准确率（预测方向是否正确）
    pred_direction = np.sign(predictions)
    actual_direction = np.sign(returns)
    direction_accuracy = np.mean(pred_direction == actual_direction)

    results = {
        "mse": mse,
        "mae": mae,
        "correlation": correlation,
        "direction_accuracy": direction_accuracy,
        "predictions": predictions,
        "returns": returns,
    }

    logger.info("评估完成!")
    logger.info(f"MSE: {mse:.6f}")
    logger.info(f"MAE: {mae:.6f}")
    logger.info(f"Correlation: {correlation:.4f}")
    logger.info(f"Direction Accuracy: {direction_accuracy:.4f}")

    return results


def run_transformer_ts_experiment(
    symbols: List[str],
    factors: List[str],
    start_month: str = "202405",
    end_month: str = "202410",
    frequency: str = "30m",
    ret_frequency: str = "1d",
    d_model: int = 128,
    n_heads: int = 8,
    n_layers: int = 3,
    batch_size: int = 64,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "auto",
    parallel: bool = True,
    force_recache: bool = False,
) -> Dict:
    """
    运行时间序列Transformer实验

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益率频率
        d_model: 模型特征维度
        n_heads: 注意力头数
        n_layers: Transformer层数
        batch_size: 批次大小
        n_epochs: 训练轮数
        lr: 学习率
        device: 计算设备
        parallel: 是否并行加载数据
        force_recache: 是否强制重新缓存

    Returns:
        results: 实验结果
    """
    # 设置设备
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    logger.info("=" * 80)
    logger.info("时间序列Transformer因子预测实验")
    logger.info("=" * 80)
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"设备: {device}")
    logger.info("=" * 80)

    # 1. 加载数据（支持并行和缓存）
    logger.info("加载数据...")
    data = prepare_cs_model_data(
        symbols=symbols,
        factors=factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        parallel=parallel,
        force_recache=force_recache,
    )

    factor_data = data["factor_data"]  # (T, F, N)
    close_df = data["close_df"]  # (T, N)
    timestamps = data["timestamps"]

    logger.info(f"数据形状: factor_data={factor_data.shape}, close_df={close_df.shape}")

    # 2. 计算收益率（使用第一个标的作为基准）
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # 使用第一个标的的价格计算收益率
    benchmark_price = close_df.iloc[:, 0].values  # 第一个标的的价格序列
    benchmark_returns = np.diff(benchmark_price) / benchmark_price[:-1]  # 计算收益率

    # 对齐数据
    factor_data = factor_data[:-1]  # 去掉最后一个时间点
    timestamps = timestamps[:-1]

    # 3. 处理因子数据 - 对每个时间点计算所有标的的因子均值
    logger.info("处理因子数据...")
    # 将 (T, F, N) 转换为 (T, F) - 每个时间点取所有标的的因子均值
    factor_data_mean = np.nanmean(factor_data, axis=2)  # (T, F)

    logger.info(f"因子数据形状: {factor_data_mean.shape}")
    logger.info(f"收益率数据形状: {benchmark_returns.shape}")

    # 4. 数据标准化
    logger.info("标准化数据...")
    # 对因子数据进行标准化
    scaler_factors = StandardScaler()
    factor_data_scaled = scaler_factors.fit_transform(factor_data_mean)  # (T, F)

    # 对收益率进行标准化
    scaler_returns = StandardScaler()
    returns_scaled = scaler_returns.fit_transform(
        benchmark_returns.reshape(-1, 1)
    ).flatten()  # (T,)

    # 5. 划分训练/验证/测试集
    logger.info("划分数据集...")
    train_ratio = 0.7
    val_ratio = 0.15

    train_size = int(len(factor_data_scaled) * train_ratio)
    val_size = int(len(factor_data_scaled) * val_ratio)

    train_factor = factor_data_scaled[:train_size]
    val_factor = factor_data_scaled[train_size : train_size + val_size]
    test_factor = factor_data_scaled[train_size + val_size :]

    train_returns = returns_scaled[:train_size]
    val_returns = returns_scaled[train_size : train_size + val_size]
    test_returns = returns_scaled[train_size + val_size :]

    logger.info(f"训练集: {train_factor.shape[0]} 个时间点")
    logger.info(f"验证集: {val_factor.shape[0]} 个时间点")
    logger.info(f"测试集: {test_factor.shape[0]} 个时间点")

    # 6. 创建数据集和数据加载器
    train_dataset = TimeSeriesDataset(train_factor, train_returns)
    val_dataset = TimeSeriesDataset(val_factor, val_returns)
    test_dataset = TimeSeriesDataset(test_factor, test_returns)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 7. 创建模型
    factor_num = factor_data.shape[1]  # 因子数量
    model = TransformerTS(
        factor_num=factor_num,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=0.1,
    )

    logger.info(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 8. 训练模型
    training_history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        n_epochs=n_epochs,
        lr=lr,
    )

    # 9. 评估模型
    test_results = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
    )

    # 10. 保存结果
    logger.info("保存结果...")
    os.makedirs("output/transformer_ts", exist_ok=True)

    # 保存模型
    torch.save(model.state_dict(), "output/transformer_ts/model.pth")

    # 保存结果
    results = {
        "model_type": "TransformerTS",
        "symbols": symbols,
        "factors": factors,
        "start_month": start_month,
        "end_month": end_month,
        "frequency": frequency,
        "ret_frequency": ret_frequency,
        "model_params": {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "lr": lr,
        },
        "data_shape": {
            "factor_data": factor_data.shape,
            "close_df": close_df.shape,
        },
        "training_history": training_history,
        "test_results": test_results,
    }

    with open("output/transformer_ts/results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("实验完成!")
    logger.info(
        f"最终结果: MSE={test_results['mse']:.6f}, "
        f"Correlation={test_results['correlation']:.4f}"
    )

    return results


if __name__ == "__main__":
    # 默认实验配置
    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "SOLUSDT"]
    factors = [
        "ts_mean(@close,30)",
        "ts_std(@volume,30)",
        "ts_corr(@close,@volume,20)",
        "ts_rsi(@close,14)",
        "ts_mom(@close,10)",
    ]

    # 运行实验
    results = run_transformer_ts_experiment(
        symbols=symbols,
        factors=factors,
        start_month="202405",
        end_month="202410",
        d_model=128,
        n_heads=8,
        n_layers=3,
        batch_size=64,
        n_epochs=100,
        lr=0.001,
    )

    print(f"实验完成! MSE: {results['test_results']['mse']:.6f}")
    print(f"相关性: {results['test_results']['correlation']:.4f}")
