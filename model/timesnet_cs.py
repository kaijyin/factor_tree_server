"""
TimesNet 截面因子预测模型

===================== 深度学习新手指南 =====================

本文件实现了 TimesNet 架构用于预测股票收益率

【TimesNet 核心思想】
TimesNet 将时间序列转换为 2D 图像，利用 CNN 提取时空特征

传统方法：
时间1 → 时间2 → 时间3 → ... (1D序列)

TimesNet方法：
将时间序列reshape成2D图像：
[时间1, 时间2, 时间3]
[时间4, 时间5, 时间6]  ← 可以用2D卷积提取特征
[时间7, 时间8, 时间9]

【与iTransformer的区别】
- iTransformer: 基于注意力机制，学习标的间关系
- TimesNet: 基于卷积神经网络，提取时空周期特征

【适用场景】
TimesNet 特别适合有明显周期性的数据：
- 日内交易数据（每30分钟有周期性）
- 周度/月度数据
- 有季节性的数据

【数据流示例】
输入：(64, 10, 50)
      ↓ 64个时间点，50个股票，10个因子
      ↓
转置：(64, 50, 10)
      ↓ 现在是50个股票，每个是10维
      ↓
2D变换：(64, 50, 8, 10)  # 假设周期=8
      ↓ 将时间维度reshape成(周期数, 周期长度)
      ↓
卷积：2D CNN提取特征
      ↓
输出：(64, 50)
      ↓ 每个股票的预测收益率

=====================================================
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional, List
import json
from tqdm import tqdm
import math

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.util.model_dataloader_cs import (
    prepare_cs_model_data,
    split_cs_data_by_time,
    normalize_cs_factors,
)
from util.evaluate import PortfolioMetrics

logger = logging.getLogger(__name__)


class Inception_Block_V1(nn.Module):
    """
    Inception模块：多尺度特征提取

    核心思想：同时使用不同大小的卷积核提取特征
    - 小卷积核（3x3）：捕捉局部细节
    - 中卷积核（5x5）：捕捉中等范围模式
    - 大卷积核（7x7）：捕捉全局模式

    类比：看一张图片时，你可能同时关注：
    - 细节（眼睛、嘴巴）
    - 中等范围（脸部）
    - 全局（整个人）
    """

    def __init__(self, in_channels, out_channels, num_kernels=6, init_weight=True):
        """
        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            num_kernels: 使用的卷积核数量
            init_weight: 是否初始化权重
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels

        # 多个不同大小的卷积核
        kernels = []
        for i in range(self.num_kernels):
            # 卷积核大小从1到num_kernels*2-1 (如: 1, 3, 5, 7, 9, 11)
            kernels.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=2 * i + 1,  # 奇数卷积核: 1, 3, 5, 7...
                    padding=i,  # padding保持尺寸不变
                )
            )
        self.kernels = nn.ModuleList(kernels)

        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        """初始化卷积层权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入，shape (batch, channels, height, width)

        返回:
            多尺度特征的平均，shape (batch, channels, height, width)
        """
        # 对每个卷积核分别计算
        res_list = []
        for i in range(self.num_kernels):
            res_list.append(self.kernels[i](x))

        # 将所有尺度的特征stack起来，然后取平均
        # 这样可以综合不同尺度的信息
        res = torch.stack(res_list, dim=-1).mean(-1)
        return res


class TimesBlock(nn.Module):
    """
    TimesNet的核心模块

    工作流程：
    1. 将1D时间序列转换为2D张量（基于周期性）
    2. 使用Inception模块提取2D特征
    3. 转换回1D
    """

    def __init__(self, in_channels, out_channels, num_kernels=6, top_k=5):
        """
        参数:
            in_channels: 输入通道数（因子数量）
            out_channels: 输出通道数
            num_kernels: Inception模块的卷积核数量
            top_k: 选择top-k个最显著的周期
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.top_k = top_k

        # Inception模块：多尺度特征提取
        self.conv = nn.Sequential(
            Inception_Block_V1(in_channels, out_channels, num_kernels),
            nn.GELU(),  # 激活函数
            Inception_Block_V1(out_channels, out_channels, num_kernels),
        )

    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入，shape (batch, n_vars, n_factors)
               对应 (batch, 标的数, 因子数)

        返回:
            处理后的特征，shape (batch, n_vars, out_channels)
        """
        B, N, D = x.shape

        # ============ 步骤1: FFT分析周期 ============
        # 使用傅里叶变换找到时间序列的主要周期
        # FFT可以将时间域信号转换到频域，找出主要的周期成分

        # 为了简化，我们直接使用固定的周期
        # 对于30分钟数据，一天有48个点，可以用作周期
        period_len = min(48, N // 2)  # 周期长度

        # ============ 步骤2: Reshape到2D ============
        # 将 (B, N, D) reshape成 (B, D, period_num, period_len)
        # 例如：96个时间点，周期48 -> reshape成 (B, D, 2, 48)
        period_num = N // period_len
        if period_num == 0:
            period_num = 1
            period_len = N

        # Padding到可以整除
        padding_len = period_num * period_len - N
        if padding_len > 0:
            x = F.pad(x, (0, 0, 0, padding_len))

        # Reshape: (B, N+padding, D) -> (B, D, period_num, period_len)
        x_2d = x.reshape(B, period_num, period_len, D).permute(0, 3, 1, 2)

        # ============ 步骤3: 2D卷积提取特征 ============
        # 使用Inception模块在2D空间提取特征
        # 输入: (B, D, period_num, period_len)
        # 输出: (B, out_channels, period_num, period_len)
        x_conv = self.conv(x_2d)

        # ============ 步骤4: 转换回1D ============
        # (B, out_channels, period_num, period_len) -> (B, N, out_channels)
        x_conv = x_conv.permute(0, 2, 3, 1).reshape(B, -1, self.out_channels)

        # 去掉padding
        x_conv = x_conv[:, :N, :]

        return x_conv


class TimesNet(nn.Module):
    """
    TimesNet: 基于2D卷积的时间序列预测模型

    核心创新：
    - 将1D时间序列转换为2D，利用CNN的强大特征提取能力
    - 通过FFT自动发现数据中的周期性
    - 多尺度特征融合
    """

    def __init__(
        self,
        n_vars: int,  # 标的数量 N
        n_factors: int,  # 因子数量 F
        d_model: int = 64,  # 模型隐藏维度
        n_layers: int = 2,  # TimesBlock堆叠层数
        num_kernels: int = 6,  # Inception卷积核数量
        dropout: float = 0.1,
    ):
        """
        初始化TimesNet模型

        参数:
            n_vars: 标的数量（如50个股票）
            n_factors: 因子数量（如10个因子）
            d_model: 隐藏层维度（控制模型容量）
            n_layers: TimesBlock层数（越多学习能力越强）
            num_kernels: 每个Inception模块的卷积核数量
            dropout: Dropout概率（防止过拟合）
        """
        super().__init__()

        self.n_vars = n_vars
        self.n_factors = n_factors
        self.d_model = d_model
        self.n_layers = n_layers

        # ============ 1. 输入嵌入层 ============
        # 将因子数量映射到隐藏维度
        self.embed = nn.Linear(n_factors, d_model)

        # ============ 2. TimesBlock层 ============
        # 堆叠多个TimesBlock
        self.blocks = nn.ModuleList(
            [TimesBlock(d_model, d_model, num_kernels) for _ in range(n_layers)]
        )

        # ============ 3. 层归一化 ============
        # 稳定训练，加速收敛
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(n_layers)]
        )

        # ============ 4. Dropout ============
        self.dropout = nn.Dropout(dropout)

        # ============ 5. 输出层 ============
        # 将隐藏维度映射回1维（预测收益率）
        self.projection = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：数据在网络中的流动

        参数:
            x: 输入因子数据
               shape (batch_size, n_factors, n_vars)
               例如：(64, 10, 50) 表示64个时间点，10个因子，50个股票

        返回:
            predictions: 预测的收益率
                        shape (batch_size, n_vars)
                        例如：(64, 50) 表示64个时间点，每个股票的预测收益率
        """
        batch_size, n_factors, n_vars = x.shape

        # ============ 步骤1: 转置数据 ============
        # (batch, n_factors, n_vars) -> (batch, n_vars, n_factors)
        # 转置后每个样本是 n_vars 个标的，每个标的是 n_factors 维向量
        x = x.transpose(1, 2)  # (batch, n_vars, n_factors)

        # ============ 步骤2: 嵌入映射 ============
        # 将 n_factors 维映射到 d_model 维
        # (batch, n_vars, n_factors) -> (batch, n_vars, d_model)
        x = self.embed(x)
        x = self.dropout(x)

        # ============ 步骤3: TimesBlock处理 ============
        # 堆叠多层TimesBlock，每层都：
        # 1. 通过TimesBlock提取特征
        # 2. 残差连接（跳跃连接）
        # 3. 层归一化
        for i in range(self.n_layers):
            # TimesBlock处理
            x_block = self.blocks[i](x)

            # 残差连接：新特征 + 原始特征
            # 这样可以保留原始信息，同时学习新特征
            x = x + self.dropout(x_block)

            # 层归一化：稳定训练
            x = self.layer_norms[i](x)

        # ============ 步骤4: 输出预测 ============
        # 将 d_model 维映射回 1 维
        # (batch, n_vars, d_model) -> (batch, n_vars, 1) -> (batch, n_vars)
        predictions = self.projection(x).squeeze(-1)

        return predictions


class FactorDataset(Dataset):
    """
    截面因子数据集

    PyTorch的Dataset类：定义如何访问数据
    与 iTransformer 完全相同的数据集类
    """

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        """
        初始化数据集

        参数:
            factor_data: 因子数据，numpy数组，shape (T, F, N)
            returns: 收益率数据，numpy数组，shape (T, N)
        """
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        return self.factor_data[idx], self.returns[idx]


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda",
    patience: int = 10,
) -> Dict:
    """
    训练TimesNet模型

    训练流程与 iTransformer 完全相同
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(n_epochs):
        # 训练阶段
        model.train()
        train_losses = []

        for batch_factors, batch_returns in train_loader:
            batch_factors = batch_factors.to(device)
            batch_returns = batch_returns.to(device)

            # 前向传播
            predictions = model(batch_factors)
            loss = criterion(predictions, batch_returns)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # 验证阶段
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch_factors, batch_returns in val_loader:
                batch_factors = batch_factors.to(device)
                batch_returns = batch_returns.to(device)

                predictions = model(batch_factors)
                loss = criterion(predictions, batch_returns)
                val_losses.append(loss.item())

        avg_val_loss = np.mean(val_losses)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        logger.info(
            f"Epoch {epoch+1}/{n_epochs} - "
            f"Train Loss: {avg_train_loss:.6f}, "
            f"Val Loss: {avg_val_loss:.6f}"
        )

        # 早停
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_timesnet_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # 加载最佳模型
    model.load_state_dict(torch.load("best_timesnet_model.pth"))

    return history


def predict_returns(
    model: nn.Module,
    factor_data: np.ndarray,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """
    使用训练好的模型预测收益率
    """
    model = model.to(device)
    model.eval()

    dataset = FactorDataset(
        factor_data, np.zeros((len(factor_data), factor_data.shape[2]))
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_predictions = []

    with torch.no_grad():
        for batch_factors, _ in loader:
            batch_factors = batch_factors.to(device)
            predictions = model(batch_factors)
            all_predictions.append(predictions.cpu().numpy())

    return np.concatenate(all_predictions, axis=0)


def calculate_factor_metrics(
    predictions: np.ndarray,
    actual_returns: np.ndarray,
    timestamps: pd.DatetimeIndex,
    n_top: int = 20,
    n_bottom: int = 20,
) -> Dict:
    """
    计算因子指标（IC、多空收益等）
    与 iTransformer 完全相同
    """
    import scipy.stats

    T, N = predictions.shape

    ic_values = []
    rankic_values = []
    long_short_returns = []
    long_top_returns = []
    short_bottom_returns = []

    for t in range(T):
        pred = predictions[t]
        actual = actual_returns[t]

        # 计算IC
        valid_mask = ~(np.isnan(pred) | np.isnan(actual))
        if valid_mask.sum() < 10:
            ic_values.append(np.nan)
            rankic_values.append(np.nan)
        else:
            valid_pred = pred[valid_mask]
            valid_actual = actual[valid_mask]

            if np.std(valid_pred) < 1e-8 or np.std(valid_actual) < 1e-8:
                ic_values.append(np.nan)
                rankic_values.append(np.nan)
            else:
                ic = np.corrcoef(valid_pred, valid_actual)[0, 1]
                rankic = scipy.stats.spearmanr(valid_pred, valid_actual)[0]
                ic_values.append(ic)
                rankic_values.append(rankic)

        # 计算多空收益
        if np.all(np.isnan(pred)) or np.all(np.isnan(actual)):
            long_short_returns.append(np.nan)
            long_top_returns.append(np.nan)
            short_bottom_returns.append(np.nan)
        else:
            sorted_idx = np.argsort(pred)
            top_idx = sorted_idx[-n_top:]
            bottom_idx = sorted_idx[:n_bottom]

            long_return = np.nanmean(actual[top_idx])
            short_return = np.nanmean(actual[bottom_idx])

            long_top_returns.append(long_return)
            short_bottom_returns.append(-short_return)
            long_short_returns.append((long_return - short_return) / 2)

    # 转换为Series
    ic_series = pd.Series(ic_values, index=timestamps)
    rankic_series = pd.Series(rankic_values, index=timestamps)
    long_short_series = pd.Series(long_short_returns, index=timestamps)
    long_top_series = pd.Series(long_top_returns, index=timestamps)
    short_bottom_series = pd.Series(short_bottom_returns, index=timestamps)

    return {
        "ic_values": ic_series,
        "rankic_values": rankic_series,
        "long_short_returns": long_short_series,
        "long_top_returns": long_top_series,
        "short_bottom_returns": short_bottom_series,
    }


def run_timesnet_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    d_model: int = 64,
    n_layers: int = 2,
    num_kernels: int = 6,
    batch_size: int = 64,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
) -> Dict:
    """
    运行完整的 TimesNet 实验

    参数:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        d_model: 模型隐藏维度
        n_layers: TimesBlock层数
        num_kernels: Inception卷积核数量
        batch_size: 批次大小
        n_epochs: 训练轮数
        lr: 学习率
        device: 设备
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据

    返回:
        实验结果字典
    """
    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "timesnet_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info("开始 TimesNet 截面因子预测实验")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"并行加载: {parallel}")
    logger.info("=" * 80)

    # 1. 加载数据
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

    # 2. 计算收益率
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    returns_df = close_df.shift(-ret_step) / close_df - 1
    returns_array = returns_df.values

    # 截面标准化收益率
    logger.info("对收益率进行截面标准化...")
    returns_mean = np.nanmean(returns_array, axis=1, keepdims=True)
    returns_std = np.nanstd(returns_array, axis=1, keepdims=True)
    returns_std = np.where(returns_std < 1e-8, 1.0, returns_std)
    returns_normalized = (returns_array - returns_mean) / returns_std

    # 3. 截面标准化因子
    logger.info("对因子进行截面标准化...")
    factor_mean = np.nanmean(factor_data, axis=2, keepdims=True)
    factor_std = np.nanstd(factor_data, axis=2, keepdims=True)
    factor_std = np.where(factor_std < 1e-8, 1.0, factor_std)
    factor_normalized = (factor_data - factor_mean) / factor_std

    # 4. 数据拆分
    T = len(factor_normalized)
    train_end = int(T * 0.7)
    val_end = int(T * 0.8)

    train_factors = factor_normalized[:train_end]
    train_returns = returns_normalized[:train_end]

    val_factors = factor_normalized[train_end:val_end]
    val_returns = returns_normalized[train_end:val_end]

    test_factors = factor_normalized[val_end:]
    test_returns = returns_normalized[val_end:]
    test_timestamps = timestamps[val_end:]

    logger.info(
        f"数据拆分: 训练集={train_factors.shape[0]}, "
        f"验证集={val_factors.shape[0]}, "
        f"测试集={test_factors.shape[0]}"
    )

    # 5. 创建数据加载器
    train_dataset = FactorDataset(train_factors, train_returns)
    val_dataset = FactorDataset(val_factors, val_returns)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 6. 创建模型
    n_vars = factor_data.shape[2]  # 标的数量
    n_factors_count = factor_data.shape[1]  # 因子数量

    model = TimesNet(
        n_vars=n_vars,
        n_factors=n_factors_count,
        d_model=d_model,
        n_layers=n_layers,
        num_kernels=num_kernels,
        dropout=0.1,
    )

    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 7. 训练模型
    logger.info("开始训练...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=n_epochs,
        lr=lr,
        device=device,
        patience=10,
    )

    # 8. 测试集预测
    logger.info("在测试集上预测...")
    test_predictions = predict_returns(
        model=model,
        factor_data=test_factors,
        device=device,
        batch_size=batch_size,
    )

    # 9. 评估预测结果
    logger.info("计算评估指标...")

    metrics_dict = calculate_factor_metrics(
        predictions=test_predictions,
        actual_returns=test_returns,
        timestamps=test_timestamps,
        n_top=20,
        n_bottom=20,
    )

    ic_series = metrics_dict["ic_values"]
    rankic_series = metrics_dict["rankic_values"]
    long_short_series = metrics_dict["long_short_returns"]

    # 计算统计指标
    ic_mean = ic_series.mean()
    ic_std = ic_series.std()
    ic_ir = ic_mean / ic_std if ic_std > 1e-8 else np.nan

    rankic_mean = rankic_series.mean()
    rankic_std = rankic_series.std()
    rankic_ir = rankic_mean / rankic_std if rankic_std > 1e-8 else np.nan

    # 使用 PortfolioMetrics 计算收益指标
    portfolio_metrics = PortfolioMetrics(
        sig=pd.DataFrame(long_short_series),
        pnl=pd.DataFrame(long_short_series),
    )
    portfolio_metrics.calculate_pnl_metrics()

    results = {
        "ic": ic_mean,
        "ic_std": ic_std,
        "ic_ir": ic_ir,
        "rankic": rankic_mean,
        "rankic_std": rankic_std,
        "rankic_ir": rankic_ir,
        "sharpe_ratio": portfolio_metrics.metrics["Sharpe Ratio"],
        "annual_return": portfolio_metrics.metrics["Annualized Return"],
        "max_drawdown": portfolio_metrics.metrics["Max Drawdown"],
        "calmar_ratio": portfolio_metrics.metrics["Calmar Ratio"],
        "train_history": history,
    }

    # 保存结果
    results_to_save = {k: v for k, v in results.items() if k != "train_history"}
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_to_save, f, indent=2, default=str)

    # 保存训练历史
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(output_dir, "train_history.csv"), index=False)

    # 保存预测
    pred_df = pd.DataFrame(test_predictions, index=test_timestamps, columns=symbols)
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"))

    # 保存IC序列
    ic_series.to_csv(os.path.join(output_dir, "ic_series.csv"))
    rankic_series.to_csv(os.path.join(output_dir, "rankic_series.csv"))
    long_short_series.to_csv(os.path.join(output_dir, "long_short_returns.csv"))

    # 保存模型
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    logger.info(f"模型已保存到 {output_dir}/model.pth")

    # 绘制训练曲线
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 训练损失
        axes[0, 0].plot(history["train_loss"], label="Train Loss")
        axes[0, 0].plot(history["val_loss"], label="Val Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training History")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # IC时间序列
        axes[0, 1].plot(ic_series.index, ic_series.values, alpha=0.7)
        axes[0, 1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 1].axhline(
            y=ic_mean, color="red", linestyle="--", label=f"Mean: {ic_mean:.4f}"
        )
        axes[0, 1].set_xlabel("Time")
        axes[0, 1].set_ylabel("IC")
        axes[0, 1].set_title("IC Time Series")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 累计收益
        cumsum_returns = long_short_series.cumsum()
        axes[1, 0].plot(cumsum_returns.index, cumsum_returns.values)
        axes[1, 0].set_xlabel("Time")
        axes[1, 0].set_ylabel("Cumulative Return")
        axes[1, 0].set_title("Long-Short Cumulative Returns")
        axes[1, 0].grid(True, alpha=0.3)

        # IC分布
        axes[1, 1].hist(
            ic_series.dropna().values, bins=50, alpha=0.7, edgecolor="black"
        )
        axes[1, 1].axvline(
            x=ic_mean, color="red", linestyle="--", label=f"Mean: {ic_mean:.4f}"
        )
        axes[1, 1].set_xlabel("IC")
        axes[1, 1].set_ylabel("Frequency")
        axes[1, 1].set_title("IC Distribution")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "analysis.png"), dpi=150)
        plt.close()
        logger.info(f"分析图表已保存到 {output_dir}/analysis.png")
    except Exception as e:
        logger.warning(f"绘图失败: {e}")

    logger.info("=" * 80)
    logger.info("实验完成!")
    logger.info(f"IC: {ic_mean:.4f} (±{ic_std:.4f})")
    logger.info(f"RankIC: {rankic_mean:.4f} (±{rankic_std:.4f})")
    logger.info(f"Sharpe: {results['sharpe_ratio']:.4f}")
    logger.info(f"Annual Return: {results['annual_return']:.4f}")
    logger.info(f"Max Drawdown: {results['max_drawdown']:.4f}")
    logger.info(f"Calmar Ratio: {results['calmar_ratio']:.4f}")
    logger.info(f"结果已保存到: {output_dir}")
    logger.info("=" * 80)

    return results


if __name__ == "__main__":
    """
    ========== TimesNet 实战教程 ==========

    TimesNet vs iTransformer:
    - TimesNet: 基于CNN，擅长捕捉周期性和局部模式
    - iTransformer: 基于Attention，擅长学习全局关系

    何时使用TimesNet:
    1. 数据有明显周期性（如日内交易）
    2. 需要更快的训练速度（CNN比Transformer快）
    3. 数据量较少时（CNN参数更少）

    何时使用iTransformer:
    1. 需要学习长距离依赖
    2. 数据量充足
    3. 需要可解释性（attention weights）

    =====================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试
    test_symbols = config.cs_symbols_240501_full[:50]

    factor_df = pd.read_csv(config.saved_factors_cs)
    test_factors = factor_df["expression"].tolist()[:20]  # 使用20个因子

    print("\n" + "=" * 60)
    print("开始训练TimesNet模型...")
    print("=" * 60)
    print(f"标的数量: {len(test_symbols)}")
    print(f"因子数量: {len(test_factors)}")
    print(f"时间范围: {config.start_month} - {config.end_month}")
    print("=" * 60 + "\n")

    results = run_timesnet_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency="30m",
        ret_frequency=config.ret_frequency,
        # 模型参数（TimesNet通常用较小的模型）
        d_model=64,  # 比iTransformer小（128 vs 64）
        n_layers=2,  # 层数较少（3 vs 2）
        num_kernels=6,  # Inception卷积核数量
        # 训练参数
        batch_size=64,
        n_epochs=50,
        lr=0.001,
    )

    # 查看结果
    print("\n" + "=" * 60)
    print("训练完成！以下是模型表现：")
    print("=" * 60)
    print(f"IC (信息系数):       {results.get('ic', 0):.4f}")
    print(f"IC IR (IC信息比率):  {results.get('ic_ir', 0):.4f}")
    print(f"Rank IC (秩相关):    {results.get('rankic', 0):.4f}")
    print(f"Sharpe Ratio:        {results.get('sharpe_ratio', 0):.4f}")
    print(f"Annual Return:       {results.get('annual_return', 0):.2%}")
    print(f"Max Drawdown:        {results.get('max_drawdown', 0):.2%}")
    print(f"Calmar Ratio:        {results.get('calmar_ratio', 0):.4f}")
    print("=" * 60)

    print("\n详细结果已保存，请查看输出目录的图表和CSV文件")
    print("=" * 60 + "\n")
