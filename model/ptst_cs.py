"""
PatchTST 截面因子预测模型

===================== PatchTST vs iTransformer =====================

【PatchTST核心思想】
- 将时间序列切分成patches，每个patch作为一个token
- 降低计算复杂度：O(N²) → O((N/patch_size)²)
- 更好地捕捉局部和全局时间模式

【截面PatchTST设计】
- 将每个标的的因子时间序列切分成patches
- 在patches维度做attention，学习时间模式
- 结合截面信息，预测每个标的的收益率

【数据流对比】
PatchTST截面:
输入: (batch, n_factors, n_vars) = (64, 10, 50)
     ↓ 对每个标的的因子序列创建patches
处理: patches之间计算attention权重，学习时间模式
输出: (batch, n_vars) = (64, 50)

iTransformer:
输入: (batch, n_factors, n_vars) = (64, 10, 50)
     ↓ 转置为 (batch, n_vars, n_factors) = (64, 50, 10)
处理: 标的之间计算attention权重，学习标的间关系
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


class PatchTST(nn.Module):
    """
    PatchTST: Patch Time Series Transformer for Cross-Sectional Prediction

    深度学习模型，用于预测截面收益率

    核心思想：
    - 将每个标的的因子时间序列切分成patches
    - 在patches维度做attention，学习时间模式
    - 结合截面信息，预测每个标的的收益率

    例如：50个标的，10个因子，patch_size=4
    - 输入：每个标的的10个因子值 -> (batch, 10, 50)
    - 处理：将因子序列切分成patches，在patches间做attention
    - 输出：每个标的的预测收益率 -> (batch, 50)
    """

    def __init__(
        self,
        n_vars: int,  # 标的数量 N（例如：50个股票）
        patch_size: int = 4,  # patch大小（每个patch包含的因子数量）
        stride: int = 2,  # patch步长
        d_model: int = 128,  # Transformer内部的特征维度（隐藏层大小）
        n_heads: int = 8,  # 多头注意力的头数（并行计算8组attention）
        n_layers: int = 3,  # Transformer层数（堆叠3层）
        d_ff: int = 512,  # 前馈网络的隐藏层大小
        dropout: float = 0.1,  # Dropout概率，防止过拟合（随机丢弃10%的神经元）
        activation: str = "gelu",  # 激活函数类型（GELU是改进的ReLU）
    ):
        super().__init__()  # 调用父类nn.Module的初始化

        self.n_vars = n_vars  # 保存标的数量
        self.patch_size = patch_size  # 保存patch大小
        self.stride = stride  # 保存步长
        self.d_model = d_model  # 保存特征维度

        # ============ 1. Patch嵌入层 ============
        # 将每个patch映射到d_model维特征空间
        # 输入: (batch, n_patches, patch_size) 输出: (batch, n_patches, d_model)
        self.patch_embedding = nn.Linear(patch_size, d_model)

        # ============ 2. 位置编码 ============
        # nn.Parameter: 可学习的参数（会在训练中更新）
        # 为每个patch位置学习一个位置向量，帮助模型区分不同patch
        # 动态调整，实际使用时根据patch数量调整
        self.max_patches = 50  # 支持的最大patch数量
        self.pos_embedding = nn.Parameter(torch.randn(1, self.max_patches, d_model))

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

        # ============ 4. 输出映射层 ============
        # 将Transformer输出的d_model维特征映射回1维（预测的收益率）
        # 输入: (batch, n_vars, d_model) = (batch, 50, 128)
        # 输出: (batch, n_vars, 1) = (batch, 50, 1)
        self.output_projection = nn.Linear(d_model, 1)

    def create_patches(self, x: torch.Tensor) -> torch.Tensor:
        """
        将因子序列切分成patches

        Args:
            x: 因子数据 shape (batch, n_factors, n_vars)
               例如：(64, 10, 50) 表示64个时间点，10个因子，50个标的

        Returns:
            patches: patch数据 shape (batch, n_vars, n_patches, patch_size)
                    例如：(64, 50, 3, 4) 表示64个时间点，50个标的，每个标的有3个patches，每个patch包含4个因子
        """
        batch_size, n_factors, n_vars = x.shape

        # 计算patch数量
        n_patches = (n_factors - self.patch_size) // self.stride + 1

        # 创建patches
        patches = []
        for i in range(n_patches):
            start_idx = i * self.stride
            end_idx = start_idx + self.patch_size
            patch = x[:, start_idx:end_idx, :]  # (batch, patch_size, n_vars)
            patches.append(patch)

        # 堆叠patches: (batch, n_patches, patch_size, n_vars)
        patches = torch.stack(patches, dim=1)

        # 转置为: (batch, n_vars, n_patches, patch_size)
        patches = patches.transpose(1, 3)

        return patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：数据在网络中的流动过程

        深度学习的核心：将输入数据经过多层变换，得到预测结果

        Args:
            x: 输入的因子数据
               shape (batch_size, n_factors, n_vars)
               例如：(64, 10, 50) 表示：
                 - 64个时间点（一个batch）
                 - 10个因子（如均线、成交量等）
                 - 50个标的（股票）

        Returns:
            predictions: 预测的收益率
                        shape (batch_size, n_vars)
                        例如：(64, 50) 表示64个时间点，每个标的的预测收益率
        """
        # ============ 步骤0: 获取数据维度 ============
        batch_size, n_factors, n_vars = x.shape
        # 例如：batch_size=64, n_factors=10, n_vars=50

        # ============ 步骤1: 创建patches ============
        # 将每个标的的因子序列切分成patches
        # 输入: (64, 10, 50)  输出: (64, 50, n_patches, patch_size)
        patches = self.create_patches(x)  # (batch, n_vars, n_patches, patch_size)

        # 重塑为: (batch * n_vars, n_patches, patch_size)
        batch_size, n_vars, n_patches, patch_size = patches.shape
        patches_reshaped = patches.view(batch_size * n_vars, n_patches, patch_size)

        # ============ 步骤2: Patch嵌入 ============
        # 将每个patch映射到d_model维特征空间
        # 输入: (batch * n_vars, n_patches, patch_size)
        # 输出: (batch * n_vars, n_patches, d_model)
        patch_embeddings = self.patch_embedding(patches_reshaped)

        # ============ 步骤3: 添加位置编码 ============
        # 位置编码帮助模型区分不同的patch
        # pos_embedding shape: (1, max_patches, d_model)
        # patch_embeddings shape: (batch * n_vars, n_patches, d_model)
        # 需要截取或填充到实际patch数量
        if n_patches <= self.max_patches:
            pos_emb = self.pos_embedding[:, :n_patches, :]  # (1, n_patches, d_model)
        else:
            # 如果patch数量超过max_patches，需要扩展位置编码
            pos_emb = self.pos_embedding[
                :, : self.max_patches, :
            ]  # (1, max_patches, d_model)
            # 对于超出的patches，使用零填充或重复最后一个位置编码
            if n_patches > self.max_patches:
                extra_pos = torch.zeros(
                    1, n_patches - self.max_patches, self.d_model
                ).to(x.device)
                pos_emb = torch.cat(
                    [pos_emb, extra_pos], dim=1
                )  # (1, n_patches, d_model)

        # 广播相加：每个batch的每个patch都加上相同的位置编码
        # 例如：第1个patch总是加上pos_emb[0, 0, :]
        patch_embeddings = patch_embeddings + pos_emb

        # ============ 步骤4: Transformer编码 ============
        # 这是最核心的部分！
        # Transformer通过self-attention机制让每个patch"看到"其他所有patches
        # 例如：计算第1个patch的新表示时，会考虑第2、3个patch的信息
        #
        # Multi-Head Attention过程（简化理解）：
        # 1. 对于每个patch，计算它与其他patches的相关性（attention weights）
        # 2. 根据相关性，对其他patches的特征进行加权求和
        # 3. 通过前馈网络进一步变换
        # 4. 重复3次（n_layers=3）
        #
        # 输入: (batch * n_vars, n_patches, d_model)  输出: (batch * n_vars, n_patches, d_model)
        # 维度不变，但每个patch的特征向量已经融合了其他patches的信息
        encoded_patches = self.transformer_encoder(patch_embeddings)

        # ============ 步骤5: 聚合patch特征 ============
        # 将每个标的的所有patch特征聚合为单个特征向量
        # 使用平均池化：每个标的的特征 = 所有patch特征的平均值
        # 输入: (batch * n_vars, n_patches, d_model)  输出: (batch * n_vars, d_model)
        pooled_features = encoded_patches.mean(dim=1)  # (batch * n_vars, d_model)

        # 重塑回: (batch, n_vars, d_model)
        pooled_features = pooled_features.view(batch_size, n_vars, self.d_model)

        # ============ 步骤6: 预测输出 ============
        # 将128维特征映射回1维（收益率预测值）
        # 输入: (64, 50, 128)
        # 输出: (64, 50, 1)
        predictions = self.output_projection(pooled_features)  # (batch, n_vars, 1)

        # 压缩最后一维: (64, 50, 1) -> (64, 50)
        # squeeze(-1)表示去掉最后一个维度（大小为1）
        predictions = predictions.squeeze(-1)  # (batch, n_vars)

        # 返回预测结果：64个时间点，每个时间点50个标的的预测收益率
        return predictions


class FactorDataset(Dataset):
    """
    截面因子数据集

    PyTorch的Dataset类：定义如何访问数据
    继承Dataset后需要实现3个方法：__init__, __len__, __getitem__

    深度学习中数据的组织方式：
    - Dataset：定义数据的存储和访问方式
    - DataLoader：负责批量加载、打乱、并行处理
    """

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        """
        初始化数据集

        Args:
            factor_data: 因子数据，numpy数组
                        shape (T, F, N)
                        - T: 时间点数（如1000个时间点）
                        - F: 因子数（如10个因子）
                        - N: 标的数（如50个股票）
            returns: 收益率数据，numpy数组
                    shape (T, N)
                    - T: 时间点数
                    - N: 标的数
        """
        # 将numpy数组转换为PyTorch张量（Tensor）
        # FloatTensor: 32位浮点数类型，适合深度学习计算
        # 为什么转换？因为PyTorch的模型只接受Tensor类型
        self.factor_data = torch.FloatTensor(factor_data)  # (T, F, N)
        self.returns = torch.FloatTensor(returns)  # (T, N)

    def __len__(self):
        """
        返回数据集的大小

        必须实现的方法，让DataLoader知道总共有多少样本

        Returns:
            int: 数据集中的样本数量（这里是时间点数）
        """
        return len(self.factor_data)

    def __getitem__(self, idx):
        """
        获取第idx个样本

        必须实现的方法，DataLoader会调用这个方法获取数据

        Args:
            idx: 样本索引（例如：0表示第1个时间点，1表示第2个时间点）

        Returns:
            tuple: (因子数据, 收益率数据)
                  - 因子数据 shape: (F, N) 例如 (10, 50)
                  - 收益率数据 shape: (N,) 例如 (50,)
        """
        return self.factor_data[idx], self.returns[idx]


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda",
    patience: int = 10,
) -> dict:
    """
    训练深度学习模型

    深度学习训练的核心流程：
    1. 前向传播：输入数据通过模型，得到预测
    2. 计算损失：比较预测和真实值的差距
    3. 反向传播：计算梯度（损失对每个参数的导数）
    4. 更新参数：根据梯度调整模型参数
    5. 重复以上步骤，直到模型收敛

    Args:
        model: 要训练的PatchTST模型
        train_loader: 训练数据加载器（自动批量加载训练数据）
        val_loader: 验证数据加载器（用于评估模型性能）
        n_epochs: 训练轮数（遍历整个训练集的次数）
                 例如：n_epochs=100表示将训练集过100遍
        lr: 学习率（learning rate）
           控制参数更新的步长，太大可能不收敛，太小训练太慢
           典型值：0.001, 0.0001
        device: 计算设备
               "cuda"表示GPU（快速），"cpu"表示CPU（慢）
        patience: 早停的耐心值
                 如果验证集损失连续patience轮没有改善，就停止训练
                 避免过拟合（模型在训练集上很好，但在新数据上表现差）

    Returns:
        dict: 训练历史，包含每个epoch的训练损失和验证损失
    """
    # ============ 准备训练 ============
    # 将模型移到指定设备（GPU或CPU）
    model = model.to(device)

    # 优化器：负责更新模型参数
    # Adam: 自适应学习率优化器，是最常用的优化器之一
    # model.parameters(): 获取模型所有可训练的参数（权重和偏置）
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 损失函数：衡量预测和真实值的差距
    # MSELoss: 均方误差 = mean((预测值 - 真实值)^2)
    # 常用于回归任务（预测连续值）
    criterion = nn.MSELoss()

    # ============ 早停机制 ============
    # 记录最佳验证损失
    best_val_loss = float("inf")  # 初始化为无穷大
    # 早停计数器：记录验证损失没有改善的轮数
    patience_counter = 0

    # 训练历史：记录每轮的损失，用于后续分析
    history = {
        "train_loss": [],  # 训练集损失
        "val_loss": [],  # 验证集损失
    }

    # ============ 开始训练循环 ============
    for epoch in range(n_epochs):
        # -------- 训练阶段 --------
        # model.train(): 设置模型为训练模式
        # 训练模式会启用Dropout（随机丢弃神经元）和BatchNorm（批归一化）的训练行为
        model.train()
        train_losses = []  # 记录本轮每个batch的损失

        # 遍历训练数据的每个batch
        # train_loader自动将数据分成多个batch（例如每次64个样本）
        for batch_factors, batch_returns in train_loader:
            # 将数据移到GPU（如果可用）
            batch_factors = batch_factors.to(device)  # (batch_size, F, N)
            batch_returns = batch_returns.to(device)  # (batch_size, N)

            # === 步骤1: 前向传播 ===
            # 将数据输入模型，得到预测
            predictions = model(batch_factors)  # (batch_size, N)

            # === 步骤2: 计算损失 ===
            # 比较预测值和真实值
            # MSE = mean((predictions - batch_returns)^2)
            loss = criterion(predictions, batch_returns)

            # === 步骤3: 反向传播 ===
            # 清空之前的梯度（PyTorch会累积梯度，需要手动清零）
            optimizer.zero_grad()

            # 计算梯度：损失对每个参数的导数
            # 这是深度学习的核心！自动微分
            loss.backward()

            # === 步骤4: 更新参数 ===
            # 根据梯度更新模型参数
            # 新参数 = 旧参数 - 学习率 * 梯度
            optimizer.step()

            # 记录损失值（.item()将Tensor转为Python数值）
            train_losses.append(loss.item())

        # 计算本轮平均训练损失
        avg_train_loss = np.mean(train_losses)

        # -------- 验证阶段 --------
        # model.eval(): 设置模型为评估模式
        # 评估模式会禁用Dropout，使用固定的BatchNorm统计量
        model.eval()
        val_losses = []

        # torch.no_grad(): 不计算梯度
        # 验证时不需要梯度，这样可以节省内存和计算时间
        with torch.no_grad():
            for batch_factors, batch_returns in val_loader:
                batch_factors = batch_factors.to(device)
                batch_returns = batch_returns.to(device)

                # 只做前向传播和损失计算，不做反向传播
                predictions = model(batch_factors)
                loss = criterion(predictions, batch_returns)
                val_losses.append(loss.item())

        # 计算本轮平均验证损失
        avg_val_loss = np.mean(val_losses)

        # -------- 记录历史 --------
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        # 打印本轮训练结果
        logger.info(
            f"Epoch {epoch+1}/{n_epochs} - "
            f"Train Loss: {avg_train_loss:.6f}, "
            f"Val Loss: {avg_val_loss:.6f}"
        )

        # -------- 早停检查 --------
        # 如果验证损失下降，说明模型在改善
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0  # 重置计数器

            # 保存最佳模型的参数
            # state_dict()包含所有权重和偏置
            torch.save(model.state_dict(), "best_model.pth")
        else:
            # 验证损失没有改善
            patience_counter += 1
            if patience_counter >= patience:
                # 连续patience轮没改善，停止训练
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # ============ 训练结束 ============
    # 加载训练过程中最好的模型
    # load_state_dict()恢复保存的参数
    model.load_state_dict(torch.load("best_model.pth"))

    return history


def predict_returns(
    model: nn.Module,
    factor_data: np.ndarray,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """
    使用训练好的模型预测收益率

    预测过程：
    1. 将模型设为评估模式
    2. 批量输入因子数据
    3. 模型输出预测的收益率
    4. 收集所有预测结果

    Args:
        model: 训练好的模型（已经通过训练学到了参数）
        factor_data: 因子数据
                    shape (T, F, N)
                    - T: 时间点数
                    - F: 因子数
                    - N: 标的数
        device: 计算设备（"cuda"或"cpu"）
        batch_size: 批次大小
                   一次处理多少个时间点（批量处理更快）

    Returns:
        predictions: 预测的收益率
                    shape (T, N)
                    每个时间点、每个标的的预测收益率
    """
    # 将模型移到指定设备
    model = model.to(device)

    # 设置为评估模式（禁用Dropout等）
    model.eval()

    # 创建数据集
    # 注意：预测时我们不需要真实的收益率，所以用0填充
    dataset = FactorDataset(
        factor_data, np.zeros((len(factor_data), factor_data.shape[2]))  # 占位符
    )

    # 创建数据加载器
    # shuffle=False: 不打乱顺序（预测时要保持时间顺序）
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_predictions = []  # 收集所有batch的预测结果

    # 禁用梯度计算（预测时不需要梯度，节省内存）
    with torch.no_grad():
        for batch_factors, _ in loader:
            # 将数据移到设备
            batch_factors = batch_factors.to(device)

            # 模型预测
            predictions = model(batch_factors)  # (batch_size, N)

            # 将预测结果从GPU移到CPU，并转为numpy数组
            all_predictions.append(predictions.cpu().numpy())

    # 将所有batch的预测拼接起来
    # 例如：3个batch，每个(64, 50)，拼接后(192, 50)
    return np.concatenate(all_predictions, axis=0)


def calculate_factor_metrics(
    predictions: np.ndarray,
    actual_returns: np.ndarray,
    timestamps: pd.DatetimeIndex,
    n_top: int = 20,
    n_bottom: int = 20,
) -> dict:
    """
    计算因子指标（IC、多空收益等）

    Args:
        predictions: shape (T, N) - 预测的收益率（作为因子打分）
        actual_returns: shape (T, N) - 实际收益率
        timestamps: 时间戳
        n_top: 多头持仓数量
        n_bottom: 空头持仓数量

    Returns:
        评估指标字典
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


def run_patchtst_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    patch_size: int = 4,
    stride: int = 2,
    d_model: int = 128,
    n_heads: int = 8,
    n_layers: int = 3,
    batch_size: int = 64,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
) -> dict:
    """
    运行完整的 PatchTST 实验

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        patch_size: patch大小
        stride: patch步长
        d_model: 模型隐藏维度
        n_heads: 注意力头数
        n_layers: Transformer层数
        batch_size: 批次大小
        n_epochs: 训练轮数
        lr: 学习率
        device: 设备
        output_dir: 输出目录
        parallel: 是否使用并行加载数据
        force_recache: 是否强制重新加载数据

    Returns:
        实验结果
    """
    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "patchtst_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info("开始 PatchTST 截面因子预测实验")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"Patch大小: {patch_size}, 步长: {stride}")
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

    # 2. 计算收益率（截面zscore标准化后）
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # 计算未来收益率
    returns_df = close_df.shift(-ret_step) / close_df - 1
    returns_array = returns_df.values  # (T, N)

    # 截面标准化收益率
    logger.info("对收益率进行截面标准化...")
    returns_mean = np.nanmean(returns_array, axis=1, keepdims=True)
    returns_std = np.nanstd(returns_array, axis=1, keepdims=True)
    returns_std = np.where(returns_std < 1e-8, 1.0, returns_std)
    returns_normalized = (returns_array - returns_mean) / returns_std

    # 3. 截面标准化因子
    logger.info("对因子进行截面标准化...")
    factor_mean = np.nanmean(factor_data, axis=2, keepdims=True)  # (T, F, 1)
    factor_std = np.nanstd(factor_data, axis=2, keepdims=True)
    factor_std = np.where(factor_std < 1e-8, 1.0, factor_std)
    factor_normalized = (factor_data - factor_mean) / factor_std

    # 4. 数据拆分 (train: 0.7, val: 0.1, test: 0.2)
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
    model = PatchTST(
        n_vars=n_vars,
        patch_size=patch_size,
        stride=stride,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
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

    # 9. 评估预测结果（计算IC等指标）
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
    ========== PatchTST深度学习实战教程 ==========

    这个主函数演示了完整的PatchTST深度学习工作流程
    适合新手学习和理解整个流程

    【步骤说明】
    1. 配置日志：记录训练过程
    2. 准备数据：选择标的和因子
    3. 运行实验：训练+预测+评估
    4. 查看结果：分析模型表现

    【PatchTST特点】
    - Patch操作：将因子序列切分成patches，降低计算复杂度
    - 时间模式：学习因子间的时间依赖关系
    - 截面预测：预测多个标的的收益率

    【训练过程可视化】

    Epoch 1/50:
    ├─ 训练阶段 (70%数据)
    │  ├─ Batch 1: [64个时间点] → Patch分割 → 前向传播 → 计算损失 → 反向传播 → 更新参数
    │  ├─ Batch 2: [64个时间点] → ...
    │  └─ ...
    │  └─ 平均训练损失: 0.002450
    │
    ├─ 验证阶段 (10%数据)
    │  ├─ Batch 1: [64个时间点] → Patch分割 → 前向传播 → 计算损失 (不更新参数)
    │  └─ ...
    │  └─ 平均验证损失: 0.002380
    │
    └─ 保存最佳模型 ✓

    Epoch 2/50:
    ...

    早停触发: 验证损失连续10轮未改善

    【期望输出】
    训练完成后会看到：
    - IC: 0.0450 (信息系数，衡量预测准确性)
    - Sharpe: 2.5 (夏普比率，风险调整后收益)
    - Annual Return: 0.35 (年化收益35%)
    - Max Drawdown: -0.12 (最大回撤12%)

    【调参建议】
    如果结果不理想，可以尝试：
    1. 调整patch_size (4→8): 改变patch大小
    2. 调整stride (2→4): 改变patch步长
    3. 增加d_model (128→256): 提升模型表达能力
    4. 增加n_layers (3→6): 加深网络
    5. 调整learning_rate (0.001→0.0005): 更稳定的训练

    =====================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # ========== 数据准备 ==========
    # 选择标的：使用前50个股票（新手建议从少量标的开始）
    test_symbols = config.cs_symbols_240501_full[-200:]

    factor_df = pd.read_csv(config.saved_factors_cs)
    test_factors = factor_df["expression"].tolist()

    # ========== 运行实验 ==========
    print("\n" + "=" * 60)
    print("开始训练PatchTST模型...")
    print("=" * 60)
    print(f"标的数量: {len(test_symbols)}")
    print(f"因子数量: {len(test_factors)}")
    print(f"时间范围: 202405 - 202410 (6个月)")
    print(f"预计训练时间: 5-15分钟（取决于GPU性能）")
    print("=" * 60 + "\n")

    results = run_patchtst_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency="30m",
        ret_frequency=config.ret_frequency,
        # PatchTST特有参数
        patch_size=4,  # patch大小（建议：2-8）
        stride=2,  # patch步长（建议：1-4）
        # 模型参数
        d_model=128,  # 特征维度（建议：64-256）
        n_heads=8,  # 注意力头数（建议：4-16）
        n_layers=3,  # 网络层数（建议：2-6）
        # 训练参数
        batch_size=64,  # 批次大小（建议：32-128）
        n_epochs=50,  # 最大训练轮数（建议：50-200）
        lr=0.001,  # 学习率（建议：0.0001-0.01）
    )

    # ========== 查看结果 ==========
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

    # 性能解读
    ic = results.get("ic", 0)
    sharpe = results.get("sharpe_ratio", 0)

    print("\n性能评价：")
    if abs(ic) > 0.05 and abs(sharpe) > 2.0:
        print("✓ 优秀！PatchTST模型表现非常好")
    elif abs(ic) > 0.03 and abs(sharpe) > 1.5:
        print("✓ 良好！PatchTST模型有一定预测能力")
    elif abs(ic) > 0.01:
        print("○ 一般。建议调整patch参数或增加因子")
    else:
        print("✗ 较差。建议重新设计因子或调整模型结构")

    print("\n详细结果已保存，请查看输出目录的图表和CSV文件")
    print("=" * 60 + "\n")
