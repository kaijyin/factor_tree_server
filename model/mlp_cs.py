"""
MLP 截面因子预测模型（基线模型）

最简单的线性模型，用于：
1. 建立性能基线
2. 验证数据预处理
3. 对比深度学习的必要性

核心思想：
- 对每个标的独立地用线性层处理其因子
- 不考虑标的间的关系（无 attention）
- 参数量极少，训练极快

数据流：
输入: (batch, n_factors, n_vars) = (64, 10, 50)
     ↓ transpose
     (batch, n_vars, n_factors) = (64, 50, 10)
     ↓ linear(10 → 1)
输出: (batch, n_vars) = (64, 50)
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm


# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.util.model_dataloader_upgrade import prepare_cs_model_data
from util.evaluate import CrossSectionEvaluator
from util.helper import get_symbols_listed_before_month_from_file

logger = logging.getLogger(__name__)


class SimpleMLP(nn.Module):
    """
    MLP 模型（支持多层堆叠）

    架构：支持堆叠多个相同结构的MLP层

    参数：
    - 无隐藏层：n_factors → 1  (最简单)
    - 单层隐藏层：n_factors → hidden_dim → 1
    - 多层隐藏层：n_factors → hidden_dim → hidden_dim → ... → 1
    """

    def __init__(
        self,
        n_factors: int = 10,
        hidden_dim: int = None,  # None 表示无隐藏层
        n_layers: int = 1,  # 隐藏层的层数
        dropout: float = 0.0,
    ):
        """
        初始化 MLP 模型

        Args:
            n_factors: 因子数量（输入维度）
            hidden_dim: 隐藏层维度（None=无隐藏层，直接线性）
            n_layers: 隐藏层的层数（当hidden_dim不为None时有效）
            dropout: Dropout 概率
        """
        super().__init__()

        self.n_factors = n_factors
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        if hidden_dim is None:
            # 最简单：直接线性映射
            # 10 个因子 → 1 个预测值
            self.model = nn.Linear(n_factors, 1)
        else:
            # 多层 MLP
            layers = []

            # 第一层：n_factors → hidden_dim
            layers.append(nn.Linear(n_factors, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            # 中间层：hidden_dim → hidden_dim (重复 n_layers-1 次)
            for _ in range(n_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

            # 输出层：hidden_dim → 1
            layers.append(nn.Linear(hidden_dim, 1))

            self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入因子数据
               shape (batch_size, n_factors, n_vars)
               例如：(64, 10, 50)

        Returns:
            predictions: 预测的收益率
                        shape (batch_size, n_vars)
                        例如：(64, 50)
        """
        # 输入: (batch, n_factors, n_vars) = (64, 10, 50)
        batch_size, n_factors, n_vars = x.shape

        # 转置: (batch, n_vars, n_factors) = (64, 50, 10)
        # 现在每个标的是一个 10 维向量
        x = x.transpose(1, 2)

        # 对每个标的独立预测
        # 输入: (64, 50, 10)
        # 输出: (64, 50, 1)
        predictions = self.model(x)

        # 压缩最后一维: (64, 50, 1) -> (64, 50)
        predictions = predictions.squeeze(-1)

        return predictions


# ==================== 数据集类（与 iTransformer 相同）====================


class FactorDataset(Dataset):
    """截面因子数据集"""

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        return self.factor_data[idx], self.returns[idx]


# ==================== 损失函数 ====================


def wpcc_loss(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    加权Pearson相关系数损失（WPCC）- 多空策略版本

    按预测值排序，给头部（做多）和尾部（做空）更高权重，中间权重最小
    适用于多空策略：关注能否准确预测极端收益

    权重分布：U型曲线（两端高，中间低）
    - 头部股票（做多）：高权重
    - 中间股票（不交易）：低权重
    - 尾部股票（做空）：高权重

    Args:
        preds: 预测值，shape (batch_size, N) 或 (N,)
        y: 真实值，shape (batch_size, N) 或 (N,)

    Returns:
        loss: 负的加权相关系数
    """
    # 确保是2D
    if preds.dim() == 1:
        preds = preds.unsqueeze(0)
        y = y.unsqueeze(0)

    # 处理每个batch
    losses = []
    for i in range(preds.size(0)):
        pred = preds[i].unsqueeze(1)  # (N, 1)
        target = y[i].unsqueeze(1)  # (N, 1)

        # 按预测值排序
        _, argsort = torch.sort(pred, descending=True, dim=0)
        argsort = argsort.squeeze()

        # 构建 U 型权重：两端高，中间低
        # 使用抛物线：w(x) = 4 * (x - 0.5)^2，归一化到 [0, 1]
        n = pred.shape[0]
        weight = torch.zeros(pred.shape, device=pred.device)

        # 生成 U 型权重
        positions = torch.linspace(0, 1, n, device=pred.device)  # [0, 1]
        # U型曲线：距离中心越远权重越大
        # w = (2 * |pos - 0.5|)^2，范围 [0, 1]
        weight_values = (2 * torch.abs(positions - 0.5)) ** 2
        # 归一化，使最小权重不为0（避免完全忽略中间股票）
        weight_values = 0.1 + 0.9 * weight_values  # 范围 [0.1, 1.0]
        weight_new = weight_values.unsqueeze(1)

        weight[argsort, :] = weight_new

        # 计算加权协方差
        wcov = (pred * target * weight).sum(dim=0) / weight.sum(dim=0) - (
            (pred * weight).sum(dim=0) / weight.sum(dim=0)
        ) * ((target * weight).sum(dim=0) / weight.sum(dim=0))

        # 计算加权标准差
        pred_std = torch.sqrt(
            ((pred - pred.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
        )
        y_std = torch.sqrt(
            ((target - target.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
        )

        # 加权相关系数
        wpcc = wcov / (pred_std * y_std + 1e-8)
        losses.append(-wpcc.mean())  # 负号：最大化相关性

    return torch.stack(losses).mean()


# ==================== 训练函数（与 iTransformer 相同）====================


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda",
    patience: int = 10,
    loss_func: str = "mse",
) -> dict:
    """
    训练 MLP 模型

    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        n_epochs: 训练轮数
        lr: 学习率
        device: 计算设备
        patience: 早停耐心值
        loss_func: 损失函数类型
                  "mse" - 均方误差损失（默认）
                  "ic_loss" - 负IC损失（直接优化截面相关性，均等权重）
                  "wpcc_loss" - 加权Pearson相关系数损失（多空策略：头尾高权重，中间低权重）

    Returns:
        dict: 训练历史
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 定义IC损失函数
    def ic_loss_fn(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算负IC作为损失函数

        IC (Information Coefficient) = 预测值和真实值的Pearson相关系数
        我们希望最大化IC，所以返回负IC作为损失（最小化损失 = 最大化IC）

        Args:
            predictions: shape (batch_size, N) - 模型预测值
            targets: shape (batch_size, N) - 真实值

        Returns:
            loss: 负IC的平均值（标量）
        """
        batch_size = predictions.shape[0]
        ic_values = []

        # 对每个时间点（batch中的每个样本）计算IC
        for i in range(batch_size):
            pred = predictions[i]  # (N,)
            tgt = targets[i]  # (N,)

            # 计算均值
            pred_mean = torch.mean(pred)
            tgt_mean = torch.mean(tgt)

            # 计算协方差和标准差
            pred_centered = pred - pred_mean
            tgt_centered = tgt - tgt_mean

            covariance = torch.mean(pred_centered * tgt_centered)
            pred_std = torch.sqrt(torch.mean(pred_centered**2) + 1e-8)
            tgt_std = torch.sqrt(torch.mean(tgt_centered**2) + 1e-8)

            # 计算Pearson相关系数
            ic = covariance / (pred_std * tgt_std + 1e-8)
            ic_values.append(ic)

        # 返回负IC的平均值（因为要最小化损失）
        return -torch.mean(torch.stack(ic_values))

    # 根据参数选择损失函数
    if loss_func == "ic_loss":
        logger.info("使用IC损失函数（直接优化截面相关性）")
        criterion = ic_loss_fn
    elif loss_func == "wpcc_loss":
        logger.info("使用WPCC损失函数（多空策略：头尾高权重，中间低权重，U型分布）")
        criterion = wpcc_loss
    # 试一下添加icir_loss，也就是除以std
    else:  # default: "mse"
        logger.info("使用MSE损失函数")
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

            predictions = model(batch_factors)
            loss = criterion(predictions, batch_returns)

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
            torch.save(model.state_dict(), "best_mlp_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # 加载最佳模型
    model.load_state_dict(torch.load("best_mlp_model.pth"))

    os.remove("best_mlp_model.pth")

    return history


# ==================== 预测函数（与 iTransformer 相同）====================


def predict_returns(
    model: nn.Module,
    factor_data: np.ndarray,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """使用训练好的模型预测收益率"""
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


# ==================== 实验运行函数（与 iTransformer 相同接口）====================


def run_mlp_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    hidden_dim: int = None,  # None=无隐藏层（最简单）
    n_layers: int = 1,  # 隐藏层的层数
    batch_size: int = 64,
    n_epochs: int = 100,
    patience: int = 10,
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
    dropout: float = 0.1,
    seg_num: int = 10,
    fee_rate: float = 0.0,
    loss_func: str = "mse",
    seed: int = 42,
    train_size: float = 0.6,
    val_size: float = 0.1,
    blank_step: int = 0,
    close_df_frequency: str = None,
) -> dict:
    """
    运行完整的 MLP 实验

    接口与 iTransformer 完全一致，方便对比

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        hidden_dim: 隐藏层维度（None=无隐藏层）
        n_layers: 隐藏层的层数（当hidden_dim不为None时有效）
        batch_size: 批次大小
        n_epochs: 训练轮数
        patience: 早停耐心值
        lr: 学习率
        device: 设备
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据
        dropout: Dropout概率
        seg_num: 分组数量
        fee_rate: 手续费率
        loss_func: 损失函数类型
                  "mse" - 均方误差损失（默认）
                  "ic_loss" - 负IC损失（直接优化截面相关性，均等权重）
                  "wpcc_loss" - 加权Pearson相关系数损失（多空策略：头尾高权重，中间低权重）
        seed: 随机种子，用于保证实验的可复现性（默认42）
        train_size: 训练集比例
        val_size: 验证集比例
        blank_step: 空白步数（默认: 0），用于收益率计算时的偏移
        close_df_frequency: 收盘价数据频率（默认None与frequency一致）
            用于场景：因子用30m频率，但收益率计算需要更细粒度的close数据（如1m）
            例如预测未来1m-30m收益率时，保留1m开仓时间
    Returns:
        实验结果字典
    """
    # ==================== 设置随机种子，保证可复现性 ====================
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多GPU情况
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"随机种子已设置为: {seed}")
    # ================================================================

    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "mlp_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 MLP 截面因子预测实验（基线模型）")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    if hidden_dim:
        logger.info(f"隐藏层维度: {hidden_dim}")
        logger.info(f"隐藏层层数: {n_layers}")
        logger.info(f"Dropout: {dropout}")
    else:
        logger.info(f"模型结构: 无隐藏层（纯线性）")
    logger.info(f"设备: {device}")

    # 1. 加载数据（与 iTransformer 相同）
    logger.info("加载数据...")
    data = prepare_cs_model_data(
        symbols=symbols,
        factors=factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        parallel=parallel,
        force_recache=force_recache,
        close_df_frequency=close_df_frequency,
    )
    factor_idx_dict = {factor: i for i, factor in enumerate(factors)}
    symbol_idx_dict = {symbol: i for i, symbol in enumerate(symbols)}

    factor_data = data["factor_data"]  # (T, F, N)
    close_df = data["close_df"]  # (T, N)
    timestamps = data["timestamps"]

    logger.info(f"数据形状: factor_data={factor_data.shape}, close_df={close_df.shape}")

    # 2. 计算收益率
    logger.info("计算收益率...")

    # 根据close_df的实际频率计算步长
    actual_close_frequency = close_df_frequency if close_df_frequency else frequency
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(actual_close_frequency).total_seconds()
    )

    returns_df_full = close_df.shift(-ret_step) / close_df.shift(-blank_step) - 1

    # 如果close_df频率与factor频率不同，需要对齐到factor的时间戳
    if close_df_frequency and close_df_frequency != frequency:
        logger.info(
            f"将收益率从{close_df_frequency}频率对齐到{frequency}频率的时间戳..."
        )
        # 统一时间戳精度为秒级（去除毫秒差异）
        timestamps_normalized = pd.DatetimeIndex(timestamps).floor("s")
        returns_index_normalized = returns_df_full.index.floor("s")

        # 统一时区：将收益率索引的时区移除（转换为naive时间戳）
        if returns_index_normalized.tz is not None:
            returns_index_normalized = returns_index_normalized.tz_localize(None)
            logger.info("已移除收益率索引的时区信息")

        # 更新索引并重建索引
        returns_df_full.index = returns_index_normalized

        # 使用 reindex 进行对齐，允许部分匹配
        returns_df = returns_df_full.reindex(timestamps_normalized)
        returns_df = returns_df.shift(-1)
        logger.info(f"对齐后收益率shape: {returns_df.shape}")

        # 验证匹配数量
        n_matched = len(returns_df)
        n_expected = len(timestamps)
        if n_matched != n_expected:
            logger.warning(f"时间戳匹配不完全: 期望{n_expected}, 实际有效{n_matched}")
    else:
        returns_df = returns_df_full
    # returns_df = returns_df.fillna(0)
    # factor_data = np.nan_to_num(factor_data, nan=0)
    returns_array = returns_df.values
    # ========== 随机因子实验：用于检查过拟合 ==========
    # 取消注释下面一行，测试随机因子的表现
    # factor_data = np.random.randint(-100, 101, size=factor_data.shape).astype(float)

    # 更强的随机性测试：完全打乱因子和收益率的对应关系
    # np.random.shuffle(returns_array)  # 打乱收益率顺序
    # =================================================

    # 对因子进行截面极端值处理（quantile clipping）和标准化
    logger.info("对因子进行截面quantile去极值和标准化...")
    # 向量化处理：直接在截面维度（axis=2）上计算分位数
    # factor_data shape: (time, factors, stocks)
    # q_low = np.nanquantile(
    #     factor_data, 0.005, axis=2, keepdims=True
    # )  # shape: (time, factors, 1)
    # q_high = np.nanquantile(
    #     factor_data, 0.995, axis=2, keepdims=True
    # )  # shape: (time, factors, 1)
    # factor_data = np.clip(factor_data, q_low, q_high)  # 利用广播机制
    # 截面标准化收益率
    # logger.info("对收益率进行截面标准化...")
    returns_mean = np.nanmean(returns_array, axis=1, keepdims=True)
    returns_std = np.nanstd(returns_array, axis=1, keepdims=True)
    returns_std = np.where(returns_std < 1e-8, 1.0, returns_std)
    returns_normalized = (returns_array - returns_mean) / returns_std
    returns_normalized = np.nan_to_num(returns_normalized, nan=0)

    # 用rank对收益率进行标准化
    logger.info("对收益率进行截面rank标准化...")

    # 返回每只股票在该截面的rank, 范围0-1, 忽略nan
    def rank_normalize(x, axis=1):
        # x为2d: (time, stock)
        ranks = np.argsort(np.argsort(x, axis=axis), axis=axis)  # 最小的rank为0
        nan_mask = np.isnan(x)
        n_valid = np.sum(~nan_mask, axis=axis, keepdims=True)
        normed_ranks = ranks / (n_valid - 1 + 1e-8)  # 0~1之间
        normed_ranks[nan_mask] = 0  # nan的地方补0
        return normed_ranks

    # returns_normalized = rank_normalize(returns_array)
    # 3. 截面标准化因子
    logger.info("对因子进行截面标准化...")
    factor_mean = np.nanmean(factor_data, axis=2, keepdims=True)
    factor_std = np.nanstd(factor_data, axis=2, keepdims=True)
    factor_std = np.where(factor_std < 1e-8, 1.0, factor_std)
    factor_normalized = (factor_data - factor_mean) / factor_std
    factor_normalized = np.nan_to_num(factor_normalized, nan=0)

    # 对因子做截面rank标准化
    def factor_rank_normalize(f_data):
        # f_data: (time, factors, stocks)
        # 目标: 对每个时间、每个factor的截面(stock维)做rank
        orig_shape = f_data.shape
        f_data_flat = f_data.reshape(-1, f_data.shape[-1])  # (time*factors, stocks)
        ranks = np.argsort(np.argsort(f_data_flat, axis=1), axis=1)
        nan_mask = np.isnan(f_data_flat)
        n_valid = np.sum(~nan_mask, axis=1, keepdims=True)
        normed_ranks = ranks / (n_valid - 1 + 1e-8)
        normed_ranks[nan_mask] = 0
        normed_ranks = normed_ranks.reshape(orig_shape)
        return normed_ranks

    # factor_normalized = factor_rank_normalize(factor_data)

    # 4. 数据拆分
    T = len(factor_normalized)
    train_end = int(T * train_size)
    val_end = int(T * (train_size + val_size))

    train_factors = factor_normalized[:train_end]
    train_returns = returns_normalized[:train_end]

    val_factors = factor_normalized[train_end:val_end]
    val_returns = returns_normalized[train_end:val_end]

    test_factors = factor_normalized[val_end:]
    test_returns = returns_normalized[val_end:]
    test_returns_raw = returns_array[val_end:]  # 保存原始收益率用于计算实际收益
    test_timestamps = timestamps[val_end:]

    logger.info(
        f"数据拆分: 训练集={train_factors.shape[0]},时间范围={timestamps[0]} - {timestamps[train_end]}, "
        f"验证集={val_factors.shape[0]},时间范围={timestamps[train_end]} - {timestamps[val_end]}, "
        f"测试集={test_factors.shape[0]},时间范围={timestamps[val_end]} - {timestamps[-1]}"
    )

    # 5. 创建数据加载器
    train_dataset = FactorDataset(train_factors, train_returns)
    val_dataset = FactorDataset(val_factors, val_returns)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 6. 创建模型
    n_factors_count = factor_data.shape[1]
    model = SimpleMLP(
        n_factors=n_factors_count,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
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
        patience=patience,
        loss_func=loss_func,
    )

    # 8. 测试集预测
    logger.info("在测试集上预测...")
    test_predictions = predict_returns(
        model=model,
        factor_data=test_factors,
        device=device,
        batch_size=1,
    )

    # 9. 评估预测结果（使用 CrossSectionEvaluator）
    logger.info("计算评估指标...")

    # 创建evaluator并计算指标
    evaluator = CrossSectionEvaluator(
        factor_values=test_predictions,  # 模型预测作为因子值
        returns=test_returns,  # 标准化后的收益率（用于计算IC）
        timestamps=test_timestamps,
        returns_raw=test_returns_raw,
        ret_step=ret_step,
        seg_num=seg_num,
        fee_rate=fee_rate,
        symbol_idx_dict=symbol_idx_dict,  # 传入symbol与idx的对应关系
    )

    # 计算所有指标
    evaluator.calculate_metrics()

    # 提取结果
    ic_series = evaluator.series_data["ic_values"]
    rankic_series = evaluator.series_data["rankic_values"]
    long_short_series = evaluator.series_data["long_short_returns"]

    results = {
        "ic": evaluator.metrics["ic"],
        "ic_std": evaluator.metrics["ic_std"],
        "ic_ir": evaluator.metrics["icir"],
        "rankic": evaluator.metrics["rankic"],
        "rankic_std": evaluator.metrics["rankic_std"],
        "rankic_ir": evaluator.metrics["rankicir"],
        "sharpe_ratio": evaluator.metrics["sharpe_ratio"],
        "annual_return": evaluator.metrics["annual_return"],
        "max_drawdown": evaluator.metrics["max_drawdown"],
        "calmar_ratio": evaluator.metrics["calmar_ratio"],
        "train_history": history,
        "evaluator": evaluator,  # 保存evaluator用于后续绘图
    }

    # 保存结果
    results_to_save = {
        k: v for k, v in results.items() if k not in ["train_history", "evaluator"]
    }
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

    # 保存因子字典
    with open(os.path.join(output_dir, "factor_idx_dict.json"), "w") as f:
        json.dump(factor_idx_dict, f, indent=2)
    logger.info(f"因子字典已保存到 {output_dir}/factor_idx_dict.json")

    # 保存symbol字典
    with open(os.path.join(output_dir, "symbol_idx_dict.json"), "w") as f:
        json.dump(symbol_idx_dict, f, indent=2)
    logger.info(f"Symbol字典已保存到 {output_dir}/symbol_idx_dict.json")

    # 保存模型配置（用于未来加载模型）
    model_config = {
        "n_factors": n_factors_count,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "dropout": dropout,
        "loss_func": loss_func,
        "lr": lr,
        "batch_size": batch_size,
        "frequency": frequency,
        "ret_frequency": ret_frequency,
        "seg_num": seg_num,
        "fee_rate": fee_rate,
        "train_size": train_size,
        "val_size": val_size,
        "seed": seed,
        "blank_step": blank_step,
        "close_df_frequency": close_df_frequency,
    }
    with open(os.path.join(output_dir, "model_config.json"), "w") as f:
        json.dump(model_config, f, indent=2)
    logger.info(f"模型配置已保存到 {output_dir}/model_config.json")

    # 保存币种选中频率统计
    try:
        if hasattr(evaluator, "symbol_selection_stats"):
            # 保存每个分组的选中频率统计
            symbol_stats_dir = os.path.join(output_dir, "symbol_selection_stats")
            os.makedirs(symbol_stats_dir, exist_ok=True)

            # 1. 保存各分组的选中频率
            for seg_id, selection_counts in evaluator.symbol_selection_stats.items():
                seg_df = pd.DataFrame(
                    list(selection_counts.items()),
                    columns=["symbol", "selection_count"],
                ).sort_values("selection_count", ascending=False)
                seg_df["selection_probability"] = seg_df["selection_count"] / len(
                    test_timestamps
                )
                seg_df.to_csv(
                    os.path.join(symbol_stats_dir, f"segment_{seg_id}_selection.csv"),
                    index=False,
                )

            # 2. 保存汇总统计：每个币种在所有分组中的选中概率
            summary_stats = {}
            for symbol in symbols:
                symbol_stat = {"symbol": symbol}
                for seg_id in range(seg_num):
                    count = evaluator.symbol_selection_stats.get(seg_id, {}).get(
                        symbol, 0
                    )
                    prob = (
                        count / len(test_timestamps) if len(test_timestamps) > 0 else 0
                    )
                    symbol_stat[f"seg_{seg_id}_count"] = count
                    symbol_stat[f"seg_{seg_id}_prob"] = prob
                summary_stats[symbol] = symbol_stat

            summary_df = pd.DataFrame(summary_stats.values())
            summary_df.to_csv(
                os.path.join(symbol_stats_dir, "all_symbols_selection_summary.csv"),
                index=False,
            )

            logger.info(f"币种选中频率统计已保存到 {symbol_stats_dir}/")
    except Exception as e:
        logger.warning(f"币种选中频率统计保存失败: {e}")

    # 使用新的绘图接口绘制综合分析图
    try:
        evaluator.plot_analysis(
            output_path=os.path.join(output_dir, "comprehensive_analysis.png"),
            title=f"MLP Model Prediction Analysis\nFactors: {len(factors)}, Symbols: {len(symbols)}",
            test_evaluator=None,  # 暂无测试集evaluator
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )
        logger.info(f"综合分析图表已保存到 {output_dir}/comprehensive_analysis.png")
    except Exception as e:
        logger.warning(f"综合分析图绘制失败: {e}")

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
            y=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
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
            x=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
        )
        axes[1, 1].set_xlabel("IC")
        axes[1, 1].set_ylabel("Frequency")
        axes[1, 1].set_title("IC Distribution")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training_analysis.png"), dpi=150)
        plt.close()
        logger.info(f"训练分析图表已保存到 {output_dir}/training_analysis.png")
    except Exception as e:
        logger.warning(f"训练分析图绘制失败: {e}")

    logger.info("=" * 80)
    logger.info("实验完成!")
    logger.info(f"IC: {results['ic']:.4f} (±{results['ic_std']:.4f})")
    logger.info(f"RankIC: {results['rankic']:.4f} (±{results['rankic_std']:.4f})")
    logger.info(f"Sharpe: {results['sharpe_ratio']:.4f}")
    logger.info(f"Annual Return: {results['annual_return']:.4f}")
    logger.info(f"Max Drawdown: {results['max_drawdown']:.4f}")
    logger.info(f"Calmar Ratio: {results['calmar_ratio']:.4f}")
    logger.info(f"结果已保存到: {output_dir}")
    logger.info("=" * 80)

    return results


if __name__ == "__main__":
    """
    ========== MLP 基线模型测试 ==========

    MLP 作为基线的优势：
    1. 参数量少：纯线性只有 10×1+1 = 11 个参数
    2. 训练快：几秒钟就能训练完
    3. 可解释：可以查看每个因子的权重
    4. 稳定：不易过拟合

    与 iTransformer 对比：
    - iTransformer: ~200K 参数，学习标的间关系
    - MLP: ~11 参数，每个标的独立预测

    预期：
    - 如果 MLP 表现好 → 标的间关系不重要
    - 如果 iTransformer 好很多 → 标的间关系很重要

    =====================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    factor_df = pd.read_csv(config.all_llm_factors_cs)
    test_factors = factor_df["expression"].tolist()
    start_month = "202405"
    end_month = "202512"
    # 试试lambdarank和ndcg
    test_symbols = get_symbols_listed_before_month_from_file(
        config.binance_symbols_file_path, start_month, 0
    )

    # test_symbols = test_symbols[:100]

    frequency = "30m"
    ret_frequency = "30m"
    force_recache = False
    parallel = True
    blank_step = 1
    # close_df_frequency: 设置为"1m"表示用1m的close数据计算收益率
    # 用于场景：30m因子预测未来1m-30m收益率，保留1m开仓时间
    close_df_frequency = "1m"  # None表示与frequency一致，设为"1m"使用1分钟数据
    model_name = f"mlp_bn_30m_full_step1"
    seg_num = 10
    fee_rate = 0.0000

    seed = 42
    n_epochs = 50
    batch_size = 256
    lr = 0.001
    patience = 5
    hidden_dim = 64
    n_layers = 4
    dropout = 0.1
    loss_func = "ic_loss"
    train_size = 0.7
    val_size = 0.1

    result = run_mlp_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
        batch_size=batch_size,
        n_epochs=n_epochs,
        patience=patience,
        lr=lr,
        loss_func=loss_func,
        seg_num=seg_num,
        fee_rate=fee_rate,
        output_dir=config.outputdir + f"/model/mlp_cs/deep_mlp/{model_name}",
        seed=seed,
        parallel=parallel,
        force_recache=force_recache,
        train_size=train_size,
        val_size=val_size,
        blank_step=blank_step,
        close_df_frequency=close_df_frequency,
    )

    print(
        f"{result.get('ic', 0):>8.4f} "
        f"{result.get('rankic', 0):>8.4f} "
        f"{result.get('sharpe_ratio', 0):>8.2f} "
        f"{result.get('annual_return', 0):>10.2%} "
        f"{result.get('max_drawdown', 0):>10.2%}"
    )
