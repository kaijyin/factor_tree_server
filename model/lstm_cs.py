"""
LSTM 截面因子预测模型（时序模型）

核心思想：
- 使用LSTM学习每个标的的因子时序特征
- 每个标的独立训练，捕捉个体时序模式
- 输入包含历史信息：(batch, n_vars, seq_len, n_factors)

数据流：
输入: (batch, n_vars, seq_len, n_factors) = (64, 50, 10, 10)
     ↓ reshape为每个symbol独立处理
     (batch*n_vars, seq_len, n_factors) = (3200, 10, 10)
     ↓ LSTM(10 → hidden_dim)
     (batch*n_vars, hidden_dim)
     ↓ linear(hidden_dim → 1)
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
from model.util.model_dataloader_cs import prepare_cs_model_data
from util.evaluate import PortfolioMetrics, CrossSectionEvaluator

logger = logging.getLogger(__name__)


class SimpleLSTM(nn.Module):
    """
    LSTM 时序模型（支持多层堆叠）

    架构：LSTM + 全连接层
    - 使用LSTM学习时序特征
    - 每个标的独立处理

    参数：
    - n_factors: 因子数量（输入特征维度）
    - hidden_dim: LSTM隐藏层维度
    - n_layers: LSTM层数
    - dropout: Dropout概率
    """

    def __init__(
        self,
        n_factors: int = 10,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.2,
    ):
        """
        初始化 LSTM 模型

        Args:
            n_factors: 因子数量（输入维度）
            hidden_dim: LSTM隐藏层维度
            n_layers: LSTM层数
            dropout: Dropout概率
        """
        super().__init__()

        self.n_factors = n_factors
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=n_factors,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )

        # 输出层
        self.fc = nn.Linear(hidden_dim, 1)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入因子数据
               shape (batch_size, n_vars, seq_len, n_factors)
               例如：(64, 50, 10, 10)

        Returns:
            predictions: 预测的收益率
                        shape (batch_size, n_vars)
                        例如：(64, 50)
        """
        # 输入: (batch, n_vars, seq_len, n_factors) = (64, 50, 10, 10)
        batch_size, n_vars, seq_len, n_factors = x.shape

        # Reshape: 将batch和n_vars合并，每个symbol独立处理
        # (batch, n_vars, seq_len, n_factors) -> (batch*n_vars, seq_len, n_factors)
        x = x.reshape(batch_size * n_vars, seq_len, n_factors)

        # LSTM forward
        # 输入: (batch*n_vars, seq_len, n_factors) = (3200, 10, 10)
        # 输出: (batch*n_vars, seq_len, hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 取最后一个时间步的输出
        # (batch*n_vars, hidden_dim)
        last_out = lstm_out[:, -1, :]

        # Dropout
        last_out = self.dropout(last_out)

        # 全连接层
        # 输入: (batch*n_vars, hidden_dim)
        # 输出: (batch*n_vars, 1)
        predictions = self.fc(last_out)

        # Reshape回原来的形状
        # (batch*n_vars, 1) -> (batch, n_vars)
        predictions = predictions.reshape(batch_size, n_vars)

        return predictions


# ==================== 数据集类 ====================


class FactorTimeSeriesDataset(Dataset):
    """时序因子数据集"""

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray, seq_len: int):
        """
        Args:
            factor_data: shape (T, F, N) - 时间, 因子, 标的
            returns: shape (T, N) - 时间, 标的
            seq_len: 时序长度
        """
        self.seq_len = seq_len
        self.n_samples = len(factor_data) - seq_len + 1

        # 创建时序样本
        self.samples = []
        self.targets = []

        for i in range(self.n_samples):
            # 提取时序窗口: (seq_len, F, N)
            seq_factors = factor_data[i : i + seq_len]
            # 转置为: (N, seq_len, F)
            seq_factors = np.transpose(seq_factors, (2, 0, 1))

            # 目标是当前时刻的收益: (N,)
            target = returns[i + seq_len - 1]

            self.samples.append(torch.FloatTensor(seq_factors))
            self.targets.append(torch.FloatTensor(target))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.samples[idx], self.targets[idx]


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


# ==================== 训练函数 ====================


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
    训练 LSTM 模型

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
            torch.save(model.state_dict(), "best_lstm_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # 加载最佳模型
    model.load_state_dict(torch.load("best_lstm_model.pth"))

    os.remove("best_lstm_model.pth")

    return history


# ==================== 预测函数 ====================


def predict_returns(
    model: nn.Module,
    factor_data: np.ndarray,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """使用训练好的模型预测收益率"""
    model = model.to(device)
    model.eval()

    # 创建数据集（注意这里不需要真实的returns，用dummy值即可）
    seq_len = factor_data.shape[1]  # (n_samples, seq_len, n_factors, n_vars)
    n_samples = factor_data.shape[0]
    n_vars = factor_data.shape[3]

    # 将数据转换为torch tensor
    factor_tensor = torch.FloatTensor(factor_data)

    all_predictions = []

    with torch.no_grad():
        # 分批预测
        for i in range(0, n_samples, batch_size):
            end_idx = min(i + batch_size, n_samples)
            batch_factors = factor_tensor[i:end_idx].to(device)

            predictions = model(batch_factors)
            all_predictions.append(predictions.cpu().numpy())

    return np.concatenate(all_predictions, axis=0)


# ==================== 实验运行函数 ====================


def run_lstm_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    seq_len: int = 10,  # 时序长度
    hidden_dim: int = 64,
    n_layers: int = 2,
    batch_size: int = 64,
    n_epochs: int = 100,
    patience: int = 10,
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
    dropout: float = 0.2,
    seg_num: int = 10,
    fee_rate: float = 0.0,
    loss_func: str = "mse",
    seed: int = 42,
) -> dict:
    """
    运行完整的 LSTM 实验

    接口与 MLP 完全一致，方便对比

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        seq_len: 时序长度（用多少个历史时刻）
        hidden_dim: LSTM隐藏层维度
        n_layers: LSTM层数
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
        output_dir = os.path.join(config.outputdir, "lstm_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 LSTM 截面因子预测实验（时序模型）")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"时序长度: {seq_len}")
    logger.info(f"LSTM隐藏层维度: {hidden_dim}")
    logger.info(f"LSTM层数: {n_layers}")
    logger.info(f"Dropout: {dropout}")
    logger.info(f"设备: {device}")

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
    returns_df = returns_df.fillna(0)
    factor_data = np.nan_to_num(factor_data, nan=0)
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

    # 4. 数据拆分（考虑时序长度）
    T = len(factor_normalized)
    train_end = int(T * 0.7)
    val_end = int(T * 0.8)

    # 保存测试集的真实收益率和时间戳（用于后续评估）
    test_returns = returns_normalized[val_end:]
    test_returns_raw = returns_array[val_end:]
    test_timestamps = timestamps[val_end:]

    # 计算实际预测的样本数（现在预测下一个时刻）
    train_samples = train_end - seq_len  # 预测时间范围: [seq_len, train_end-1]
    val_samples = val_end - train_end  # 预测时间范围: [train_end, val_end-1]
    test_samples = T - val_end  # 预测时间范围: [val_end, T-1]

    logger.info(
        f"数据拆分: "
        f"训练集={train_samples}样本,预测时间范围={timestamps[seq_len]} - {timestamps[train_end-1]}, "
        f"验证集={val_samples}样本,预测时间范围={timestamps[train_end]} - {timestamps[val_end-1]}, "
        f"测试集={test_samples}样本,预测时间范围={timestamps[val_end]} - {timestamps[T-1]}"
    )

    # 5. 创建数据加载器（包含时序）
    # 训练集：从时间 0 开始，使用 factor[i:i+seq_len] 预测 returns[i+seq_len]
    # 预测范围 [seq_len, train_end-1]
    train_dataset = FactorTimeSeriesDataset(
        factor_data=factor_normalized[0:train_end],
        returns=returns_normalized[0:train_end],
        seq_len=seq_len,
    )
    # 验证集：为了预测从 train_end 开始，需要从 train_end - seq_len 开始提供历史数据
    val_dataset = FactorTimeSeriesDataset(
        factor_data=factor_normalized[train_end - seq_len + 1 : val_end],
        returns=returns_normalized[train_end - seq_len + 1 : val_end],
        seq_len=seq_len,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 6. 创建模型
    n_factors_count = factor_data.shape[1]
    model = SimpleLSTM(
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
    # 准备测试数据（需要包含时序）
    # 为了预测从 val_end 开始，需要从 val_end - seq_len 开始提供历史数据
    test_dataset = FactorTimeSeriesDataset(
        factor_data=factor_normalized[val_end - seq_len + 1 :],
        returns=returns_normalized[val_end - seq_len + 1 :],
        seq_len=seq_len,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    all_predictions = []
    with torch.no_grad():
        for batch_factors, _ in test_loader:
            batch_factors = batch_factors.to(device)
            predictions = model(batch_factors)
            all_predictions.append(predictions.cpu().numpy())

    test_predictions = np.concatenate(all_predictions, axis=0)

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

    # 使用新的绘图接口绘制综合分析图
    try:
        evaluator.plot_analysis(
            output_path=os.path.join(output_dir, "comprehensive_analysis.png"),
            title=f"LSTM Model Prediction Analysis\nFactors: {len(factors)}, Symbols: {len(symbols)}",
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
    ========== LSTM 时序模型测试 ==========

    LSTM 的优势：
    1. 学习时序模式：能捕捉因子的时序演化
    2. 记忆能力：通过门控机制保留重要历史信息
    3. 非线性建模：比线性模型更强的拟合能力

    与 MLP 对比：
    - MLP: 只看当前时刻因子值
    - LSTM: 利用历史seq_len个时刻的因子值

    预期：
    - 如果时序信息重要 → LSTM应该明显好于MLP
    - 如果时序信息不重要 → LSTM可能过拟合，不如MLP

    =====================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试
    test_symbols = config.cs_symbols_240501_full[20:120]

    factor_df = pd.read_csv(config.saved_factors_cs_with_large)
    test_factors = factor_df["expression"].tolist()
    start_month = config.start_month
    end_month = config.end_month
    frequency = "30m"
    ret_frequency = "30m"
    lr = 0.001
    n_epochs = 50
    seg_num = 10
    batch_size = 64
    patience = 5
    seed = 42
    fee_rate = 0.0002
    loss_func = "ic_loss"

    seq_len = 10  # 使用过去10个时刻的数据
    hidden_dim = 64
    n_layers = 2
    dropout = 0.2

    result = run_lstm_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        seq_len=seq_len,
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
        output_dir=config.outputdir + "/model/lstm_cs/baseline",
        seed=seed,
    )

    print(
        f"{result.get('ic', 0):>8.4f} "
        f"{result.get('rankic', 0):>8.4f} "
        f"{result.get('sharpe_ratio', 0):>8.2f} "
        f"{result.get('annual_return', 0):>10.2%} "
        f"{result.get('max_drawdown', 0):>10.2%}"
    )
