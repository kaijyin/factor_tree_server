"""
四分支集成深度学习模型（截面因子预测）

移植自 model.py 的核心架构：
1. 四分支网络（原始特征 + 3个噪声特征）
2. 独立的特征提取和深层网络
3. WPCC损失函数（加权Pearson相关系数）
4. 噪声增强训练
5. Lookahead优化器

数据流：
输入: (batch, n_factors, n_vars) = (64, 10, 50)
     ↓ 添加噪声 × 3
     (batch, n_factors * 4, n_vars) = (64, 40, 50)
     ↓ 4个独立分支处理
     (batch, n_vars, 4) = (64, 50, 4)
     ↓ 融合层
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
from util.evaluate import PortfolioMetrics

logger = logging.getLogger(__name__)


# ==================== Lookahead 优化器 ====================


class Lookahead(torch.optim.Optimizer):
    """
    Lookahead 优化器

    维护快权重和慢权重：
    - 快权重：快速探索
    - 慢权重：稳定收敛

    Args:
        optimizer: 基础优化器
        k: 每k步更新一次慢权重
        alpha: 慢权重更新比例
    """

    def __init__(self, optimizer, k=5, alpha=0.5):
        self.optimizer = optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state
        self.fast_state = self.optimizer.state

        # 保存慢权重
        for group in self.param_groups:
            group["counter"] = 0

        self.slow_weights = [
            [p.clone().detach() for p in group["params"]] for group in self.param_groups
        ]

    def step(self, closure=None):
        loss = self.optimizer.step(closure)

        for group, slow_weights in zip(self.param_groups, self.slow_weights):
            group["counter"] += 1

            if group["counter"] >= self.k:
                # 更新慢权重
                for p, q in zip(group["params"], slow_weights):
                    if p.grad is None:
                        continue
                    q.data.add_(self.alpha, p.data - q.data)
                    p.data.copy_(q.data)
                group["counter"] = 0

        return loss

    def state_dict(self):
        fast_state_dict = self.optimizer.state_dict()
        slow_state = {
            (id(k) if isinstance(k, torch.Tensor) else k): v
            for k, v in self.slow_weights.items()
        }
        fast_state_dict["slow_weights"] = slow_state
        return fast_state_dict

    def load_state_dict(self, state_dict):
        slow_state_dict = {k: v for k, v in state_dict.items() if k != "slow_weights"}
        self.optimizer.load_state_dict(slow_state_dict)
        self.slow_weights = state_dict.get("slow_weights", self.slow_weights)


# ==================== 四分支集成模型 ====================


class FourBranchModel(nn.Module):
    """
    四分支集成深度学习模型

    架构：
    - 4个独立的特征提取分支 (filter_layers)
    - 4个独立的深层网络 (layers)
    - 1个融合层 (logistic)

    每个分支结构：
    FC0: [n_factors → 256] + LeakyReLU + Dropout
    FC1: [256 → 128] + LeakyReLU + Dropout
    FC2: [128 → 64] + GELU
    FC3: [64 → 32] + GELU
    FC4: [32 → 1]
    """

    def __init__(
        self,
        n_factors: int,
        layer_size_list: list = None,
        dropout: bool = True,
        dropout_rate: float = 0.2,
    ):
        super().__init__()

        if layer_size_list is None:
            layer_size_list = [256, 128, 64, 32, 1]

        self.n_factors = n_factors
        self.dropout = dropout
        self.dropout_rate = dropout_rate

        # 创建4个独立分支
        self.filter_layers = nn.Sequential()
        self.filter_layers_1 = nn.Sequential()
        self.filter_layers_2 = nn.Sequential()
        self.filter_layers_3 = nn.Sequential()

        self.layers = nn.Sequential()
        self.layers_1 = nn.Sequential()
        self.layers_2 = nn.Sequential()
        self.layers_3 = nn.Sequential()

        # 构建网络层
        for layer_idx, (size_in, size_out) in enumerate(
            zip(layer_size_list[:-1], layer_size_list[1:])
        ):
            if layer_idx <= 0:
                # 第一层：输入层
                for filter_layer in [
                    self.filter_layers,
                    self.filter_layers_1,
                    self.filter_layers_2,
                    self.filter_layers_3,
                ]:
                    filter_layer.add_module(
                        f"FC0", nn.Linear(n_factors, layer_size_list[0])
                    )
                    filter_layer.add_module(f"LeakyRelu{layer_idx + 1}", nn.LeakyReLU())

                # 添加 Dropout
                if dropout:
                    for layer in [
                        self.layers,
                        self.layers_1,
                        self.layers_2,
                        self.layers_3,
                    ]:
                        layer.add_module(f"Dropout0", nn.Dropout(p=dropout_rate))

                # 第二层
                for filter_layer in [
                    self.filter_layers,
                    self.filter_layers_1,
                    self.filter_layers_2,
                    self.filter_layers_3,
                ]:
                    filter_layer.add_module(
                        f"FC{layer_idx + 1}", nn.Linear(size_in, size_out)
                    )

            elif layer_idx < len(layer_size_list) - 1:
                # 中间层
                for layer in [self.layers, self.layers_1, self.layers_2, self.layers_3]:
                    if layer_idx == 1:
                        layer.add_module(f"LeakyReLU{layer_idx + 1}", nn.LeakyReLU())
                    else:
                        layer.add_module(f"GELU{layer_idx + 1}", nn.GELU())

                    layer.add_module(f"FC{layer_idx + 1}", nn.Linear(size_in, size_out))

                    if dropout and layer_idx == 1:
                        layer.add_module(
                            f"Dropout{layer_idx + 1}", nn.Dropout(p=dropout_rate)
                        )

        # 融合层：4个输出 → 1个预测值
        self.logistic = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())

        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(
                    m.weight, mode="fan_in", nonlinearity="relu"
                )
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入数据，shape (batch, n_factors * 4, n_vars)
               已经包含原始特征 + 3个噪声特征

        Returns:
            predictions: shape (batch, n_vars)
        """
        # 拆分4个特征流
        # x shape: (batch, n_factors * 4, n_vars)
        n_vars = x.size(2)
        quarter = x.size(1) // 4

        clean_feature = x[:, :quarter, :]  # 原始特征
        noisy_feature = x[:, quarter : 2 * quarter, :]  # 噪声特征1
        noisy_feature_1 = x[:, 2 * quarter : 3 * quarter, :]  # 噪声特征2
        noisy_feature_2 = x[:, 3 * quarter :, :]  # 噪声特征3

        # 转置: (batch, n_factors, n_vars) → (batch, n_vars, n_factors)
        clean_feature = clean_feature.transpose(1, 2)
        noisy_feature = noisy_feature.transpose(1, 2)
        noisy_feature_1 = noisy_feature_1.transpose(1, 2)
        noisy_feature_2 = noisy_feature_2.transpose(1, 2)

        # 通过 filter_layers
        clean_out = self.filter_layers(clean_feature)
        noisy_out = self.filter_layers_1(noisy_feature)
        noisy_out_1 = self.filter_layers_2(noisy_feature_1)
        noisy_out_2 = self.filter_layers_3(noisy_feature_2)

        # 通过 layers
        NN_output_clean = self.layers(clean_out)  # (batch, n_vars, 1)
        NN_output_noisy = self.layers_1(noisy_out)
        NN_output_noisy_1 = self.layers_2(noisy_out_1)
        NN_output_noisy_2 = self.layers_3(noisy_out_2)

        # 拼接4个输出
        combined = torch.cat(
            [NN_output_clean, NN_output_noisy, NN_output_noisy_1, NN_output_noisy_2],
            dim=2,
        )  # (batch, n_vars, 4)

        # 融合
        NN_output = self.logistic(combined)  # (batch, n_vars, 1)
        NN_output = NN_output.squeeze(-1)  # (batch, n_vars)

        return NN_output


# ==================== 损失函数：WPCC ====================


def wpcc_loss(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    加权Pearson相关系数损失（WPCC）

    按预测值排序，给头部股票更高权重（指数衰减）
    目标：最大化加权相关系数 = 最小化负相关系数

    Args:
        preds: 预测值，shape (batch_size, n_vars) 或 (n_vars,)
        y: 真实值，shape (batch_size, n_vars) 或 (n_vars,)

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
        pred = preds[i].unsqueeze(1)  # (n_vars, 1)
        target = y[i].unsqueeze(1)  # (n_vars, 1)

        # 按预测值排序
        _, argsort = torch.sort(pred, descending=True, dim=0)
        argsort = argsort.squeeze()

        # 构建指数衰减权重
        n = pred.shape[0]
        weight = torch.zeros(pred.shape, device=pred.device)
        weight_new = torch.tensor(
            [0.5 ** ((i - 1) / (n - 1)) for i in range(1, n + 1)], device=pred.device
        ).unsqueeze(dim=1)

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


# ==================== 数据集类（支持噪声增强）====================


class FactorDatasetWithNoise(Dataset):
    """
    截面因子数据集（支持噪声增强）

    训练阶段：原始特征 + 3个不同噪声版本
    验证/测试阶段：只用原始特征（重复4次保持维度一致）
    """

    def __init__(
        self,
        factor_data: np.ndarray,
        returns: np.ndarray,
        stage: str = "train",
        noise_strength: float = 0.2,
    ):
        """
        Args:
            factor_data: shape (T, F, N)
            returns: shape (T, N)
            stage: 'train' / 'val' / 'test'
            noise_strength: 噪声强度
        """
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)
        self.stage = stage
        self.noise_strength = noise_strength

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        factors = self.factor_data[idx]  # (F, N)
        returns = self.returns[idx]  # (N,)

        if self.stage == "train":
            # 训练阶段：添加3个不同噪声
            noise_1 = torch.randn_like(factors) * self.noise_strength
            noise_2 = torch.randn_like(factors) * self.noise_strength
            noise_3 = torch.randn_like(factors) * self.noise_strength

            factors_combined = torch.cat(
                [
                    factors,
                    factors + noise_1,
                    factors + noise_2,
                    factors + noise_3,
                ],
                dim=0,
            )  # (F * 4, N)
        else:
            # 验证/测试阶段：重复4次（不加噪声）
            factors_combined = torch.cat([factors] * 4, dim=0)

        return factors_combined, returns


# ==================== 训练函数 ====================


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    lr: float = 0.001,
    weight_decay: float = 5e-3,
    device: str = "cuda",
    patience: int = 10,
    use_lookahead: bool = True,
    lookahead_k: int = 5,
    lookahead_alpha: float = 0.5,
) -> dict:
    """训练四分支模型"""
    model = model.to(device)

    # 基础优化器
    base_optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    # 可选：Lookahead优化器
    if use_lookahead:
        optimizer = Lookahead(base_optimizer, k=lookahead_k, alpha=lookahead_alpha)
        logger.info(f"使用 Lookahead 优化器 (k={lookahead_k}, alpha={lookahead_alpha})")
    else:
        optimizer = base_optimizer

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

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}")
        for batch_factors, batch_returns in pbar:
            batch_factors = batch_factors.to(device)
            batch_returns = batch_returns.to(device)

            predictions = model(batch_factors)
            loss = wpcc_loss(predictions, batch_returns)

            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_losses.append(loss.item())
            pbar.set_postfix({"loss": loss.item()})

        avg_train_loss = np.mean(train_losses)

        # 验证阶段
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch_factors, batch_returns in val_loader:
                batch_factors = batch_factors.to(device)
                batch_returns = batch_returns.to(device)

                predictions = model(batch_factors)
                loss = wpcc_loss(predictions, batch_returns)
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
            torch.save(model.state_dict(), "best_fourbranch_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # 加载最佳模型
    model.load_state_dict(torch.load("best_fourbranch_model.pth"))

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

    # 创建数据集（test阶段，不加噪声）
    dataset = FactorDatasetWithNoise(
        factor_data, np.zeros((len(factor_data), factor_data.shape[2])), stage="test"
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_predictions = []

    with torch.no_grad():
        for batch_factors, _ in loader:
            batch_factors = batch_factors.to(device)
            predictions = model(batch_factors)
            all_predictions.append(predictions.cpu().numpy())

    return np.concatenate(all_predictions, axis=0)


# ==================== 评估函数（与 mlp_cs 相同）====================


def calculate_factor_metrics(
    predictions: np.ndarray,
    actual_returns: np.ndarray,
    timestamps: pd.DatetimeIndex,
    n_top: int = 20,
    n_bottom: int = 20,
) -> dict:
    """计算因子指标（IC、多空收益等）"""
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

        # 计算 IC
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


# ==================== 实验运行函数 ====================


def run_fourbranch_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    layer_size_list: list = None,
    dropout: bool = True,
    dropout_rate: float = 0.2,
    noise_strength: float = 0.2,
    batch_size: int = 64,
    n_epochs: int = 100,
    lr: float = 0.001,
    weight_decay: float = 5e-3,
    use_lookahead: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
) -> dict:
    """
    运行完整的四分支模型实验

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        layer_size_list: 网络层大小列表
        dropout: 是否使用dropout
        dropout_rate: dropout率
        noise_strength: 噪声强度
        batch_size: 批次大小
        n_epochs: 训练轮数
        lr: 学习率
        weight_decay: 权重衰减
        use_lookahead: 是否使用Lookahead优化器
        device: 设备
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据

    Returns:
        实验结果字典
    """
    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "fourbranch_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info("开始四分支集成深度学习实验")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(
        f"网络结构: {layer_size_list if layer_size_list else [256, 128, 64, 32, 1]}"
    )
    logger.info(f"Dropout: {dropout} (rate={dropout_rate})")
    logger.info(f"噪声强度: {noise_strength}")
    logger.info(f"Lookahead: {use_lookahead}")
    logger.info(f"设备: {device}")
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

    # 5. 创建数据加载器（支持噪声增强）
    train_dataset = FactorDatasetWithNoise(
        train_factors, train_returns, stage="train", noise_strength=noise_strength
    )
    val_dataset = FactorDatasetWithNoise(
        val_factors, val_returns, stage="val", noise_strength=noise_strength
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 6. 创建模型
    n_factors_count = factor_data.shape[1]
    model = FourBranchModel(
        n_factors=n_factors_count,
        layer_size_list=layer_size_list,
        dropout=dropout,
        dropout_rate=dropout_rate,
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
        weight_decay=weight_decay,
        device=device,
        patience=10,
        use_lookahead=use_lookahead,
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
        axes[0, 0].set_ylabel("Loss (WPCC)")
        axes[0, 0].set_title("Training History (Four-Branch Model)")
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
    ========== 四分支集成深度学习模型测试 ==========

    核心特点：
    1. 四分支集成：原始 + 3个噪声特征
    2. WPCC损失：加权Pearson相关系数
    3. Lookahead优化器：快慢权重结合
    4. 噪声增强：提升鲁棒性

    与基线模型对比：
    - MLP: 11个参数，线性模型
    - Four-Branch: ~200K参数，深度集成

    预期：
    - IC更高：捕获复杂非线性关系
    - Sharpe更好：多分支集成降低过拟合
    - 鲁棒性更强：噪声训练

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
    test_factors = factor_df["expression"].tolist()[:20]

    print("\n" + "=" * 60)
    print("开始训练四分支集成深度学习模型...")
    print("=" * 60)
    print(f"标的数量: {len(test_symbols)}")
    print(f"因子数量: {len(test_factors)}")
    print(f"时间范围: {config.start_month} - {config.end_month}")
    print("=" * 60 + "\n")

    results = run_fourbranch_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency="30m",
        ret_frequency=config.ret_frequency,
        layer_size_list=[256, 128, 64, 32, 1],
        dropout=True,
        dropout_rate=0.2,
        noise_strength=0.2,
        batch_size=64,
        n_epochs=50,
        lr=0.001,
        weight_decay=5e-3,
        use_lookahead=True,
    )

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print(f"IC: {results['ic']:.4f} (±{results['ic_std']:.4f})")
    print(f"RankIC: {results['rankic']:.4f} (±{results['rankic_std']:.4f})")
    print(f"Sharpe: {results['sharpe_ratio']:.4f}")
    print(f"Annual Return: {results['annual_return']:.4f}")
    print(f"Max Drawdown: {results['max_drawdown']:.4f}")
    print("=" * 60 + "\n")
