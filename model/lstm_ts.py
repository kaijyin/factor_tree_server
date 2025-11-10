"""
LSTM 时序因子预测模型

与截面LSTM（lstm_cs）的关键区别：
1. 针对单个标的进行时序预测
2. 因子进行时序标准化（滚动窗口zscore）而非截面标准化
3. 收益率不做标准化，使用原始值
4. 每个样本包含过去 seq_len 个时间点的因子信息

核心思想：
- 使用单个标的的历史因子序列预测未来收益
- LSTM 捕获因子的时序演化模式
- 通过滚动窗口对因子进行标准化，保持时序稳定性

数据流：
输入: (batch, seq_len, F) - batch个样本，每个样本包含seq_len个历史时刻，F个因子
     ↓ LSTM
     (batch, hidden_dim)
     ↓ FC
输出: (batch,) - 每个样本的预测收益率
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
import warnings

warnings.filterwarnings("ignore")

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from util.helper import filter_top_bottom_signals
from model.util.model_dataloader_upgrade import prepare_ts_model_data
from util.evaluate import PortfolioMetrics

logger = logging.getLogger(__name__)


# ==================== 时序标准化函数 ====================


def rolling_zscore_normalize(
    factor_data: np.ndarray,
    window: int = 1440 * 7,
    min_periods: int = None,
) -> np.ndarray:
    """
    对因子数据进行滚动窗口 zscore 标准化

    Args:
        factor_data: 因子数据，shape (T, F)
        window: 滚动窗口大小（默认一周，1440*7个30分钟周期）
        min_periods: 最小观测数，默认为 window

    Returns:
        normalized_data: 标准化后的因子数据，shape (T, F)
    """
    if min_periods is None:
        min_periods = window

    T, F = factor_data.shape
    normalized_data = np.zeros_like(factor_data)

    logger.info(f"开始滚动窗口标准化: window={window}, min_periods={min_periods}")

    # 对每个因子单独做滚动标准化
    for f in range(F):
        factor_series = pd.Series(factor_data[:, f])

        # 计算滚动均值和标准差
        rolling_mean = factor_series.rolling(
            window=window, min_periods=min_periods
        ).mean()
        rolling_std = factor_series.rolling(
            window=window, min_periods=min_periods
        ).std()

        # 避免除零
        rolling_std = rolling_std.fillna(1.0)
        rolling_std = np.where(rolling_std < 1e-8, 1.0, rolling_std)

        # zscore 标准化
        normalized = (factor_series - rolling_mean) / rolling_std
        normalized_data[:, f] = normalized.fillna(0).values

    logger.info(f"滚动窗口标准化完成")

    return normalized_data


# ==================== LSTM 模型 ====================


class SimpleLSTM(nn.Module):
    """
    简单的 LSTM 时序模型

    架构：LSTM + 全连接层
    - 使用LSTM学习因子的时序特征
    - 输出预测的收益率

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
               shape (batch_size, seq_len, n_factors)
               例如：(64, 10, 20)

        Returns:
            predictions: 预测的收益率
                        shape (batch_size,)
                        例如：(64,)
        """
        # 输入: (batch, seq_len, n_factors) = (64, 10, 20)
        batch_size, seq_len, n_factors = x.shape

        # LSTM forward
        # 输入: (batch, seq_len, n_factors)
        # 输出: (batch, seq_len, hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 取最后一个时间步的输出
        # (batch, hidden_dim)
        last_out = lstm_out[:, -1, :]

        # Dropout
        last_out = self.dropout(last_out)

        # 全连接层
        # 输入: (batch, hidden_dim)
        # 输出: (batch, 1)
        predictions = self.fc(last_out)

        # Squeeze to (batch,)
        predictions = predictions.squeeze(-1)

        return predictions


# ==================== 数据集类 ====================


class FactorTimeSeriesDataset(Dataset):
    """时序因子数据集 - 单标的版本"""

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray, seq_len: int):
        """
        Args:
            factor_data: shape (T, F) - 时间, 因子
            returns: shape (T,) - 时间
            seq_len: 时序长度
        """
        self.seq_len = seq_len
        self.n_samples = len(factor_data) - seq_len + 1

        # 创建时序样本
        self.samples = []
        self.targets = []

        for i in range(self.n_samples):
            # 提取时序窗口: (seq_len, F)
            seq_factors = factor_data[i : i + seq_len]

            # 目标是当前时刻的收益: scalar
            target = returns[i + seq_len - 1]

            self.samples.append(torch.FloatTensor(seq_factors))
            self.targets.append(torch.FloatTensor([target]))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.samples[idx], self.targets[idx]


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
                  "ic_loss" - 负IC损失（直接优化时序相关性）

    Returns:
        dict: 训练历史
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 定义时序IC损失函数
    def ic_loss_fn(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算负IC作为损失函数（时序版本）

        IC (Information Coefficient) = 预测值和真实值的Pearson相关系数
        我们希望最大化IC，所以返回负IC作为损失（最小化损失 = 最大化IC）

        Args:
            predictions: shape (batch_size,) - 模型预测值
            targets: shape (batch_size,) - 真实值

        Returns:
            loss: 负IC（标量）
        """
        # 计算均值
        pred_mean = torch.mean(predictions)
        tgt_mean = torch.mean(targets)

        # 计算协方差和标准差
        pred_centered = predictions - pred_mean
        tgt_centered = targets - tgt_mean

        covariance = torch.mean(pred_centered * tgt_centered)
        pred_std = torch.sqrt(torch.mean(pred_centered**2) + 1e-8)
        tgt_std = torch.sqrt(torch.mean(tgt_centered**2) + 1e-8)

        # 计算Pearson相关系数
        ic = covariance / (pred_std * tgt_std + 1e-8)

        # 返回负IC（因为要最小化损失）
        return -ic

    # 根据参数选择损失函数
    if loss_func == "ic_loss":
        logger.info("使用IC损失函数（直接优化时序相关性）")
        criterion = ic_loss_fn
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
            batch_returns = batch_returns.to(device).squeeze()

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
                batch_returns = batch_returns.to(device).squeeze()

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
            torch.save(model.state_dict(), "best_lstm_ts_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # 加载最佳模型
    model.load_state_dict(torch.load("best_lstm_ts_model.pth"))
    os.remove("best_lstm_ts_model.pth")

    return history


# ==================== 预测函数 ====================


def predict_returns(
    model: nn.Module,
    factor_data: np.ndarray,
    seq_len: int,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """
    使用训练好的模型预测收益率

    Args:
        model: 训练好的 LSTM 模型
        factor_data: 因子数据，shape (T, F)
        seq_len: 时序长度
        device: 设备
        batch_size: 批次大小

    Returns:
        predictions: 预测的收益率，shape (T - seq_len + 1,)
    """
    model = model.to(device)
    model.eval()

    # 创建时序样本
    T, F = factor_data.shape
    n_samples = T - seq_len + 1

    all_predictions = []

    with torch.no_grad():
        # 分批预测
        for i in range(0, n_samples, batch_size):
            end_idx = min(i + batch_size, n_samples)

            # 构建batch
            batch_samples = []
            for j in range(i, end_idx):
                seq_factors = factor_data[j : j + seq_len]
                batch_samples.append(seq_factors)

            batch_tensor = torch.FloatTensor(np.array(batch_samples)).to(device)
            predictions = model(batch_tensor)
            all_predictions.append(predictions.cpu().numpy())

    return np.concatenate(all_predictions, axis=0)


# ==================== 实验运行函数 ====================


def run_lstm_ts_experiment(
    symbol: str,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    seq_len: int = 10,
    rolling_window: int = 1440 * 7,
    hidden_dim: int = 64,
    n_layers: int = 2,
    dropout: float = 0.2,
    batch_size: int = 64,
    n_epochs: int = 100,
    patience: int = 10,
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
    fee_rate: float = 0.0,
    loss_func: str = "mse",
    seed: int = 42,
) -> dict:
    """
    运行完整的 LSTM 时序预测实验

    Args:
        symbol: 标的符号
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        seq_len: 时序长度（用多少个历史时刻）
        rolling_window: 滚动窗口大小（默认一周）
        hidden_dim: LSTM隐藏层维度
        n_layers: LSTM层数
        dropout: Dropout概率
        batch_size: 批次大小
        n_epochs: 训练轮数
        patience: 早停耐心值
        lr: 学习率
        device: 设备
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据
        fee_rate: 手续费率
        loss_func: 损失函数类型
                  "mse" - 均方误差损失（默认）
                  "ic_loss" - 负IC损失（直接优化时序相关性）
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
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"随机种子已设置为: {seed}")
    # ================================================================

    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "lstm_ts", symbol)
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 LSTM 时序因子预测实验")
    logger.info(f"标的: {symbol}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"时序长度: {seq_len}")
    logger.info(f"滚动窗口: {rolling_window}")
    logger.info(f"LSTM隐藏层维度: {hidden_dim}")
    logger.info(f"LSTM层数: {n_layers}")
    logger.info(f"设备: {device}")

    # 1. 加载数据
    logger.info("加载数据...")
    data = prepare_ts_model_data(
        symbol=symbol,
        factors=factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        parallel=parallel,
        force_recache=force_recache,
    )

    factor_data = data["factor_data"]  # (T, F)
    close_df = data["close_df"]  # (T,)
    timestamps = data["timestamps"]

    logger.info(f"数据形状: factor_data={factor_data.shape}, close_df={close_df.shape}")

    # 2. 计算收益率（不做标准化）
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    returns_series = close_df.shift(-ret_step) / close_df - 1
    returns_series = returns_series.fillna(0)
    returns_array = returns_series.values

    # 填充因子缺失值
    factor_data = np.nan_to_num(factor_data, nan=0)

    # 3. 对因子进行滚动窗口标准化
    logger.info("对因子进行滚动窗口标准化...")
    factor_normalized = rolling_zscore_normalize(
        factor_data=factor_data,
        window=rolling_window,
        min_periods=rolling_window,
    )

    # 对收益率也做滚动窗口标准化
    returns_normalized = rolling_zscore_normalize(
        factor_data=returns_array.reshape(-1, 1),
        window=rolling_window,
        min_periods=rolling_window,
    ).flatten()

    # 4. 数据拆分（考虑时序长度和标准化窗口）
    T = len(factor_normalized)
    train_start = rolling_window  # 从标准化窗口之后开始
    train_end = int(T * 0.7)
    val_end = int(T * 0.8)

    logger.info(
        f"数据拆分: 训练集={train_end - train_start}时间点, "
        f"验证集={val_end - train_end}时间点, "
        f"测试集={T - val_end}时间点"
    )

    # 5. 创建数据加载器（包含时序）
    train_dataset = FactorTimeSeriesDataset(
        factor_data=factor_normalized[train_start:train_end],
        returns=returns_normalized[train_start:train_end],
        seq_len=seq_len,
    )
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
    test_factor_data = factor_normalized[val_end - seq_len + 1 :]
    test_predictions = predict_returns(
        model=model,
        factor_data=test_factor_data,
        seq_len=seq_len,
        device=device,
        batch_size=batch_size,
    )

    # 对应的时间戳和收益率
    test_timestamps = timestamps[val_end:]
    test_returns = returns_normalized[val_end:]

    logger.info(f"测试集预测完成: {len(test_predictions)} 个样本")

    # 9. 评估预测结果 - 使用封装的回测函数
    logger.info("计算评估指标...")
    # 先直接用预测值和实际值计算ic和rankic
    from scipy.stats import spearmanr, pearsonr

    # 将预测值和实际收益标准对应起来（两者等长）
    ic = pearsonr(test_predictions, test_returns)[0]
    rankic = spearmanr(test_predictions, test_returns)[0]

    logger.info(f"直接 IC: {ic:.4f}, RankIC: {rankic:.4f}")

    # 对预测值进行标准化和平滑处理（类似lgbm_ts的处理）
    from util.helper import norm_signals, backtest_ts_signal

    # 将预测值转换为信号
    pred_series = pd.Series(test_predictions, index=test_timestamps, name=symbol)
    close_series = close_df.loc[test_timestamps]

    # 标准化预测信号
    signal_df = pd.DataFrame({symbol: pred_series})
    signal_normalized = norm_signals(
        signals=signal_df, window=rolling_window, norm_func="zscore"
    )
    sig_df = signal_normalized[symbol]

    # 可选：过滤头尾信号，没啥卵用
    # sig_df = filter_top_bottom_signals(
    #     signal_series=sig_df,
    #     window=rolling_window,
    #     top_ratio=0.001,
    #     bottom_ratio=0.001,
    # )
    signal_final = sig_df

    # 调用封装的回测函数
    backtest_result = backtest_ts_signal(
        signal=signal_final,
        close=close_series,
        ret_step=ret_step,
        factor_name=f"LSTM_TS_{symbol}",
        output_dir=output_dir,
        if_draw=True,
    )

    ic_metrics = backtest_result.get("ic_metrics", {})

    results = {
        "ic": ic_metrics.get("ic", 0.0),
        "rankic": ic_metrics.get("rankic", 0.0),
        "ic_std": ic_metrics.get("ic_std", 0.0),
        "rankic_std": ic_metrics.get("rankic_std", 0.0),
        "icir": ic_metrics.get("icir", 0.0),
        "rankicir": ic_metrics.get("rankicir", 0.0),
        "train_history": history,
    }

    # 保存结果
    results_to_save = {k: v for k, v in results.items() if k != "train_history"}
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_to_save, f, indent=2, default=str)

    # 保存训练历史
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(output_dir, "train_history.csv"), index=False)

    # 保存预测值和信号
    pred_df = pd.DataFrame(
        {
            "timestamp": test_timestamps,
            "raw_prediction": test_predictions,
            "normalized_signal": signal_final.values,
            "actual_return": test_returns,
        }
    )
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)

    # 保存模型
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    logger.info(f"模型已保存到 {output_dir}/model.pth")

    # 绘制训练曲线和模型诊断
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 训练损失
        axes[0, 0].plot(history["train_loss"], label="Train Loss")
        axes[0, 0].plot(history["val_loss"], label="Val Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training History")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 预测 vs 实际
        axes[0, 1].scatter(test_predictions, test_returns, alpha=0.5, s=1)
        axes[0, 1].plot(
            [test_returns.min(), test_returns.max()],
            [test_returns.min(), test_returns.max()],
            "r--",
            alpha=0.5,
        )
        axes[0, 1].set_xlabel("Predicted Return")
        axes[0, 1].set_ylabel("Actual Return")
        axes[0, 1].set_title(f"Prediction vs Actual (IC={results['ic']:.4f})")
        axes[0, 1].grid(True, alpha=0.3)

        # 预测分布
        axes[0, 2].hist(test_predictions, bins=50, alpha=0.7, edgecolor="black")
        axes[0, 2].axvline(
            x=test_predictions.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {test_predictions.mean():.6f}",
        )
        axes[0, 2].set_xlabel("Predicted Return")
        axes[0, 2].set_ylabel("Frequency")
        axes[0, 2].set_title("Prediction Distribution")
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3, axis="y")

        # 滚动IC（使用norm window长度）
        pred_series_full = pd.Series(test_predictions, index=test_timestamps)
        ret_series_full = pd.Series(test_returns, index=test_timestamps)

        # 计算滚动IC
        rolling_ic = pred_series_full.rolling(window=rolling_window).corr(
            ret_series_full
        )

        axes[1, 0].plot(rolling_ic.index, rolling_ic.values, alpha=0.7, linewidth=1)
        axes[1, 0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[1, 0].axhline(
            y=rolling_ic.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {rolling_ic.mean():.4f}",
        )
        axes[1, 0].set_xlabel("Time")
        axes[1, 0].set_ylabel("Rolling IC")
        axes[1, 0].set_title(f"Rolling IC (window={rolling_window})")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 累积IC
        cumulative_ic = rolling_ic.cumsum()

        axes[1, 1].plot(cumulative_ic.index, cumulative_ic.values, linewidth=1.5)
        axes[1, 1].set_xlabel("Time")
        axes[1, 1].set_ylabel("Cumulative IC")
        axes[1, 1].set_title(f"Cumulative IC (Final: {cumulative_ic.iloc[-1]:.4f})")
        axes[1, 1].grid(True, alpha=0.3)

        # IC分布（滚动IC的直方图）
        axes[1, 2].hist(
            rolling_ic.dropna().values, bins=50, alpha=0.7, edgecolor="black"
        )
        axes[1, 2].axvline(
            x=rolling_ic.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {rolling_ic.mean():.4f}",
        )
        axes[1, 2].set_xlabel("Rolling IC")
        axes[1, 2].set_ylabel("Frequency")
        axes[1, 2].set_title("Rolling IC Distribution")
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "model_diagnostic.png"), dpi=150)
        plt.close()
        logger.info(f"模型诊断图已保存到 {output_dir}/model_diagnostic.png")

        # 保存rolling IC数据
        rolling_ic.to_csv(os.path.join(output_dir, "rolling_ic.csv"))
        logger.info(f"滚动IC数据已保存到 {output_dir}/rolling_ic.csv")

    except Exception as e:
        logger.warning(f"模型诊断图绘制失败: {e}")

    logger.info("=" * 80)
    logger.info("实验完成!")
    logger.info(
        f"IC: {results['ic']:.4f} (±{results['ic_std']:.4f}), ICIR: {results['icir']:.4f}"
    )
    logger.info(
        f"RankIC: {results['rankic']:.4f} (±{results['rankic_std']:.4f}), RankICIR: {results['rankicir']:.4f}"
    )
    logger.info(f"结果已保存到: {output_dir}")
    logger.info(f"回测图表: pnl_curve, seg_return, pnl_pos_neg_curve 已保存")
    logger.info("=" * 80)

    return results


if __name__ == "__main__":
    """
    ========== LSTM 时序模型测试 ==========

    与 LightGBM 时序模型的区别：
    1. LSTM 可以学习更复杂的时序模式
    2. 每个样本包含 seq_len 个历史时刻的因子
    3. 适合捕捉长期依赖关系

    与截面 LSTM 的区别：
    1. 针对单个标的进行预测
    2. 使用滚动窗口对因子进行时序标准化
    3. 收益率不做标准化

    预期：
    - 如果因子的时序演化模式重要 → LSTM 应该好于 LightGBM
    - 如果主要是当前时刻的因子值重要 → LightGBM 可能更好

    ========================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试参数
    test_symbol = "1000SHIBUSDT"

    factor_df = pd.read_csv(config.saved_factors)
    test_factors = factor_df["expression"].tolist()

    start_month = config.start_month
    end_month = config.end_month
    frequency = "1m"
    ret_frequency = "30m"
    rolling_window = 1440 * 7  # 一周
    seq_len = 64
    hidden_dim = 64
    n_layers = 2
    dropout = 0.2
    batch_size = 4096
    n_epochs = 100
    patience = 10
    lr = 0.01
    seed = 42
    fee_rate = 0.0002
    loss_func = "ic_loss"  # 使用IC损失函数

    result = run_lstm_ts_experiment(
        symbol=test_symbol,
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        seq_len=seq_len,
        rolling_window=rolling_window,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
        batch_size=batch_size,
        n_epochs=n_epochs,
        patience=patience,
        lr=lr,
        fee_rate=fee_rate,
        loss_func=loss_func,
        output_dir=config.outputdir + "/model/lstm_ts/ic_loss",
        seed=seed,
    )

    print(
        f"{result.get('ic', 0):>8.4f} "
        f"{result.get('rankic', 0):>8.4f} "
        f"{result.get('icir', 0):>8.2f} "
        f"{result.get('rankicir', 0):>8.2f}"
    )
