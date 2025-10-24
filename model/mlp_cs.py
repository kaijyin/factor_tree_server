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
from model.util.model_dataloader_cs import prepare_cs_model_data
from util.evaluate import PortfolioMetrics

logger = logging.getLogger(__name__)


class SimpleMLP(nn.Module):
    """
    最简单的 MLP 模型

    架构：一个线性层 + 可选的隐藏层

    参数：
    - 无隐藏层：n_factors → 1  (最简单)
    - 有隐藏层：n_factors → hidden_dim → 1
    """

    def __init__(
        self,
        n_factors: int = 10,
        hidden_dim: int = None,  # None 表示无隐藏层
        dropout: float = 0.0,
    ):
        """
        初始化 MLP 模型

        Args:
            n_factors: 因子数量（输入维度）
            hidden_dim: 隐藏层维度（None=无隐藏层，直接线性）
            dropout: Dropout 概率
        """
        super().__init__()

        self.n_factors = n_factors
        self.hidden_dim = hidden_dim

        if hidden_dim is None:
            # 最简单：直接线性映射
            # 10 个因子 → 1 个预测值
            self.model = nn.Linear(n_factors, 1)
        else:
            # 两层 MLP
            # 10 个因子 → hidden_dim → 1 个预测值
            self.model = nn.Sequential(
                nn.Linear(n_factors, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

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


# ==================== 训练函数（与 iTransformer 相同）====================


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda",
    patience: int = 10,
) -> dict:
    """训练 MLP 模型"""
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


# ==================== 评估函数（与 iTransformer 相同）====================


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


# ==================== 实验运行函数（与 iTransformer 相同接口）====================


def run_mlp_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    hidden_dim: int = None,  # None=无隐藏层（最简单）
    batch_size: int = 64,
    n_epochs: int = 100,
    lr: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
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
        batch_size: 批次大小
        n_epochs: 训练轮数
        lr: 学习率
        device: 设备
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据

    Returns:
        实验结果字典
    """
    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "mlp_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info("开始 MLP 截面因子预测实验（基线模型）")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"隐藏层维度: {hidden_dim if hidden_dim else '无（纯线性）'}")
    logger.info(f"设备: {device}")
    logger.info("=" * 80)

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
    n_factors_count = factor_data.shape[1]
    model = SimpleMLP(
        n_factors=n_factors_count,
        hidden_dim=hidden_dim,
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
        axes[0, 0].set_title("Training History (MLP)")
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

    # 测试
    test_symbols = config.cs_symbols_240501_full[:50]

    factor_df = pd.read_csv(config.saved_factors_cs)
    test_factors = factor_df["expression"].tolist()[:20]

    print("\n" + "=" * 60)
    print("开始训练 MLP 基线模型...")
    print("=" * 60)
    print(f"标的数量: {len(test_symbols)}")
    print(f"因子数量: {len(test_factors)}")
    print(f"时间范围: {config.start_month} - {config.end_month}")
    print("=" * 60 + "\n")

    # 实验1: 纯线性（无隐藏层）
    print("\n【实验1: 纯线性模型】")
    results_linear = run_mlp_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency="30m",
        ret_frequency=config.ret_frequency,
        hidden_dim=None,  # 无隐藏层
        batch_size=64,
        n_epochs=50,
        lr=0.001,
    )

    # 实验2: 单隐藏层 MLP
    print("\n【实验2: 单隐藏层 MLP (hidden_dim=32)】")
    results_mlp = run_mlp_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency="30m",
        ret_frequency=config.ret_frequency,
        hidden_dim=32,  # 单隐藏层
        batch_size=64,
        n_epochs=50,
        lr=0.001,
    )

    # 对比结果
    print("\n" + "=" * 60)
    print("实验对比")
    print("=" * 60)
    print(f"{'模型':<20} {'IC':>8} {'Sharpe':>8} {'年化收益':>10} {'最大回撤':>10}")
    print("-" * 60)
    print(
        f"{'纯线性 (11参数)':<20} "
        f"{results_linear.get('ic', 0):>8.4f} "
        f"{results_linear.get('sharpe_ratio', 0):>8.2f} "
        f"{results_linear.get('annual_return', 0):>10.2%} "
        f"{results_linear.get('max_drawdown', 0):>10.2%}"
    )
    print(
        f"{'MLP (hidden=32)':<20} "
        f"{results_mlp.get('ic', 0):>8.4f} "
        f"{results_mlp.get('sharpe_ratio', 0):>8.2f} "
        f"{results_mlp.get('annual_return', 0):>10.2%} "
        f"{results_mlp.get('max_drawdown', 0):>10.2%}"
    )
    print("=" * 60)

    print("\n💡 提示：将这些结果与 iTransformer 对比，判断深度学习的必要性")
    print("=" * 60 + "\n")
