"""
MLP 截面因子预测模型（PyTorch Lightning 版本）

相比原生PyTorch版本的优势：
1. 代码更简洁：减少50%+的重复代码
2. 自动化训练：自动处理训练循环、验证、早停、模型保存
3. 更好的日志：自动记录到TensorBoard
4. 易于扩展：多GPU、混合精度只需改一个参数
5. 可复现性：seed_everything一行搞定

核心改进：
- SimpleMLP 继承 LightningModule 而不是 nn.Module
- 训练循环完全由 Trainer 自动处理
- 使用 Callbacks 实现早停、模型保存等功能
- 自动日志记录和可视化

数据流（与原版相同）：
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

# PyTorch Lightning imports
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.util.model_dataloader_cs import prepare_cs_model_data
from util.evaluate import CrossSectionEvaluator

logger = logging.getLogger(__name__)


# ==================== Lightning 模型类 ====================


class LitMLPCS(pl.LightningModule):
    """
    MLP 截面因子预测模型（Lightning 版本）

    继承 LightningModule 后，只需定义：
    1. __init__: 模型结构
    2. forward: 前向传播
    3. training_step: 训练步骤（单个batch）
    4. validation_step: 验证步骤（单个batch）
    5. configure_optimizers: 优化器配置

    其他（训练循环、早停、日志等）全部自动处理！
    """

    def __init__(
        self,
        n_factors: int = 10,
        hidden_dim: int = None,  # None 表示无隐藏层
        n_layers: int = 1,  # 隐藏层的层数
        dropout: float = 0.0,
        lr: float = 0.001,
        loss_func: str = "mse",
    ):
        """
        初始化 Lightning MLP 模型

        Args:
            n_factors: 因子数量（输入维度）
            hidden_dim: 隐藏层维度（None=无隐藏层，直接线性）
            n_layers: 隐藏层的层数
            dropout: Dropout 概率
            lr: 学习率
            loss_func: 损失函数类型 ("mse", "ic_loss", "wpcc_loss")
        """
        super().__init__()

        # 保存超参数（自动记录到TensorBoard）
        self.save_hyperparameters()

        self.n_factors = n_factors
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lr = lr
        self.loss_func = loss_func

        # 构建模型
        if hidden_dim is None:
            # 最简单：直接线性映射
            self.model = nn.Linear(n_factors, 1)
        else:
            # 多层 MLP
            layers = []

            # 第一层：n_factors → hidden_dim
            layers.append(nn.Linear(n_factors, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            # 中间层：hidden_dim → hidden_dim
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
            x: shape (batch_size, n_factors, n_vars)

        Returns:
            predictions: shape (batch_size, n_vars)
        """
        # 输入: (batch, n_factors, n_vars)
        # 转置: (batch, n_vars, n_factors)
        x = x.transpose(1, 2)

        # 通过模型: (batch, n_vars, n_factors) -> (batch, n_vars, 1)
        predictions = self.model(x)

        # 压缩: (batch, n_vars, 1) -> (batch, n_vars)
        predictions = predictions.squeeze(-1)

        return predictions

    def _compute_loss(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """计算损失"""
        if self.loss_func == "ic_loss":
            return self._ic_loss(predictions, targets)
        elif self.loss_func == "wpcc_loss":
            return self._wpcc_loss(predictions, targets)
        else:  # mse
            return nn.functional.mse_loss(predictions, targets)

    def _ic_loss(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """负IC损失（直接优化截面相关性）"""
        batch_size = predictions.shape[0]
        ic_values = []

        for i in range(batch_size):
            pred = predictions[i]
            tgt = targets[i]

            pred_mean = torch.mean(pred)
            tgt_mean = torch.mean(tgt)

            pred_centered = pred - pred_mean
            tgt_centered = tgt - tgt_mean

            covariance = torch.mean(pred_centered * tgt_centered)
            pred_std = torch.sqrt(torch.mean(pred_centered**2) + 1e-8)
            tgt_std = torch.sqrt(torch.mean(tgt_centered**2) + 1e-8)

            ic = covariance / (pred_std * tgt_std + 1e-8)
            ic_values.append(ic)

        return -torch.mean(torch.stack(ic_values))

    def _wpcc_loss(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """加权Pearson相关系数损失（多空策略：头尾高权重）"""
        if predictions.dim() == 1:
            predictions = predictions.unsqueeze(0)
            targets = targets.unsqueeze(0)

        losses = []
        for i in range(predictions.size(0)):
            pred = predictions[i].unsqueeze(1)
            target = targets[i].unsqueeze(1)

            # 按预测值排序
            _, argsort = torch.sort(pred, descending=True, dim=0)
            argsort = argsort.squeeze()

            # U型权重：两端高，中间低
            n = pred.shape[0]
            weight = torch.zeros(pred.shape, device=pred.device)
            positions = torch.linspace(0, 1, n, device=pred.device)
            weight_values = (2 * torch.abs(positions - 0.5)) ** 2
            weight_values = 0.1 + 0.9 * weight_values
            weight_new = weight_values.unsqueeze(1)
            weight[argsort, :] = weight_new

            # 加权协方差
            wcov = (pred * target * weight).sum(dim=0) / weight.sum(dim=0) - (
                (pred * weight).sum(dim=0) / weight.sum(dim=0)
            ) * ((target * weight).sum(dim=0) / weight.sum(dim=0))

            # 加权标准差
            pred_std = torch.sqrt(
                ((pred - pred.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
            )
            y_std = torch.sqrt(
                ((target - target.mean(dim=0)) ** 2 * weight).sum(dim=0)
                / weight.sum(dim=0)
            )

            # 加权相关系数
            wpcc = wcov / (pred_std * y_std + 1e-8)
            losses.append(-wpcc.mean())

        return torch.stack(losses).mean()

    def training_step(self, batch, batch_idx):
        """
        训练步骤（Lightning 自动调用）

        只需返回loss，其他（backward、optimizer step等）自动处理
        """
        factors, returns = batch
        predictions = self(factors)
        loss = self._compute_loss(predictions, returns)

        # 自动记录到TensorBoard
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        """验证步骤（Lightning 自动调用）"""
        factors, returns = batch
        predictions = self(factors)
        loss = self._compute_loss(predictions, returns)

        # 自动记录（用于早停）
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def configure_optimizers(self):
        """配置优化器"""
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def predict_step(self, batch, batch_idx):
        """预测步骤"""
        factors, _ = batch
        return self(factors)


# ==================== 数据集类（与原版相同）====================


class FactorDataset(Dataset):
    """截面因子数据集"""

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        return self.factor_data[idx], self.returns[idx]


# ==================== 实验运行函数 ====================


def run_mlp_lightning_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    hidden_dim: int = None,
    n_layers: int = 1,
    batch_size: int = 64,
    n_epochs: int = 100,
    patience: int = 10,
    lr: float = 0.001,
    device: str = "auto",  # Lightning 自动选择
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
    dropout: float = 0.1,
    seg_num: int = 10,
    fee_rate: float = 0.0,
    loss_func: str = "mse",
    seed: int = 42,
) -> dict:
    """
    运行 MLP Lightning 实验

    相比原版的优势：
    1. 自动处理训练循环、早停、模型保存
    2. 自动记录到TensorBoard
    3. 代码更简洁（减少约100行）
    4. 易于扩展（多GPU、混合精度等）

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        hidden_dim: 隐藏层维度（None=无隐藏层）
        n_layers: 隐藏层的层数
        batch_size: 批次大小
        n_epochs: 训练轮数
        patience: 早停耐心值
        lr: 学习率
        device: 设备（auto=自动选择，或指定"cuda"/"cpu"）
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据
        dropout: Dropout概率
        seg_num: 分组数量
        fee_rate: 手续费率
        loss_func: 损失函数类型
        seed: 随机种子

    Returns:
        实验结果字典
    """
    # ==================== Lightning 自动设置随机种子 ====================
    # 一行搞定！替代原来的10多行代码
    pl.seed_everything(seed, workers=True)
    logger.info(f"随机种子已设置为: {seed}")
    # ================================================================

    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "mlp_cs_lightning")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 MLP Lightning 截面因子预测实验")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    if hidden_dim:
        logger.info(f"隐藏层维度: {hidden_dim}")
        logger.info(f"隐藏层层数: {n_layers}")
        logger.info(f"Dropout: {dropout}")
    else:
        logger.info(f"模型结构: 无隐藏层（纯线性）")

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

    factor_data = data["factor_data"]
    close_df = data["close_df"]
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

    # # 3. 数据预处理（与原版相同）
    # logger.info("对因子进行截面quantile去极值...")
    # q_low = np.nanquantile(factor_data, 0.005, axis=2, keepdims=True)
    # q_high = np.nanquantile(factor_data, 0.995, axis=2, keepdims=True)
    # factor_data = np.clip(factor_data, q_low, q_high)

    logger.info("对收益率进行截面标准化...")
    returns_mean = np.nanmean(returns_array, axis=1, keepdims=True)
    returns_std = np.nanstd(returns_array, axis=1, keepdims=True)
    returns_std = np.where(returns_std < 1e-8, 1.0, returns_std)
    returns_normalized = (returns_array - returns_mean) / returns_std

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
    test_returns_raw = returns_array[val_end:]
    test_timestamps = timestamps[val_end:]

    logger.info(
        f"数据拆分: 训练集={train_factors.shape[0]}, "
        f"验证集={val_factors.shape[0]}, "
        f"测试集={test_factors.shape[0]}"
    )

    # 5. 创建数据加载器
    train_dataset = FactorDataset(train_factors, train_returns)
    val_dataset = FactorDataset(val_factors, val_returns)
    test_dataset = FactorDataset(test_factors, test_returns)

    # 判断是否使用GPU（用于pin_memory优化）
    use_gpu = device != "cpu" and (device == "auto" or "cuda" in str(device))
    if device == "auto":
        use_gpu = torch.cuda.is_available()

    # 注意：
    # 1. num_workers=4: 使用4个进程并行加载数据，加速训练（不影响训练结果）
    # 2. persistent_workers=True: 保持worker进程，多epoch训练时减少启动开销
    # 3. pin_memory: GPU训练时加速CPU→GPU数据传输
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,  # 训练集需要打乱（由主进程控制，不影响结果一致性）
        num_workers=2,  # 多进程并行加载，提升训练速度
        persistent_workers=True,  # 多epoch训练时保持worker进程
        pin_memory=use_gpu,  # GPU训练时加速数据传输
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # 验证集不需要打乱
        num_workers=2,
        persistent_workers=True,
        pin_memory=use_gpu,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 测试集不需要打乱
    )

    # 6. 创建模型
    n_factors_count = factor_data.shape[1]
    model = LitMLPCS(
        n_factors=n_factors_count,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
        lr=lr,
        loss_func=loss_func,
    )

    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 7. 配置 Callbacks（早停、模型保存等）
    callbacks = [
        # 早停：验证损失不再下降时停止
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            mode="min",
            verbose=True,
        ),
        # 模型保存：自动保存最佳模型
        ModelCheckpoint(
            dirpath=output_dir,
            filename="best_model",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            verbose=True,
        ),
    ]

    # 8. 配置日志记录（TensorBoard）
    tb_logger = TensorBoardLogger(
        save_dir=output_dir,
        name="lightning_logs",
    )

    # 9. 创建 Trainer（替代原来的手动训练循环）
    trainer = pl.Trainer(
        max_epochs=n_epochs,
        callbacks=callbacks,
        logger=tb_logger,
        accelerator="auto",  # 自动选择 GPU/CPU
        devices=1,
        deterministic=True,  # 保证可复现性
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # 10. 训练（一行搞定！）
    logger.info("开始训练...")
    trainer.fit(model, train_loader, val_loader)

    # 11. 加载最佳模型
    best_model_path = os.path.join(output_dir, "best_model.ckpt")
    model = LitMLPCS.load_from_checkpoint(
        best_model_path,
        n_factors=n_factors_count,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
        lr=lr,
        loss_func=loss_func,
    )
    model.eval()

    # 12. 测试集预测
    logger.info("在测试集上预测...")
    predictions = trainer.predict(model, test_loader)
    test_predictions = torch.cat(predictions).cpu().numpy()

    # 13. 评估（与原版相同）
    logger.info("计算评估指标...")
    evaluator = CrossSectionEvaluator(
        factor_values=test_predictions,
        returns=test_returns,
        timestamps=test_timestamps,
        returns_raw=test_returns_raw,
        ret_step=ret_step,
        seg_num=seg_num,
        fee_rate=fee_rate,
    )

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
        "evaluator": evaluator,
    }

    # 14. 保存结果
    results_to_save = {k: v for k, v in results.items() if k not in ["evaluator"]}
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_to_save, f, indent=2, default=str)

    # 保存预测
    pred_df = pd.DataFrame(test_predictions, index=test_timestamps, columns=symbols)
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"))

    # 保存IC序列
    ic_series.to_csv(os.path.join(output_dir, "ic_series.csv"))
    rankic_series.to_csv(os.path.join(output_dir, "rankic_series.csv"))
    long_short_series.to_csv(os.path.join(output_dir, "long_short_returns.csv"))

    logger.info(f"模型已保存到 {best_model_path}")

    # 15. 绘制综合分析图
    try:
        evaluator.plot_analysis(
            output_path=os.path.join(output_dir, "comprehensive_analysis.png"),
            title=f"MLP Lightning Model\nFactors: {len(factors)}, Symbols: {len(symbols)}",
            test_evaluator=None,
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )
        logger.info(f"综合分析图表已保存到 {output_dir}/comprehensive_analysis.png")
    except Exception as e:
        logger.warning(f"综合分析图绘制失败: {e}")

    # 16. 绘制训练曲线（从TensorBoard日志读取）
    try:
        import matplotlib.pyplot as plt

        # Lightning会自动保存训练历史，可以从日志中读取
        # 这里简化处理，直接绘制测试集结果
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # IC时间序列
        axes[0, 0].plot(ic_series.index, ic_series.values, alpha=0.7)
        axes[0, 0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 0].axhline(
            y=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
        )
        axes[0, 0].set_xlabel("Time")
        axes[0, 0].set_ylabel("IC")
        axes[0, 0].set_title("IC Time Series")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # RankIC时间序列
        axes[0, 1].plot(rankic_series.index, rankic_series.values, alpha=0.7)
        axes[0, 1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 1].axhline(
            y=results["rankic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['rankic']:.4f}",
        )
        axes[0, 1].set_xlabel("Time")
        axes[0, 1].set_ylabel("RankIC")
        axes[0, 1].set_title("RankIC Time Series")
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
    logger.info(f"TensorBoard日志: tensorboard --logdir {output_dir}/lightning_logs")
    logger.info("=" * 80)

    return results


if __name__ == "__main__":
    """
    ========== MLP Lightning 版本测试 ==========

    相比原生PyTorch版本的优势：
    1. 代码减少50%+：自动训练循环、早停、模型保存
    2. 自动日志：TensorBoard 自动记录所有指标
    3. 易于扩展：
       - 多GPU: trainer = pl.Trainer(devices=4, strategy='ddp')
       - 混合精度: trainer = pl.Trainer(precision=16)
       - TPU: trainer = pl.Trainer(accelerator='tpu')
    4. 更好的可复现性：pl.seed_everything()
    5. 自动最佳实践：梯度裁剪、学习率调度等

    使用方法：
    1. 运行训练: python mlp_cs_lightning.py
    2. 查看日志: tensorboard --logdir output/mlp_cs_lightning/lightning_logs

    ==========================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试参数
    test_symbols = config.cs_symbols_240501_full[:150]
    factor_df = pd.read_csv(config.saved_factors_cs)
    test_factors = factor_df["expression"].tolist()

    result = run_mlp_lightning_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency="30m",
        ret_frequency="30m",
        hidden_dim=32,
        n_layers=3,
        dropout=0.1,
        batch_size=1024,
        n_epochs=50,
        patience=5,
        lr=0.01,
        loss_func="ic_loss",
        seg_num=10,
        fee_rate=0.0002,
        output_dir=config.outputdir + "/model/mlp_cs_lightning/deep_mlp",
        seed=42,
    )

    print("\n" + "=" * 80)
    print("最终结果:")
    print(f"IC:              {result.get('ic', 0):>8.4f}")
    print(f"Sharpe:          {result.get('sharpe_ratio', 0):>8.2f}")
    print(f"Annual Return:   {result.get('annual_return', 0):>10.2%}")
    print(f"Max Drawdown:    {result.get('max_drawdown', 0):>10.2%}")
    print("=" * 80)
