"""
ResNet 截面因子预测模型

结构参考 `train_code/model.py` 中的残差 + MoE + 高阶线性组合设计，
并复用了 `mlp_cs.py` 的数据处理与实验管线，方便横向对比。
"""

import os
import sys
import logging
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import json

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.util.model_dataloader_upgrade import prepare_cs_model_data
from util.evaluate import CrossSectionEvaluator
from util.helper import get_symbols_listed_before_month_from_file

logger = logging.getLogger(__name__)


class BaseHOLinear(nn.Module):
    """
    来自 lightning 训练脚本的高阶线性组合层

    通过分块线性映射 + 多组合乘积，提升模型表达能力。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        nblock: int = 2,
        order: int = 2,
        set_order_weights=None,
        softmax_order_weights: bool = False,
    ):
        super().__init__()
        assert order <= nblock, "order should be <= nblock"

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nblock = nblock
        self.order = order
        self.softmax_order_weights = softmax_order_weights

        self.dim_split = [in_channels // nblock * i for i in range(nblock)] + [
            in_channels
        ]

        if set_order_weights is None:
            self.order_weights = nn.Parameter(
                torch.Tensor([0] + [1.0] + [0] * (order - 1))
            )
        else:
            self.register_buffer("order_weights", torch.Tensor(set_order_weights))

        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels))
        self.bias = nn.Parameter(torch.Tensor(out_channels)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.order == 1:
            return F.linear(x, self.weight, self.bias)

        ips = []
        for i in range(self.nblock):
            indices = torch.arange(
                self.dim_split[i],
                self.dim_split[i + 1],
                dtype=torch.long,
                device=x.device,
            )
            ips.append(
                F.linear(
                    torch.index_select(x, -1, indices),
                    torch.index_select(self.weight, -1, indices),
                )
            )

        order_weights = (
            F.softmax(self.order_weights, dim=0)
            if self.softmax_order_weights
            else self.order_weights
        )
        result = (
            torch.sum(torch.stack(ips), dim=0) * order_weights[1] + order_weights[0]
        )
        for cur_order in range(2, self.order + 1):
            for combination in itertools.combinations(ips, cur_order):
                ips_comb = torch.stack(combination)
                result += torch.prod(ips_comb, dim=0) * order_weights[cur_order]

        if self.bias is not None:
            result = result + self.bias
        return result


class ResidualBlock(nn.Module):
    """单层残差块（借鉴 train_code/model.py）"""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        out = out + residual
        out = self.relu(out)
        return out


class Expert(nn.Module):
    """MoE 专家网络"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class MoE(nn.Module):
    """简单门控混合专家"""

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, num_experts: int = 4
    ):
        super().__init__()
        self.experts = nn.ModuleList(
            [Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)]
        )
        self.gating_network = nn.Sequential(
            nn.Linear(input_dim, num_experts), nn.Softmax(dim=-1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_weights = self.gating_network(x)  # (batch, num_experts)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        output = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)
        return output


class ResNetCrossSection(nn.Module):
    """
    残差 + MoE + 高阶线性组合的截面预测模型。

    输入 shape: (batch, n_factors, n_vars)
    """

    def __init__(
        self,
        n_factors: int,
        layer_size_list=None,
        num_experts: int = 4,
        moe_hidden_dim: int = 64,
        dropout: float = 0.2,
        baseho_order: int = 2,
    ):
        super().__init__()

        if layer_size_list is None:
            layer_size_list = [512, 256, 128, 64, 32, 1]
        assert (
            len(layer_size_list) >= 4
        ), "layer_size_list 至少包含 [ResNet... , MoE输出, 最终输出]"

        self.input_layer = nn.Sequential(
            nn.Linear(n_factors, layer_size_list[0]),
            nn.ReLU(inplace=True),
        )

        res_dims = layer_size_list[:-2]
        res_layers = []
        for idx in range(len(res_dims) - 1):
            in_dim = res_dims[idx]
            next_dim = res_dims[idx + 1]
            res_layers.append(ResidualBlock(in_dim, dropout=dropout))
            res_layers.append(nn.Linear(in_dim, next_dim))
            res_layers.append(nn.BatchNorm1d(next_dim))
            res_layers.append(nn.ReLU(inplace=True))
        self.res_blocks = nn.Sequential(*res_layers)

        moe_input_dim = res_dims[-1]
        moe_output_dim = layer_size_list[-2]
        self.moe = MoE(
            input_dim=moe_input_dim,
            hidden_dim=moe_hidden_dim,
            output_dim=moe_output_dim,
            num_experts=num_experts,
        )

        self.output_layer = BaseHOLinear(
            in_channels=moe_output_dim,
            out_channels=layer_size_list[-1],
            order=baseho_order,
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / np.sqrt(fan_in)
                    nn.init.uniform_(m.bias, -bound, bound)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_factors, n_vars = x.shape
        x = x.transpose(1, 2).reshape(-1, n_factors)  # (batch * n_vars, n_factors)

        x = self.input_layer(x)
        x = self.res_blocks(x)
        x = self.moe(x)
        x = self.output_layer(x)

        x = x.view(batch_size, n_vars, -1).squeeze(-1)
        return x


class FactorDataset(Dataset):
    """与 mlp_cs 相同的截面因子数据集"""

    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        return self.factor_data[idx], self.returns[idx]


def wpcc_loss(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """复制自 mlp_cs，用于多空策略优化"""
    if preds.dim() == 1:
        preds = preds.unsqueeze(0)
        y = y.unsqueeze(0)

    losses = []
    for i in range(preds.size(0)):
        pred = preds[i].unsqueeze(1)
        target = y[i].unsqueeze(1)
        _, argsort = torch.sort(pred, descending=True, dim=0)
        argsort = argsort.squeeze()

        n = pred.shape[0]
        weight = torch.zeros(pred.shape, device=pred.device)
        positions = torch.linspace(0, 1, n, device=pred.device)
        weight_values = (2 * torch.abs(positions - 0.5)) ** 2
        weight_values = 0.1 + 0.9 * weight_values
        weight[argsort, :] = weight_values.unsqueeze(1)

        wcov = (pred * target * weight).sum(dim=0) / weight.sum(dim=0) - (
            (pred * weight).sum(dim=0) / weight.sum(dim=0)
        ) * ((target * weight).sum(dim=0) / weight.sum(dim=0))
        pred_std = torch.sqrt(
            ((pred - pred.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
        )
        y_std = torch.sqrt(
            ((target - target.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
        )

        wpcc = wcov / (pred_std * y_std + 1e-8)
        losses.append(-wpcc.mean())

    return torch.stack(losses).mean()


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
    """与 mlp_cs 保持一致，方便对比"""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def ic_loss_fn(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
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

    if loss_func == "ic_loss":
        logger.info("使用 IC 损失（截面相关性）")
        criterion = ic_loss_fn
    elif loss_func == "wpcc_loss":
        logger.info("使用 WPCC 损失（多空 U 型权重）")
        criterion = wpcc_loss
    else:
        logger.info("使用 MSE 损失")
        criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(n_epochs):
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
            f"[ResNet] Epoch {epoch+1}/{n_epochs} - "
            f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_resnet_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load("best_resnet_model.pth"))
    os.remove("best_resnet_model.pth")
    return history


def predict_returns(
    model: nn.Module,
    factor_data: np.ndarray,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """沿用 mlp_cs 的推理接口"""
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


def run_resnet_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    layer_size_list: list | None = None,
    num_experts: int = 4,
    moe_hidden_dim: int = 64,
    baseho_order: int = 2,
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
    train_size: float = 0.6,
    val_size: float = 0.1,
) -> dict:
    """复制 run_mlp_experiment 的流程，替换模型为 ResNetCrossSection"""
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

    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "resnet_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 ResNet 截面因子预测实验")
    logger.info(f"标的数量: {len(symbols)} 因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"设备: {device}")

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

    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    returns_df = close_df.shift(-ret_step) / close_df - 1
    returns_array = returns_df.values

    returns_mean = np.nanmean(returns_array, axis=1, keepdims=True)
    returns_std = np.nanstd(returns_array, axis=1, keepdims=True)
    returns_std = np.where(returns_std < 1e-8, 1.0, returns_std)
    returns_normalized = (returns_array - returns_mean) / returns_std
    returns_normalized = np.nan_to_num(returns_normalized, nan=0)

    logger.info("对因子进行截面标准化...")
    factor_mean = np.nanmean(factor_data, axis=2, keepdims=True)
    factor_std = np.nanstd(factor_data, axis=2, keepdims=True)
    factor_std = np.where(factor_std < 1e-8, 1.0, factor_std)
    factor_normalized = (factor_data - factor_mean) / factor_std
    factor_normalized = np.nan_to_num(factor_normalized, nan=0)

    T = len(factor_normalized)
    train_end = int(T * train_size)
    val_end = int(T * (train_size + val_size))

    train_factors = factor_normalized[:train_end]
    train_returns = returns_normalized[:train_end]
    val_factors = factor_normalized[train_end:val_end]
    val_returns = returns_normalized[train_end:val_end]
    test_factors = factor_normalized[val_end:]
    test_returns = returns_normalized[val_end:]
    test_returns_raw = returns_array[val_end:]
    test_timestamps = timestamps[val_end:]

    logger.info(
        f"数据拆分: train={train_factors.shape[0]}, "
        f"val={val_factors.shape[0]}, test={test_factors.shape[0]}"
    )

    train_dataset = FactorDataset(train_factors, train_returns)
    val_dataset = FactorDataset(val_factors, val_returns)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    n_factors_count = factor_data.shape[1]
    model = ResNetCrossSection(
        n_factors=n_factors_count,
        layer_size_list=layer_size_list,
        num_experts=num_experts,
        moe_hidden_dim=moe_hidden_dim,
        dropout=dropout,
        baseho_order=baseho_order,
    )

    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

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

    logger.info("在测试集上预测...")
    test_predictions = predict_returns(
        model=model,
        factor_data=test_factors,
        device=device,
        batch_size=1,
    )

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
        "evaluator": evaluator,
    }

    results_to_save = {
        k: v for k, v in results.items() if k not in ["train_history", "evaluator"]
    }
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_to_save, f, indent=2, default=str)

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(output_dir, "train_history.csv"), index=False)
    pred_df = pd.DataFrame(test_predictions, index=test_timestamps, columns=symbols)
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"))
    ic_series.to_csv(os.path.join(output_dir, "ic_series.csv"))
    rankic_series.to_csv(os.path.join(output_dir, "rankic_series.csv"))
    long_short_series.to_csv(os.path.join(output_dir, "long_short_returns.csv"))
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    logger.info(f"模型已保存到 {output_dir}/model.pth")

    try:
        evaluator.plot_analysis(
            output_path=os.path.join(output_dir, "comprehensive_analysis.png"),
            title=f"ResNet Model Prediction Analysis\nFactors: {len(factors)}, Symbols: {len(symbols)}",
            test_evaluator=None,
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )
        logger.info("综合分析图已输出")
    except Exception as e:
        logger.warning(f"综合分析图绘制失败: {e}")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes[0, 0].plot(history["train_loss"], label="Train Loss")
        axes[0, 0].plot(history["val_loss"], label="Val Loss")
        axes[0, 0].set_title("Training History")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(ic_series.index, ic_series.values, alpha=0.7)
        axes[0, 1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 1].axhline(
            y=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
        )
        axes[0, 1].set_title("IC Time Series")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        cumsum_returns = long_short_series.cumsum()
        axes[1, 0].plot(cumsum_returns.index, cumsum_returns.values)
        axes[1, 0].set_title("Long-Short Cumulative Returns")
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].hist(
            ic_series.dropna().values, bins=50, alpha=0.7, edgecolor="black"
        )
        axes[1, 1].axvline(
            x=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
        )
        axes[1, 1].set_title("IC Distribution")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training_analysis.png"), dpi=150)
        plt.close()
        logger.info("训练分析图已输出")
    except Exception as e:
        logger.warning(f"训练分析图绘制失败: {e}")

    logger.info("=" * 80)
    logger.info("ResNet 实验完成!")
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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    factor_df = pd.read_csv(config.saved_factors_cs_with_large)
    test_factors = factor_df["expression"].tolist()
    start_month = "202405"
    end_month = "202510"
    test_symbols = get_symbols_listed_before_month_from_file(
        config.binance_symbols_file_path, start_month, 0
    )
    test_symbols = test_symbols[:100]

    frequency = "30m"
    ret_frequency = "30m"
    force_recache = False
    parallel = True
    model_name = f"binance_top100_resnet_30m_202405_seg_10"
    seg_num = 10
    fee_rate = 0.0002

    seed = 42
    n_epochs = 50
    batch_size = 1024
    lr = 0.001
    patience = 5
    dropout = 0.2
    loss_func = "ic_loss"
    train_size = 0.7
    val_size = 0.1

    layer_size_list = [128, 64, 32, 1]
    num_experts = 2
    moe_hidden_dim = 64
    baseho_order = 2

    result = run_resnet_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        batch_size=batch_size,
        n_epochs=n_epochs,
        patience=patience,
        lr=lr,
        loss_func=loss_func,
        seg_num=seg_num,
        fee_rate=fee_rate,
        output_dir=config.outputdir + f"/model/resnet_cs/{model_name}",
        seed=seed,
        parallel=parallel,
        force_recache=force_recache,
        dropout=dropout,
        train_size=train_size,
        val_size=val_size,
    )

    print(
        f"{result.get('ic', 0):>8.4f} "
        f"{result.get('rankic', 0):>8.4f} "
        f"{result.get('sharpe_ratio', 0):>8.2f} "
        f"{result.get('annual_return', 0):>10.2%} "
        f"{result.get('max_drawdown', 0):>10.2%}"
    )
