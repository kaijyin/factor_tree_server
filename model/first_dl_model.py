#!/usr/bin/env python3
"""
测试 CUDA 是否可用，并使用两层感知机拟合 y = sin(x) + cos(x) + 高斯噪声
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import time
import numpy as np
import matplotlib.pyplot as plt
import copy


def check_cuda_info():
    """检查 CUDA 可用性和相关信息"""
    print("=" * 80)
    print("CUDA 可用性检查")
    print("=" * 80)

    # 检查 CUDA 是否可用
    cuda_available = torch.cuda.is_available()
    print(f"CUDA 是否可用: {cuda_available}")

    if cuda_available:
        # CUDA 版本
        print(f"CUDA 版本: {torch.version.cuda}")

        # cuDNN 版本
        print(f"cuDNN 版本: {torch.backends.cudnn.version()}")

        # GPU 设备数量
        device_count = torch.cuda.device_count()
        print(f"GPU 设备数量: {device_count}")

        # 每个 GPU 的详细信息
        for i in range(device_count):
            print(f"\n--- GPU {i} 信息 ---")
            print(f"设备名称: {torch.cuda.get_device_name(i)}")
            print(f"计算能力: {torch.cuda.get_device_capability(i)}")

            # 显存信息
            total_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f"总显存: {total_memory:.2f} GB")

            allocated_memory = torch.cuda.memory_allocated(i) / (1024**3)
            print(f"已分配显存: {allocated_memory:.2f} GB")

            reserved_memory = torch.cuda.memory_reserved(i) / (1024**3)
            print(f"已保留显存: {reserved_memory:.2f} GB")

        return True
    else:
        print("\n警告: CUDA 不可用，将使用 CPU 进行训练")
        return False


class MultiLayerMLP(nn.Module):
    """多层感知机模型 - 拟合 y = sin(x) + cos(x)"""

    def __init__(
        self,
        input_dim=1,
        hidden_dims=[64, 128, 64],
        output_dim=1,
        dropout=0.2,
    ):
        super(MultiLayerMLP, self).__init__()

        layers = []
        prev_dim = input_dim

        # 构建多个隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # 输出层（不使用 dropout）
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def generate_function_data(
    n_samples=10000,
    x_range=(-2 * np.pi, 2 * np.pi),
    noise_std=0.1,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
):
    """生成 y = sin(x) + cos(x) + 高斯噪声的数据，并分为训练集、验证集、测试集"""
    print("\n" + "=" * 80)
    print("Generating Dataset")
    print("=" * 80)

    # 生成均匀分布的输入 x
    x = np.random.uniform(x_range[0], x_range[1], (n_samples, 1))

    # 计算目标函数值 y = sin(x) + cos(x)
    y_clean = np.sin(x) + np.cos(x)

    # 添加高斯噪声
    noise = np.random.normal(0, noise_std, y_clean.shape)
    y = y_clean + noise

    # 随机打乱数据
    indices = np.random.permutation(n_samples)
    x_shuffled = x[indices]
    y_shuffled = y[indices]

    # 划分数据集
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    x_train = x_shuffled[:n_train]
    y_train = y_shuffled[:n_train]

    x_val = x_shuffled[n_train : n_train + n_val]
    y_val = y_shuffled[n_train : n_train + n_val]

    x_test = x_shuffled[n_train + n_val :]
    y_test = y_shuffled[n_train + n_val :]

    # 转换为 PyTorch 张量
    X_train = torch.FloatTensor(x_train)
    y_train = torch.FloatTensor(y_train)
    X_val = torch.FloatTensor(x_val)
    y_val = torch.FloatTensor(y_val)
    X_test = torch.FloatTensor(x_test)
    y_test = torch.FloatTensor(y_test)

    print(f"Input range: [{x_range[0]:.2f}, {x_range[1]:.2f}]")
    print(f"Noise std: {noise_std}")
    print(f"Function: y = sin(x) + cos(x) + N(0, {noise_std}²)")
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def train_model(model, train_loader, val_loader, device, num_epochs=100):
    """训练模型（回归任务），记录训练集和验证集loss"""
    print("\n" + "=" * 80)
    print("Training Model")
    print("=" * 80)

    criterion = nn.MSELoss()  # 回归任务使用均方误差损失
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    total_start_time = time.time()
    best_val_loss = float("inf")
    best_model_state = None
    best_epoch = 0

    # 记录训练历史
    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        epoch_start_time = time.time()

        # 训练阶段
        model.train()
        train_loss = 0.0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            outputs = outputs.squeeze()
            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)
            targets = targets.squeeze()
            if targets.dim() == 0:
                targets = targets.unsqueeze(0)

            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                outputs = outputs.squeeze()
                if outputs.dim() == 0:
                    outputs = outputs.unsqueeze(0)
                targets = targets.squeeze()
                if targets.dim() == 0:
                    targets = targets.unsqueeze(0)

                loss = criterion(outputs, targets)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        # 保存最佳模型（验证集loss最低时）
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            # 深拷贝模型状态字典，保存最佳模型
            best_model_state = copy.deepcopy(model.state_dict())

        epoch_time = time.time() - epoch_start_time

        # 每10个epoch打印一次，或者在前10个epoch每次都打印
        if (epoch + 1) % 10 == 0 or epoch < 10:
            print(
                f"Epoch [{epoch+1}/{num_epochs}] | "
                f"Train Loss: {avg_train_loss:.6f} | "
                f"Val Loss: {avg_val_loss:.6f} | "
                f"Time: {epoch_time:.2f}s"
            )

    total_time = time.time() - total_start_time
    print(f"\nTotal training time: {total_time:.2f}s")
    print(f"Average time per epoch: {total_time/num_epochs:.2f}s")
    print(f"Best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")

    # 加载最佳模型状态用于预测
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Loaded best model from epoch {best_epoch} for prediction")
    else:
        print("Warning: No best model state saved, using final model")

    return model, train_losses, val_losses


def visualize_results(
    model,
    device,
    test_loader,
    train_losses,
    val_losses,
    x_range=(-2 * np.pi, 2 * np.pi),
    n_test=1000,
):
    """可视化模型拟合效果和训练过程"""
    print("\n" + "=" * 80)
    print("Visualizing Results")
    print("=" * 80)

    # 计算测试集误差
    model.eval()
    criterion = nn.MSELoss()
    test_loss = 0.0
    test_inputs_list = []
    test_targets_list = []
    test_outputs_list = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            outputs = outputs.squeeze()
            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)
            targets = targets.squeeze()
            if targets.dim() == 0:
                targets = targets.unsqueeze(0)

            loss = criterion(outputs, targets)
            test_loss += loss.item()

            test_inputs_list.append(inputs.cpu().numpy())
            test_targets_list.append(targets.cpu().numpy())
            test_outputs_list.append(outputs.cpu().numpy())

    avg_test_loss = test_loss / len(test_loader)

    # 合并测试集数据用于绘图
    x_test_data = np.concatenate(test_inputs_list, axis=0)
    y_test_true = np.concatenate(test_targets_list, axis=0)
    y_test_pred = np.concatenate(test_outputs_list, axis=0)

    # 生成平滑的测试曲线用于可视化
    x_test_smooth = np.linspace(x_range[0], x_range[1], n_test).reshape(-1, 1)
    x_test_tensor = torch.FloatTensor(x_test_smooth).to(device)

    model.eval()
    with torch.no_grad():
        y_pred_smooth_tensor = model(x_test_tensor)
        y_pred_smooth = y_pred_smooth_tensor.cpu().numpy()

    y_true_smooth = np.sin(x_test_smooth) + np.cos(x_test_smooth)

    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 子图1: 函数拟合效果
    ax1.plot(
        x_test_smooth, y_true_smooth, "b-", label="True: sin(x) + cos(x)", linewidth=2
    )
    ax1.plot(x_test_smooth, y_pred_smooth, "r--", label="Model Prediction", linewidth=2)
    ax1.scatter(
        x_test_data,
        y_test_true,
        alpha=0.3,
        s=10,
        label="Test Data (with noise)",
        color="gray",
    )
    ax1.set_xlabel("x", fontsize=12)
    ax1.set_ylabel("y", fontsize=12)
    ax1.set_title("Function Fitting: y = sin(x) + cos(x)", fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 子图2: 训练和验证loss曲线
    epochs = range(1, len(train_losses) + 1)
    ax2.plot(epochs, train_losses, "b-", label="Train Loss", linewidth=2)
    ax2.plot(epochs, val_losses, "r-", label="Validation Loss", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Loss (MSE)", fontsize=12)
    ax2.set_title("Training and Validation Loss", fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图片
    plt.savefig("function_fitting_result.png", dpi=150, bbox_inches="tight")
    print("Results saved to: function_fitting_result.png")
    print(f"True value range: [{y_true_smooth.min():.3f}, {y_true_smooth.max():.3f}]")
    print(
        f"Predicted value range: [{y_pred_smooth.min():.3f}, {y_pred_smooth.max():.3f}]"
    )

    # 计算测试集上的误差
    test_mse = np.mean((y_test_true - y_test_pred) ** 2)
    test_mae = np.mean(np.abs(y_test_true - y_test_pred))
    print(f"\nTest set metrics:")
    print(f"  Test Loss (MSE): {avg_test_loss:.6f}")
    print(f"  Test MSE: {test_mse:.6f}")
    print(f"  Test MAE: {test_mae:.6f}")

    plt.close()  # 关闭图形以释放内存


def benchmark_speed(device):
    """基准测试：对比不同操作的速度"""
    print("\n" + "=" * 80)
    print("速度基准测试")
    print("=" * 80)

    size = 5000

    # 矩阵乘法测试
    print(f"\n矩阵乘法测试 ({size}x{size} @ {size}x{size}):")
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # 预热
    for _ in range(3):
        c = torch.matmul(a, b)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.time()
    for _ in range(10):
        c = torch.matmul(a, b)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = (time.time() - start_time) / 10
    print(f"平均时间: {elapsed_time*1000:.2f} ms")

    # 元素级操作测试
    print(f"\n元素级操作测试 ({size}x{size}):")
    x = torch.randn(size, size, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.time()
    for _ in range(100):
        y = torch.sin(x) * torch.cos(x) + torch.exp(x * 0.1)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = (time.time() - start_time) / 100
    print(f"平均时间: {elapsed_time*1000:.2f} ms")

    # CUDA 异步特性演示
    if device.type == "cuda":
        print("\n" + "=" * 80)
        print("CUDA 异步 vs 同步执行对比演示")
        print("=" * 80)

        size = 5000
        iterations = 100
        x = torch.randn(size, size, device=device)
        y = torch.randn(size, size, device=device)

        # 预热
        for _ in range(5):
            z = torch.matmul(x, y)
        torch.cuda.synchronize()

        # 测试 1: 异步执行（不调用 synchronize）
        print("\n【异步执行 - 不调用 synchronize】")
        print("说明: CUDA 操作是异步的，函数调用立即返回，实际计算在后台进行")

        start_time = time.time()
        for _ in range(iterations):
            z = torch.matmul(x, y)
            # 注意：这里没有 synchronize()
        async_time = time.time() - start_time

        # 现在才同步，确保计算完成
        torch.cuda.synchronize()
        total_time = time.time() - start_time

        print(f"计时循环结束时间: {async_time*1000:.2f} ms")
        print(f"实际总执行时间: {total_time*1000:.2f} ms")
        print(f"差异: {(total_time - async_time)*1000:.2f} ms")
        print("⚠️  注意: 异步计时只测量了操作提交的时间，而不是实际执行时间！")

        # 测试 2: 同步执行（每次迭代都调用 synchronize）
        print("\n【同步执行 - 每次迭代都调用 synchronize】")
        print("说明: 每次操作后都同步，确保计算完成后再继续")

        start_time = time.time()
        for _ in range(iterations):
            z = torch.matmul(x, y)
            torch.cuda.synchronize()  # 每次迭代都同步
        sync_time = time.time() - start_time

        print(f"总执行时间: {sync_time*1000:.2f} ms")
        print(f"平均每次迭代: {(sync_time/iterations)*1000:.2f} ms")
        print("✅ 这次计时是准确的，因为每次迭代都确保了计算完成")

        # 测试 3: 批量异步 + 最后同步（最佳实践）
        print("\n【批量异步 + 最后同步（推荐方式）】")
        print("说明: 批量提交操作，最后统一同步，既准确又高效")

        start_time = time.time()
        for _ in range(iterations):
            z = torch.matmul(x, y)
            # 批量操作，不每次同步
        torch.cuda.synchronize()  # 只在最后同步一次
        batch_sync_time = time.time() - start_time

        print(f"总执行时间: {batch_sync_time*1000:.2f} ms")
        print(f"平均每次迭代: {(batch_sync_time/iterations)*1000:.2f} ms")
        print("✅ 这是推荐的性能测试方式：批量操作 + 最后同步")

        # 对比总结
        print("\n" + "-" * 80)
        print("对比总结:")
        print(f"  异步计时（不准确）: {async_time*1000:.2f} ms")
        print(f"  每次同步（准确但慢）: {sync_time*1000:.2f} ms")
        print(f"  批量+最后同步（准确且快）: {batch_sync_time*1000:.2f} ms")
        print("-" * 80)


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("PyTorch CUDA 测试脚本")
    print("=" * 80)
    print(f"PyTorch 版本: {torch.__version__}")

    # 检查 CUDA
    cuda_available = check_cuda_info()

    # 设置设备
    device = torch.device("cuda:0" if cuda_available else "cpu")
    print(f"\nUsing device: {device}")

    # 生成数据: y = sin(x) + cos(x) + 高斯噪声，分为训练集、验证集、测试集
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = generate_function_data(
        n_samples=10000, x_range=(-2 * np.pi, 2 * np.pi), noise_std=0.1
    )

    # 创建数据加载器
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset, batch_size=128, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    # 创建多层感知机模型
    print("\n" + "=" * 80)
    print("Creating Multi-Layer MLP Model")
    print("=" * 80)
    model = MultiLayerMLP(
        input_dim=1,
        hidden_dims=[
            64,
            64,
        ],
        output_dim=1,
        dropout=0.1,
    )
    model = model.to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"\nModel structure:\n{model}")

    # 训练模型
    model, train_losses, val_losses = train_model(
        model, train_loader, val_loader, device, num_epochs=100
    )

    # 可视化结果
    visualize_results(
        model,
        device,
        test_loader,
        train_losses,
        val_losses,
        x_range=(-2 * np.pi, 2 * np.pi),
    )

    # 速度基准测试
    # benchmark_speed(device)
    print("\n" + "=" * 80)
    print("Test Completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
