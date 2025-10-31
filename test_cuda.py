#!/usr/bin/env python3
"""
测试 CUDA 是否可用，并使用简单的 MLP 进行训练测试
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import time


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


class SimpleMLP(nn.Module):
    """简单的多层感知器模型"""

    def __init__(self, input_dim=100, hidden_dims=[512, 256, 128], output_dim=10):
        super(SimpleMLP, self).__init__()

        layers = []
        prev_dim = input_dim

        # 隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def generate_dummy_data(n_samples=10000, input_dim=100, output_dim=10):
    """生成用于测试的虚拟数据"""
    print("\n" + "=" * 80)
    print("生成训练数据")
    print("=" * 80)

    # 生成随机输入数据
    X = torch.randn(n_samples, input_dim)

    # 生成随机标签（分类任务）
    y = torch.randint(0, output_dim, (n_samples,))

    print(f"训练数据形状: {X.shape}")
    print(f"标签形状: {y.shape}")

    return X, y


def train_model(model, train_loader, device, num_epochs=10):
    """训练模型"""
    print("\n" + "=" * 80)
    print("开始训练")
    print("=" * 80)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()

    total_start_time = time.time()

    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # 将数据移到设备上
            inputs, targets = inputs.to(device), targets.to(device)

            # 前向传播
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            # 统计
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        epoch_time = time.time() - epoch_start_time
        avg_loss = epoch_loss / len(train_loader)
        accuracy = 100.0 * correct / total

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Loss: {avg_loss:.4f} | "
            f"Acc: {accuracy:.2f}% | "
            f"Time: {epoch_time:.2f}s"
        )

    total_time = time.time() - total_start_time
    print(f"\n总训练时间: {total_time:.2f}s")
    print(f"平均每个 epoch 时间: {total_time/num_epochs:.2f}s")

    return model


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
    print(f"\n使用设备: {device}")

    # 生成数据
    X, y = generate_dummy_data(n_samples=10000, input_dim=100, output_dim=10)

    # 创建数据加载器
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)

    # 创建模型
    print("\n" + "=" * 80)
    print("创建 MLP 模型")
    print("=" * 80)
    model = SimpleMLP(input_dim=100, hidden_dims=[512, 256, 128], output_dim=10)
    model = model.to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"\n模型结构:\n{model}")

    # 训练模型
    model = train_model(model, train_loader, device, num_epochs=10)

    # 速度基准测试
    benchmark_speed(device)

    # 显示最终显存使用情况
    if cuda_available:
        print("\n" + "=" * 80)
        print("训练后显存使用情况")
        print("=" * 80)
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            reserved = torch.cuda.memory_reserved(i) / (1024**3)
            print(f"GPU {i} - 已分配: {allocated:.2f} GB | 已保留: {reserved:.2f} GB")

    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
