# Dropout 机制详解

## 核心问题回答

### ❓ Dropout 只在训练时使用吗？

**答：是的！**

- **训练模式** (`model.train()`): Dropout **激活**，随机丢弃神经元
- **评估模式** (`model.eval()`): Dropout **关闭**，保留所有神经元

### ❓ 被 dropout 的节点在反向传播时会更新参数吗？

**答：不会！**

- 被 dropout 的节点输出为 0
- 梯度也为 0
- **参数不更新**（因为梯度×学习率 = 0×lr = 0）

---

## 详细机制

### 1. Dropout 的数学原理

```python
# 训练时（假设 dropout=0.5，即 50% 的神经元被丢弃）
def dropout_train(x, p=0.5):
    """
    x: 输入
    p: dropout 概率
    """
    # 生成随机 mask（0 或 1）
    mask = (torch.rand_like(x) > p).float()

    # 应用 mask 并缩放
    # 为什么缩放？为了保持期望值不变
    # E[output] = E[x] * (1-p) / (1-p) = E[x]
    output = x * mask / (1 - p)

    return output, mask

# 评估时
def dropout_eval(x, p=0.5):
    """评估时不做任何操作"""
    return x  # 直接返回，不丢弃

# 示例
x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

# 训练时
output_train, mask = dropout_train(x, p=0.5)
# 假设 mask = [1, 0, 1, 0, 1]
# output_train = [1.0/0.5, 0, 3.0/0.5, 0, 5.0/0.5]
#              = [2.0, 0, 6.0, 0, 10.0]

# 评估时
output_eval = dropout_eval(x, p=0.5)
# output_eval = [1.0, 2.0, 3.0, 4.0, 5.0]  # 不变
```

### 2. 反向传播中的 Dropout

**关键理解**：梯度也会被 mask

```python
# 前向传播
x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
dropout = nn.Dropout(p=0.5)

# 假设 mask = [1, 0, 1, 0]
y = dropout(x)  # [2.0, 0, 6.0, 0] (缩放后)
loss = y.sum()  # 2.0 + 0 + 6.0 + 0 = 8.0

# 反向传播
loss.backward()

# 梯度
print(x.grad)  # [2.0, 0, 2.0, 0]
#                  ↑   ↑   ↑   ↑
#               有梯度 无  有  无

# 解释：
# 被 dropout 的位置（mask=0）：
# - 输出为 0
# - 对 loss 没有贡献
# - 梯度为 0
# - 参数不更新
```

### 3. 完整示例

```python
import torch
import torch.nn as nn

# 创建一个简单的线性层
layer = nn.Linear(4, 2)

# 保存初始参数
initial_weight = layer.weight.clone()
initial_bias = layer.bias.clone()

# 输入
x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

# 训练模式
layer.train()
dropout = nn.Dropout(p=0.5)

# 前向传播
x_dropped = dropout(x)
print("Dropout 后的输入:", x_dropped)
# 可能输出: tensor([[2., 0., 6., 0.]])  # 第2和第4个被丢弃

output = layer(x_dropped)
loss = output.sum()

# 反向传播
loss.backward()

# 查看梯度
print("\n梯度:")
print("weight.grad:", layer.weight.grad)
print("bias.grad:", layer.bias.grad)

# 观察：
# 对应被 dropout 位置的权重，梯度为 0（或很小）
```

---

## 为什么 Dropout 有效？

### 1. 集成学习效果

```python
# 每次训练，不同的神经元子集被激活
# 相当于训练多个不同的子网络

# Iteration 1: mask = [1, 0, 1, 0] → 子网络 A
# Iteration 2: mask = [0, 1, 0, 1] → 子网络 B
# Iteration 3: mask = [1, 1, 0, 0] → 子网络 C
# ...

# 测试时：使用完整网络 = 所有子网络的平均
```

### 2. 减少神经元共适应

```python
# 没有 Dropout：
# 神经元 A 可能过度依赖神经元 B
# A 和 B 形成"共适应"，不够鲁棒

# 有 Dropout：
# B 可能被丢弃，A 必须独立工作
# 强制每个神经元学习更鲁棒的特征
```

---

## PyTorch 中的 Dropout

### nn.Dropout 源码简化

```python
class Dropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.training:  # 训练模式
            # 生成 mask
            mask = torch.bernoulli(torch.full_like(x, 1 - self.p))
            # 应用并缩放
            return x * mask / (1 - self.p)
        else:  # 评估模式
            return x  # 不做任何操作
```

### 使用示例

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Dropout(0.5),  # 50% dropout
    nn.Linear(20, 1),
)

# 训练时
model.train()
x_train = torch.randn(32, 10)
y_train = model(x_train)  # Dropout 生效

# 评估时
model.eval()
x_test = torch.randn(32, 10)
y_test = model(x_test)  # Dropout 不生效

# 重要：必须显式切换模式！
```

---

## 常见错误

### ❌ 错误1：忘记切换模式

```python
# 错误：评估时忘记 model.eval()
model.train()  # 训练完成

# 直接预测（错误！Dropout 还在生效）
predictions = model(test_data)  # 结果会有随机性

# 正确做法
model.eval()  # 切换到评估模式
with torch.no_grad():
    predictions = model(test_data)  # 正确
```

### ❌ 错误2：验证集也用训练模式

```python
# 错误
for epoch in range(n_epochs):
    # 训练
    model.train()
    for batch in train_loader:
        ...

    # 验证（错误！还是训练模式）
    val_loss = 0
    for batch in val_loader:
        loss = criterion(model(batch), target)  # Dropout 还在生效
        val_loss += loss.item()

# 正确
for epoch in range(n_epochs):
    # 训练
    model.train()
    for batch in train_loader:
        ...

    # 验证
    model.eval()  # 切换模式
    with torch.no_grad():  # 不计算梯度
        val_loss = 0
        for batch in val_loader:
            loss = criterion(model(batch), target)
            val_loss += loss.item()
```

---

## Dropout 变体

### 1. Dropout (标准)

```python
nn.Dropout(p=0.5)
# 随机丢弃元素
# 用于: 全连接层
```

### 2. Dropout2d

```python
nn.Dropout2d(p=0.5)
# 随机丢弃整个通道
# 用于: 2D 卷积层 (batch, channels, height, width)

# 示例
x = torch.randn(32, 64, 28, 28)  # (batch, channels, H, W)
dropout = nn.Dropout2d(0.5)
y = dropout(x)  # 某些 channel 整体被置零
```

### 3. Dropout3d

```python
nn.Dropout3d(p=0.5)
# 随机丢弃整个3D特征图
# 用于: 3D 卷积层
```

### 4. AlphaDropout

```python
nn.AlphaDropout(p=0.5)
# 保持均值和方差不变
# 用于: SELU 激活函数
```

---

## Dropout 超参数选择

### 经验法则

```python
# 全连接层
nn.Dropout(p=0.5)  # 常用值：0.5

# 输入层
nn.Dropout(p=0.2)  # 通常更小：0.1-0.3

# 卷积层
nn.Dropout2d(p=0.3)  # 通常更小：0.2-0.4

# RNN/LSTM
nn.Dropout(p=0.3)  # 不要太大，0.2-0.4
```

### 如何选择 p？

```python
# 数据量大 → p 可以大（0.5-0.7）
# 数据量小 → p 应该小（0.1-0.3）

# 模型复杂 → p 可以大
# 模型简单 → p 应该小

# 已经过拟合 → 增大 p
# 欠拟合 → 减小 p 或不用 Dropout
```

---

## 实际测试

### 验证 Dropout 行为

```python
import torch
import torch.nn as nn

# 创建 Dropout 层
dropout = nn.Dropout(p=0.5)

# 固定随机种子（便于复现）
torch.manual_seed(42)

x = torch.ones(1, 10)  # 全1向量
print("原始输入:", x)

# 训练模式
dropout.train()
print("\n训练模式 (Dropout 生效):")
for i in range(3):
    y = dropout(x)
    print(f"  第{i+1}次:", y)
    # 每次结果不同（随机 mask）

# 评估模式
dropout.eval()
print("\n评估模式 (Dropout 不生效):")
for i in range(3):
    y = dropout(x)
    print(f"  第{i+1}次:", y)
    # 每次结果相同（无 dropout）
```

### 验证梯度

```python
import torch
import torch.nn as nn

# 设置随机种子
torch.manual_seed(42)

# 创建模型
model = nn.Sequential(
    nn.Linear(4, 4),
    nn.Dropout(0.5),
    nn.Linear(4, 1),
)

# 输入
x = torch.ones(1, 4, requires_grad=True)

# 训练模式
model.train()

# 前向传播
output = model(x)
loss = output.sum()

# 反向传播
loss.backward()

# 查看第一层的梯度
print("第一层权重梯度:")
print(model[0].weight.grad)
# 观察：某些行的梯度为 0（对应被 dropout 的输入）
```

---

## 总结

| 特性             | 训练时              | 评估时           |
| ---------------- | ------------------- | ---------------- |
| **Dropout 状态** | 激活                | 关闭             |
| **神经元**       | 随机丢弃 p%         | 保留 100%        |
| **输出缩放**     | 除以 (1-p)          | 不缩放           |
| **梯度**         | 被 dropout 的为 0   | N/A              |
| **参数更新**     | 被 dropout 的不更新 | N/A              |
| **结果**         | 每次不同（随机）    | 每次相同（确定） |

### 关键要点

1. ✅ **Dropout 只在训练时使用**
2. ✅ **被 dropout 的节点梯度为 0，参数不更新**
3. ✅ **评估时必须调用 `model.eval()`**
4. ✅ **Dropout = 隐式的集成学习**
5. ✅ **防止过拟合，提高泛化能力**

### 最佳实践

```python
# 训练循环
for epoch in range(n_epochs):
    # 训练
    model.train()  # ← 重要！
    for batch in train_loader:
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

    # 验证
    model.eval()  # ← 重要！
    with torch.no_grad():  # ← 重要！
        for batch in val_loader:
            output = model(batch)
            val_loss = criterion(output, target)
```

