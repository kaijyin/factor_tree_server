# PyTorch 训练模式 vs 评估模式完全指南

## 核心概念

```python
model.train()  # 设置为训练模式
model.eval()   # 设置为评估模式
```

**影响的层**：
1. ✅ Dropout 系列
2. ✅ BatchNorm 系列
3. ✅ LayerNorm（部分实现）
4. ✅ InstanceNorm
5. ✅ 其他特殊层（如 SpatialDropout）

**不影响的层**：
- ❌ Linear（全连接层）
- ❌ Conv2d（卷积层）
- ❌ ReLU（激活函数）
- ❌ MaxPool2d（池化层）
- ❌ 大部分常规层

---

## 1. Dropout 系列

### nn.Dropout

```python
dropout = nn.Dropout(p=0.5)

# 训练模式
dropout.train()
x = torch.ones(10)
y = dropout(x)
# 输出: [2., 0., 2., 0., 2., 2., 0., 2., 0., 2.]
#       ↑  随机50%被置零，其余×2

# 评估模式
dropout.eval()
y = dropout(x)
# 输出: [1., 1., 1., 1., 1., 1., 1., 1., 1., 1.]
#       ↑  不变，完全通过
```

**行为对比**:

| 模式      | 行为                                   | 输出           |
| --------- | -------------------------------------- | -------------- |
| `train()` | 随机丢弃 p% 的神经元，其余缩放 1/(1-p) | 随机，每次不同 |
| `eval()`  | 不丢弃，直接输出                       | 确定，每次相同 |

---

## 2. BatchNorm 系列

### nn.BatchNorm1d / nn.BatchNorm2d / nn.BatchNorm3d

**最重要的区别！**

```python
batch_norm = nn.BatchNorm1d(num_features=10)

# 训练模式
batch_norm.train()
# 行为：
# 1. 使用当前 batch 的统计量（均值和方差）
# 2. 更新 running_mean 和 running_var（移动平均）
# 3. 每个 batch 的统计量不同

# 评估模式
batch_norm.eval()
# 行为：
# 1. 使用训练时保存的 running_mean 和 running_var
# 2. 不更新 running 统计量
# 3. 输出确定，可复现
```

### 详细示例

```python
import torch
import torch.nn as nn

# 创建 BatchNorm 层
bn = nn.BatchNorm1d(3)

# 训练模式
bn.train()
x_train = torch.randn(10, 3)  # batch_size=10, features=3

print("训练模式:")
y1 = bn(x_train)
print(f"  输出均值: {y1.mean(dim=0)}")  # 接近 [0, 0, 0]
print(f"  输出方差: {y1.var(dim=0)}")   # 接近 [1, 1, 1]
print(f"  running_mean: {bn.running_mean}")
print(f"  running_var: {bn.running_var}")

# 评估模式
bn.eval()
x_test = torch.randn(5, 3)  # 不同的数据

print("\n评估模式:")
y2 = bn(x_test)
print(f"  输出均值: {y2.mean(dim=0)}")  # 不一定接近 [0, 0, 0]
print(f"  输出方差: {y2.var(dim=0)}")   # 不一定接近 [1, 1, 1]
print(f"  running_mean: {bn.running_mean}")  # 不变
print(f"  running_var: {bn.running_var}")    # 不变
```

### BatchNorm 数学原理

**训练时**：
```python
# 步骤1: 计算当前 batch 的统计量
mean_batch = x.mean(dim=0)  # 当前 batch 均值
var_batch = x.var(dim=0)    # 当前 batch 方差

# 步骤2: 标准化
x_norm = (x - mean_batch) / sqrt(var_batch + eps)

# 步骤3: 缩放和偏移（可学习参数）
y = gamma * x_norm + beta

# 步骤4: 更新 running 统计量（用于评估）
running_mean = momentum * running_mean + (1 - momentum) * mean_batch
running_var = momentum * running_var + (1 - momentum) * var_batch
```

**评估时**：
```python
# 使用训练时保存的 running 统计量
x_norm = (x - running_mean) / sqrt(running_var + eps)
y = gamma * x_norm + beta
# 不更新 running_mean 和 running_var
```

### 为什么这样设计？

```python
# 训练时：
# - 每个 batch 独立归一化
# - 避免内部协变量偏移
# - 加速收敛

# 评估时：
# - 使用全局统计量（所有训练数据的统计）
# - 单个样本也能归一化（不依赖 batch）
# - 输出可复现
```

---

## 3. LayerNorm

### nn.LayerNorm

**特点**：LayerNorm 在训练和评估时行为基本相同

```python
layer_norm = nn.LayerNorm(10)

# 训练模式
layer_norm.train()
x_train = torch.randn(32, 10)
y_train = layer_norm(x_train)
# 对每个样本的特征维度归一化

# 评估模式
layer_norm.eval()
x_test = torch.randn(32, 10)
y_test = layer_norm(x_test)
# 同样对每个样本的特征维度归一化
```

**区别**：
- LayerNorm 对每个样本独立归一化（不依赖 batch）
- 不需要 running statistics
- **训练和评估几乎无差异**（只影响 `training` 标志）

**BatchNorm vs LayerNorm**：

```python
# BatchNorm: 在 batch 维度归一化
batch_norm = nn.BatchNorm1d(features)
# 输入: (batch_size, features)
# 归一化: 对每个 feature，在 batch_size 维度计算均值和方差

# LayerNorm: 在 feature 维度归一化
layer_norm = nn.LayerNorm(features)
# 输入: (batch_size, features)
# 归一化: 对每个样本，在 features 维度计算均值和方差
```

---

## 4. 其他受影响的层

### nn.InstanceNorm

```python
instance_norm = nn.InstanceNorm2d(num_features)
# 类似 BatchNorm，但在每个样本的每个通道上独立归一化
# train() 和 eval() 有类似 BatchNorm 的区别
```

### nn.AlphaDropout

```python
alpha_dropout = nn.AlphaDropout(p=0.5)
# 用于 SELU 激活函数
# train(): 激活，eval(): 关闭
```

### nn.Dropout2d / nn.Dropout3d

```python
dropout2d = nn.Dropout2d(p=0.5)
# train(): 随机丢弃整个通道
# eval(): 不丢弃
```

---

## 5. 不受影响的层

### 常规层（训练和评估行为完全相同）

```python
# 线性层
linear = nn.Linear(10, 20)
linear.train()  # 无影响
linear.eval()   # 无影响

# 卷积层
conv = nn.Conv2d(3, 64, 3)
conv.train()  # 无影响
conv.eval()   # 无影响

# 激活函数
relu = nn.ReLU()
relu.train()  # 无影响
relu.eval()   # 无影响

# 池化层
maxpool = nn.MaxPool2d(2)
maxpool.train()  # 无影响
maxpool.eval()   # 无影响
```

---

## 6. 完整示例

### 示例1: 包含 Dropout 和 BatchNorm 的模型

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.bn1 = nn.BatchNorm1d(20)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(20, 1)

    def forward(self, x):
        x = self.fc1(x)      # 不受 train/eval 影响
        x = self.bn1(x)      # 受影响！
        x = torch.relu(x)    # 不受影响
        x = self.dropout(x)  # 受影响！
        x = self.fc2(x)      # 不受影响
        return x

model = MyModel()

# 训练时
model.train()
x_train = torch.randn(32, 10)
y_train = model(x_train)
# - BatchNorm: 使用当前 batch 统计量
# - Dropout: 随机丢弃 50% 神经元

# 评估时
model.eval()
x_test = torch.randn(32, 10)
y_test = model(x_test)
# - BatchNorm: 使用 running 统计量
# - Dropout: 不丢弃

# 结果
print(f"训练输出: {y_train[:3]}")  # 每次不同
print(f"评估输出: {y_test[:3]}")   # 确定性
```

### 示例2: 验证 BatchNorm 的行为

```python
import torch
import torch.nn as nn

# 创建模型
model = nn.Sequential(
    nn.Linear(10, 10),
    nn.BatchNorm1d(10),
)

# 模拟训练
model.train()
for i in range(100):
    x = torch.randn(32, 10)
    y = model(x)
    # running_mean 和 running_var 会累积

print("训练后的 running statistics:")
print("  running_mean:", model[1].running_mean[:5])
print("  running_var:", model[1].running_var[:5])

# 切换到评估模式
model.eval()

# 同一个输入
x_test = torch.randn(1, 10)

# 多次前向传播
y1 = model(x_test)
y2 = model(x_test)
y3 = model(x_test)

print("\n评估模式（同一输入）:")
print("  输出1:", y1[0, :5])
print("  输出2:", y2[0, :5])
print("  输出3:", y3[0, :5])
print("  是否相同:", torch.allclose(y1, y2) and torch.allclose(y2, y3))
```

---

## 7. 常见错误和陷阱

### ❌ 错误1: 验证时忘记 eval()

```python
# 错误
for epoch in range(epochs):
    # 训练
    model.train()
    train_loss = train()

    # 验证（忘记切换模式）
    val_loss = 0
    for batch in val_loader:
        output = model(batch)  # ❌ 还是 train 模式！
        val_loss += criterion(output, target).item()

    # 结果：
    # - Dropout 还在工作，验证结果有随机性
    # - BatchNorm 还在更新 running stats，会被验证数据污染

# 正确
for epoch in range(epochs):
    model.train()
    train_loss = train()

    model.eval()  # ✅ 切换模式
    with torch.no_grad():
        val_loss = validate()
```

### ❌ 错误2: 预测时忘记 eval()

```python
# 错误
model.load_state_dict(torch.load('model.pth'))
predictions = model(test_data)  # ❌ 默认是 train 模式

# 结果：
# - 每次预测结果不同（Dropout 随机性）
# - BatchNorm 可能行为异常

# 正确
model.load_state_dict(torch.load('model.pth'))
model.eval()  # ✅
with torch.no_grad():
    predictions = model(test_data)
```

### ❌ 错误3: BatchSize=1 时 BatchNorm 的问题

```python
# 训练时 batch_size=32，一切正常
model.train()
x = torch.randn(32, 10)
y = model(x)  # 正常

# 预测时 batch_size=1
model.eval()
x = torch.randn(1, 10)
y = model(x)  # 仍然正常（使用 running stats）

# 但如果在 train 模式下 batch_size=1
model.train()
x = torch.randn(1, 10)
y = model(x)  # ⚠️ 警告！单样本的方差为 0
```

**解决方案**：
```python
# 方案1: 评估时使用 eval()（推荐）
model.eval()

# 方案2: 使用 LayerNorm 代替 BatchNorm
# LayerNorm 不受 batch size 影响

# 方案3: 设置 BatchNorm 的 track_running_stats=False
bn = nn.BatchNorm1d(10, track_running_stats=False)
```

---

## 8. 实战建议

### 标准训练循环

```python
def train_epoch(model, train_loader, optimizer, criterion, device):
    """训练一个 epoch"""
    model.train()  # ← 设置训练模式

    total_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        # 前向传播
        output = model(batch_x)
        loss = criterion(output, batch_y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()  # ← 设置评估模式

    total_loss = 0
    with torch.no_grad():  # ← 不计算梯度
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            output = model(batch_x)
            loss = criterion(output, batch_y)

            total_loss += loss.item()

    return total_loss / len(val_loader)


# 使用
for epoch in range(n_epochs):
    train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
    val_loss = validate(model, val_loader, criterion, device)

    print(f"Epoch {epoch}: Train={train_loss:.4f}, Val={val_loss:.4f}")
```

### 预测/推理

```python
def predict(model, data, device):
    """预测"""
    model.eval()  # ← 必须！

    with torch.no_grad():  # ← 必须！
        data = data.to(device)
        predictions = model(data)

    return predictions


# 加载模型并预测
model.load_state_dict(torch.load('best_model.pth'))
model.to(device)
model.eval()  # ← 切换到评估模式

predictions = predict(model, test_data, device)
```

---

## 9. 总结对比表

### 主要受影响的层

| 层类型           | `train()` 模式                        | `eval()` 模式              | 主要区别         |
| ---------------- | ------------------------------------- | -------------------------- | ---------------- |
| **Dropout**      | 随机丢弃 p%                           | 不丢弃                     | 输出随机 vs 确定 |
| **BatchNorm**    | 使用 batch 统计量，更新 running stats | 使用 running stats，不更新 | 统计量来源       |
| **LayerNorm**    | 对每个样本归一化                      | 对每个样本归一化           | 几乎无差异       |
| **InstanceNorm** | 使用实例统计量                        | 使用 running stats         | 类似 BatchNorm   |

### 不受影响的层

| 层类型          | 说明               |
| --------------- | ------------------ |
| Linear          | 权重矩阵乘法，不变 |
| Conv2d/3d       | 卷积运算，不变     |
| ReLU/GELU/Tanh  | 激活函数，不变     |
| MaxPool/AvgPool | 池化操作，不变     |
| Embedding       | 查表操作，不变     |

---

## 10. 检查清单

在部署模型前，确保：

- [ ] ✅ 训练循环中使用 `model.train()`
- [ ] ✅ 验证/测试时使用 `model.eval()`
- [ ] ✅ 推理时使用 `model.eval()` + `torch.no_grad()`
- [ ] ✅ 加载模型后立即调用 `model.eval()`
- [ ] ✅ 如果使用 BatchNorm，确保训练了足够长时间（running stats 稳定）
- [ ] ✅ 测试时输出是确定性的（多次运行结果相同）
- [ ] ✅ 验证集不影响模型参数（包括 running stats）

---

## 11. 实用技巧

### 检查模型是否在正确模式

```python
# 检查模型是否在训练模式
print(model.training)  # True = train, False = eval

# 检查特定层
print(model.dropout.training)
print(model.batch_norm.training)
```

### 冻结 BatchNorm

```python
# 有时希望 BatchNorm 不更新（微调时）
for module in model.modules():
    if isinstance(module, nn.BatchNorm1d):
        module.eval()  # 冻结 BatchNorm
# 其他层仍然可以训练
```

### 条件性 Dropout

```python
# 根据条件决定是否使用 Dropout
class ConditionalDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.dropout = nn.Dropout(p)
        self.use_dropout = True

    def forward(self, x):
        if self.use_dropout and self.training:
            return self.dropout(x)
        return x

# 使用
model.dropout.use_dropout = False  # 临时关闭
```

---

## 参考资源

- PyTorch 官方文档: https://pytorch.org/docs/stable/nn.html
- BatchNorm 论文: "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"
- Dropout 论文: "Dropout: A Simple Way to Prevent Neural Networks from Overfitting"

