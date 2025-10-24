# BatchNorm vs LayerNorm 详细对比

## 核心区别

### 一句话总结

- **BatchNorm**：对**整个 batch 的同一个特征**计算均值和方差，进行 zscore 标准化
- **LayerNorm**：对**单个样本的所有特征**计算均值和方差，进行 zscore 标准化

---

## 1. 直观理解

### 数据维度

假设我们有一个输入张量：
```python
X.shape = (batch_size, features)
X.shape = (4, 3)  # 4个样本，每个样本3个特征
```

可以想象成一个表格：
```
           特征0    特征1    特征2
样本0       1.0     2.0     3.0
样本1       4.0     5.0     6.0
样本2       7.0     8.0     9.0
样本3      10.0    11.0    12.0
```

### BatchNorm：竖着算（列）

```
           特征0    特征1    特征2
样本0       1.0     2.0     3.0
样本1       4.0     5.0     6.0   ↑
样本2       7.0     8.0     9.0   | 对每一列（特征）
样本3      10.0    11.0    12.0  | 计算均值和方差

mean = [5.5, 6.5, 7.5]  # 每个特征的均值
std  = [3.4, 3.4, 3.4]  # 每个特征的标准差
```

### LayerNorm：横着算（行）

```
           特征0    特征1    特征2
样本0       1.0     2.0     3.0   ← 对这一行计算均值和方差
样本1       4.0     5.0     6.0   ← 对这一行计算均值和方差
样本2       7.0     8.0     9.0   ← 对这一行计算均值和方差
样本3      10.0    11.0    12.0  ← 对这一行计算均值和方差

# 每个样本独立计算
样本0: mean=2.0, std=0.82
样本1: mean=5.0, std=0.82
样本2: mean=8.0, std=0.82
样本3: mean=11.0, std=0.82
```

---

## 2. 详细数值示例

### 示例数据

```python
import torch
import torch.nn as nn

# 创建示例数据：4个样本，3个特征
X = torch.tensor([
    [1.0, 2.0, 3.0],   # 样本0
    [4.0, 5.0, 6.0],   # 样本1
    [7.0, 8.0, 9.0],   # 样本2
    [10.0, 11.0, 12.0] # 样本3
])
print("输入 X:")
print(X)
print(f"shape: {X.shape}")  # (4, 3)
```

### BatchNorm 计算过程

```python
# ========== BatchNorm ==========
bn = nn.BatchNorm1d(3)  # 3个特征

# 步骤1: 计算每个特征在 batch 维度上的统计量
# 特征0: [1.0, 4.0, 7.0, 10.0]
mean_0 = (1 + 4 + 7 + 10) / 4 = 5.5
var_0 = ((1-5.5)² + (4-5.5)² + (7-5.5)² + (10-5.5)²) / 4 = 11.25
std_0 = sqrt(11.25) = 3.35

# 特征1: [2.0, 5.0, 8.0, 11.0]
mean_1 = (2 + 5 + 8 + 11) / 4 = 6.5
var_1 = 11.25
std_1 = 3.35

# 特征2: [3.0, 6.0, 9.0, 12.0]
mean_2 = (3 + 6 + 9 + 12) / 4 = 7.5
var_2 = 11.25
std_2 = 3.35

print("BatchNorm 统计量:")
print(f"  mean: [{mean_0}, {mean_1}, {mean_2}]")
print(f"  std:  [{std_0}, {std_1}, {std_2}]")

# 步骤2: 对每个特征独立标准化
# 样本0, 特征0: (1.0 - 5.5) / 3.35 = -1.34
# 样本0, 特征1: (2.0 - 6.5) / 3.35 = -1.34
# 样本0, 特征2: (3.0 - 7.5) / 3.35 = -1.34
# ... (其他样本类似)

Y_bn = torch.tensor([
    [-1.34, -1.34, -1.34],  # 样本0
    [-0.45, -0.45, -0.45],  # 样本1
    [ 0.45,  0.45,  0.45],  # 样本2
    [ 1.34,  1.34,  1.34]   # 样本3
])
print("\nBatchNorm 输出:")
print(Y_bn)
```

**关键观察**：
- ✅ 每一列（特征）的均值 ≈ 0，方差 ≈ 1
- ❌ 每一行（样本）的均值和方差不一定是 0 和 1

### LayerNorm 计算过程

```python
# ========== LayerNorm ==========
ln = nn.LayerNorm(3)  # 对3个特征做归一化

# 步骤1: 对每个样本独立计算统计量
# 样本0: [1.0, 2.0, 3.0]
mean_sample0 = (1 + 2 + 3) / 3 = 2.0
var_sample0 = ((1-2)² + (2-2)² + (3-2)²) / 3 = 0.67
std_sample0 = sqrt(0.67) = 0.82

# 样本1: [4.0, 5.0, 6.0]
mean_sample1 = 5.0
std_sample1 = 0.82

# 样本2: [7.0, 8.0, 9.0]
mean_sample2 = 8.0
std_sample2 = 0.82

# 样本3: [10.0, 11.0, 12.0]
mean_sample3 = 11.0
std_sample3 = 0.82

# 步骤2: 对每个样本独立标准化
# 样本0, 特征0: (1.0 - 2.0) / 0.82 = -1.22
# 样本0, 特征1: (2.0 - 2.0) / 0.82 =  0.00
# 样本0, 特征2: (3.0 - 2.0) / 0.82 =  1.22
# ... (其他样本类似)

Y_ln = torch.tensor([
    [-1.22,  0.00,  1.22],  # 样本0
    [-1.22,  0.00,  1.22],  # 样本1
    [-1.22,  0.00,  1.22],  # 样本2
    [-1.22,  0.00,  1.22]   # 样本3
])
print("\nLayerNorm 输出:")
print(Y_ln)
```

**关键观察**：
- ✅ 每一行（样本）的均值 ≈ 0，方差 ≈ 1
- ❌ 每一列（特征）的均值和方差不一定是 0 和 1

---

## 3. 实际代码验证

```python
import torch
import torch.nn as nn

# 创建数据
X = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
    [10.0, 11.0, 12.0]
])

print("="*80)
print("输入数据:")
print(X)
print(f"shape: {X.shape} (batch_size=4, features=3)")

# ========== BatchNorm ==========
print("\n" + "="*80)
print("BatchNorm (在 batch 维度标准化)")
print("="*80)

bn = nn.BatchNorm1d(3, affine=False)  # affine=False 表示不使用 gamma 和 beta
bn.eval()  # 评估模式，不更新 running stats
bn.running_mean = torch.tensor([5.5, 6.5, 7.5])
bn.running_var = torch.tensor([11.25, 11.25, 11.25])

Y_bn = bn(X)
print("\n输出:")
print(Y_bn)

print("\n按列（特征）验证:")
for i in range(3):
    col = Y_bn[:, i]
    print(f"  特征{i}: mean={col.mean():.6f}, std={col.std():.6f}")
    # 期望: mean ≈ 0, std ≈ 1

print("\n按行（样本）验证:")
for i in range(4):
    row = Y_bn[i, :]
    print(f"  样本{i}: mean={row.mean():.6f}, std={row.std():.6f}")
    # 不一定是 0 和 1

# ========== LayerNorm ==========
print("\n" + "="*80)
print("LayerNorm (在 feature 维度标准化)")
print("="*80)

ln = nn.LayerNorm(3, elementwise_affine=False)  # 不使用 gamma 和 beta

Y_ln = ln(X)
print("\n输出:")
print(Y_ln)

print("\n按列（特征）验证:")
for i in range(3):
    col = Y_ln[:, i]
    print(f"  特征{i}: mean={col.mean():.6f}, std={col.std():.6f}")
    # 不一定是 0 和 1

print("\n按行（样本）验证:")
for i in range(4):
    row = Y_ln[i, :]
    print(f"  样本{i}: mean={row.mean():.6f}, std={row.std():.6f}")
    # 期望: mean ≈ 0, std ≈ 1

print("\n" + "="*80)
```

---

## 4. 数学公式对比

### BatchNorm

```python
# 输入: X.shape = (N, C)  N=batch_size, C=num_features

# 步骤1: 计算每个特征的统计量（在 batch 维度）
for c in range(C):
    μ_c = mean(X[:, c])  # 第c个特征的均值
    σ²_c = var(X[:, c])   # 第c个特征的方差

# 步骤2: 标准化
for n in range(N):
    for c in range(C):
        X_norm[n, c] = (X[n, c] - μ_c) / sqrt(σ²_c + ε)

# 步骤3: 可学习的缩放和偏移（可选）
for c in range(C):
    Y[:, c] = γ_c * X_norm[:, c] + β_c
```

**关键**：
- μ_c 和 σ²_c 在 **batch 维度** 计算
- 同一个特征的所有样本共享同一个 μ 和 σ²

### LayerNorm

```python
# 输入: X.shape = (N, C)  N=batch_size, C=num_features

# 步骤1: 计算每个样本的统计量（在 feature 维度）
for n in range(N):
    μ_n = mean(X[n, :])  # 第n个样本的均值
    σ²_n = var(X[n, :])   # 第n个样本的方差

# 步骤2: 标准化
for n in range(N):
    for c in range(C):
        X_norm[n, c] = (X[n, c] - μ_n) / sqrt(σ²_n + ε)

# 步骤3: 可学习的缩放和偏移（可选）
for c in range(C):
    Y[:, c] = γ_c * X_norm[:, c] + β_c
```

**关键**：
- μ_n 和 σ²_n 在 **feature 维度** 计算
- 每个样本独立计算自己的 μ 和 σ²

---

## 5. 可视化对比

### BatchNorm 可视化

```
输入 X (4×3):
┌─────────────────────┐
│  1    2    3        │ 样本0
│  4    5    6        │ 样本1
│  7    8    9        │ 样本2
│ 10   11   12        │ 样本3
└─────────────────────┘
  ↓    ↓    ↓
  对每一列计算 mean & std

mean: [5.5, 6.5, 7.5]
std:  [3.4, 3.4, 3.4]

输出 Y_bn (4×3):
┌─────────────────────┐
│-1.34 -1.34 -1.34    │ 样本0
│-0.45 -0.45 -0.45    │ 样本1
│ 0.45  0.45  0.45    │ 样本2
│ 1.34  1.34  1.34    │ 样本3
└─────────────────────┘

验证：每一列的 mean=0, std=1
列0: [-1.34, -0.45, 0.45, 1.34] → mean=0 ✓
```

### LayerNorm 可视化

```
输入 X (4×3):
┌─────────────────────┐
│  1    2    3        │ 样本0 → mean=2.0, std=0.82
│  4    5    6        │ 样本1 → mean=5.0, std=0.82
│  7    8    9        │ 样本2 → mean=8.0, std=0.82
│ 10   11   12        │ 样本3 → mean=11.0, std=0.82
└─────────────────────┘
  ← ← ← 对每一行计算 mean & std

输出 Y_ln (4×3):
┌─────────────────────┐
│-1.22  0.00  1.22    │ 样本0: mean=0, std=1 ✓
│-1.22  0.00  1.22    │ 样本1: mean=0, std=1 ✓
│-1.22  0.00  1.22    │ 样本2: mean=0, std=1 ✓
│-1.22  0.00  1.22    │ 样本3: mean=0, std=1 ✓
└─────────────────────┘

验证：每一行的 mean=0, std=1
行0: [-1.22, 0.00, 1.22] → mean=0, std=1 ✓
```

---

## 6. 何时使用哪一个？

### BatchNorm 适用场景

**适合：**
- CNN（卷积神经网络）
- 大 batch size（如 32, 64, 128）
- 样本之间相互独立
- 希望特征的分布一致

**不适合：**
- 小 batch size（如 1, 2）：统计量不稳定
- RNN/Transformer：序列长度不同会有问题
- 在线预测（单样本）：需要依赖训练时的 running stats

**示例：图像分类**
```python
# CNN 用 BatchNorm
model = nn.Sequential(
    nn.Conv2d(3, 64, 3),
    nn.BatchNorm2d(64),  # ← BatchNorm
    nn.ReLU(),
    nn.Conv2d(64, 128, 3),
    nn.BatchNorm2d(128), # ← BatchNorm
    nn.ReLU(),
)
```

### LayerNorm 适用场景

**适合：**
- Transformer 模型
- RNN/LSTM
- 变长序列
- batch size 为 1 的情况
- 需要每个样本独立归一化

**不适合：**
- 特征数量很少（如 2-3 个）：统计量不稳定

**示例：Transformer**
```python
# Transformer 用 LayerNorm
class TransformerBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attention = MultiHeadAttention(d_model)
        self.ln1 = nn.LayerNorm(d_model)  # ← LayerNorm
        self.ffn = FeedForward(d_model)
        self.ln2 = nn.LayerNorm(d_model)  # ← LayerNorm

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
```

---

## 7. 对比总结表

| 特性                | BatchNorm                               | LayerNorm              |
| ------------------- | --------------------------------------- | ---------------------- |
| **计算维度**        | Batch 维度（竖着算）                    | Feature 维度（横着算） |
| **统计量共享**      | 同一特征的所有样本                      | 同一样本的所有特征     |
| **依赖 batch size** | 是（需要足够大）                        | 否（可以是 1）         |
| **train/eval 差异** | 大（使用 batch stats vs running stats） | 小（都是当前样本）     |
| **适用模型**        | CNN                                     | Transformer, RNN       |
| **可学习参数**      | γ, β (per feature)                      | γ, β (per feature)     |
| **running stats**   | 有（running_mean, running_var）         | 无                     |

### 财务因子预测场景

对于你的 **截面因子预测任务**：

```python
# 输入: (batch_size, n_factors, n_symbols)
# 如: (64, 10, 50)  64个时间点, 10个因子, 50个股票

# 如果使用 BatchNorm
# - 对每个因子的每个股票位置，在 64 个时间点上计算统计量
# - 适合：时间序列模型，希望同一个股票在不同时间的分布一致

# 如果使用 LayerNorm
# - 对每个时间点的每个因子，在 50 个股票上计算统计量
# - 适合：截面模型，希望同一时间的不同股票归一化
```

**建议**：
- **iTransformer（截面注意力）**：使用 LayerNorm
  - 每个时间点的股票截面独立归一化

- **时序模型（如 LSTM）**：使用 BatchNorm
  - 同一股票在不同时间的归一化

---

## 8. 常见误区

### ❌ 误区1: BatchNorm 是对整个 batch 做 zscore

```python
# 错误理解
X = [[1, 2, 3], [4, 5, 6]]
mean = mean(X)  # 所有元素的均值 = 3.5
std = std(X)    # 所有元素的标准差
Y = (X - mean) / std  # ❌ 错误！

# 正确理解
# BatchNorm 对每个特征独立计算
mean = [mean(X[:, 0]), mean(X[:, 1]), mean(X[:, 2])]
     = [2.5, 3.5, 4.5]  # 每个特征有自己的均值
```

### ❌ 误区2: LayerNorm 只能用于 NLP

```python
# LayerNorm 不限于 NLP
# 任何需要样本独立归一化的场景都可以用

# 例如：金融时间序列
# 每个时间点的多个股票进行归一化
ln = nn.LayerNorm(n_stocks)
```

### ❌ 误区3: BatchNorm 训练和测试没区别

```python
# BatchNorm 训练和测试差异很大！

# 训练时：使用当前 batch 的统计量
bn.train()
y = bn(x)  # 使用 x 的 mean 和 var

# 测试时：使用 running statistics
bn.eval()
y = bn(x)  # 使用训练时累积的 running_mean 和 running_var
```

---

## 9. 实际应用示例

### 图像分类（CNN + BatchNorm）

```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)  # 对 64 个通道做 BN

        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.fc = nn.Linear(128 * 8 * 8, 10)

    def forward(self, x):
        # x: (batch, 3, 32, 32)
        x = F.relu(self.bn1(self.conv1(x)))  # (batch, 64, 32, 32)
        x = F.max_pool2d(x, 2)               # (batch, 64, 16, 16)
        x = F.relu(self.bn2(self.conv2(x)))  # (batch, 128, 16, 16)
        x = F.max_pool2d(x, 2)               # (batch, 128, 8, 8)
        x = x.view(x.size(0), -1)            # (batch, 128*8*8)
        x = self.fc(x)                       # (batch, 10)
        return x
```

### Transformer（LayerNorm）

```python
class TransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead)
        self.ln1 = nn.LayerNorm(d_model)  # 对 d_model 维度归一化

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (seq_len, batch, d_model)

        # 自注意力 + 残差 + LayerNorm
        attn_output, _ = self.self_attn(x, x, x)
        x = self.ln1(x + attn_output)

        # FFN + 残差 + LayerNorm
        ffn_output = self.ffn(x)
        x = self.ln2(x + ffn_output)

        return x
```

---

## 10. 测试题

### 问题1: 填空

```python
X = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0],
])

# BatchNorm: 对每个____计算统计量
# LayerNorm: 对每个____计算统计量

# 答案：
# BatchNorm: 对每个【特征】计算统计量（在 batch 维度）
# LayerNorm: 对每个【样本】计算统计量（在 feature 维度）
```

### 问题2: 计算

```python
X = torch.tensor([
    [10.0, 20.0, 30.0],
    [40.0, 50.0, 60.0],
])

# BatchNorm:
# 特征0的均值 = ? 答案: 25.0
# 特征1的均值 = ? 答案: 35.0
# 特征2的均值 = ? 答案: 45.0

# LayerNorm:
# 样本0的均值 = ? 答案: 20.0
# 样本1的均值 = ? 答案: 50.0
```

---

## 总结

### 核心要点

1. ✅ **BatchNorm**：对整个 batch 的同一特征做 zscore
   - 竖着算（列）
   - 同一特征的所有样本共享统计量

2. ✅ **LayerNorm**：对单个样本的所有特征做 zscore
   - 横着算（行）
   - 每个样本独立计算统计量

3. ✅ **选择原则**：
   - CNN → BatchNorm
   - Transformer/RNN → LayerNorm
   - batch_size 大 → BatchNorm
   - batch_size 小/1 → LayerNorm

### 记忆技巧

```
BatchNorm:  Batch 维度 → 竖着算 → 列
LayerNorm:  Layer(特征) 维度 → 横着算 → 行
```

