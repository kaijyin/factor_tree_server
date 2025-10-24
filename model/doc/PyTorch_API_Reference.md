# PyTorch 深度学习接口完全指南

> 本文档整理了 iTransformer 和 TimesNet 中用到的所有 PyTorch 核心接口
> 适合深度学习初学者系统学习

---

## 目录

1. [核心模块类](#1-核心模块类)
2. [神经网络层](#2-神经网络层)
3. [损失函数](#3-损失函数)
4. [优化器](#4-优化器)
5. [数据处理](#5-数据处理)
6. [张量操作](#6-张量操作)
7. [模型训练流程](#7-模型训练流程)
8. [设备管理](#8-设备管理)
9. [模型保存与加载](#9-模型保存与加载)
10. [常见技巧对比](#10-常见技巧对比)

---

## 1. 核心模块类

### 1.1 `torch.nn.Module`

**功能**: 所有神经网络模块的基类

**作用**:
- 管理网络层的参数
- 定义前向传播逻辑
- 自动跟踪梯度

**基础用法**:
```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()  # 必须调用父类初始化
        self.layer1 = nn.Linear(input_dim, 128)
        self.layer2 = nn.Linear(128, output_dim)

    def forward(self, x):
        """定义前向传播"""
        x = self.layer1(x)
        x = self.layer2(x)
        return x

# 使用
model = MyModel(10, 5)
output = model(input_data)  # 自动调用 forward()
```

**关键方法**:
```python
model.parameters()      # 返回所有可训练参数（用于优化器）
model.train()          # 设置为训练模式（启用 Dropout、BatchNorm 等）
model.eval()           # 设置为评估模式（禁用 Dropout、BatchNorm 等）
model.to(device)       # 将模型移动到指定设备（CPU/GPU）
model.state_dict()     # 返回模型参数字典（用于保存）
model.load_state_dict() # 加载模型参数（用于恢复）
```

**在 iTransformer 中的应用**:
```python
class iTransformer(nn.Module):
    def __init__(self, n_vars, n_factors, d_model, n_heads, n_layers):
        super().__init__()
        self.embedding = nn.Linear(n_factors, d_model)
        self.encoder_layers = nn.ModuleList([...])
        self.projection = nn.Linear(d_model, 1)
```

---

## 2. 神经网络层

### 2.1 `nn.Linear` - 全连接层（线性层）

**功能**: 执行线性变换 `y = xW^T + b`

**数学公式**:
```
输入: (*, H_in)  其中 * 表示任意维度
输出: (*, H_out)
W: (H_out, H_in)  权重矩阵
b: (H_out)        偏置向量
```

**参数**:
```python
nn.Linear(
    in_features,      # 输入特征数
    out_features,     # 输出特征数
    bias=True,        # 是否使用偏置（默认True）
)
```

**bias 参数详解**:

`bias` 是**偏置项**（也叫截距项），对应统计回归中的**截距 β₀**，不是斜率系数！

```python
# 线性回归公式（统计学）：
y = β₀ + β₁·x₁ + β₂·x₂ + ... + βₙ·xₙ
    ↑      ↑    ↑    ↑         ↑    ↑
   截距   系数  特征  系数      系数  特征
  (bias)  (weights)

# nn.Linear 执行的数学运算：
y = x·W^T + b
    ↑  ↑    ↑
   输入 权重 偏置
        (类似β₁,β₂...) (类似β₀)

# 更直观的写法：
y = W₁·x₁ + W₂·x₂ + ... + Wₙ·xₙ + b
    ↑          ↑                    ↑
  斜率系数   斜率系数              截距
  (相当于β₁) (相当于β₂)           (相当于β₀)
```

**具体例子**:

```python
# 例子1: 简单线性回归 y = 2x + 3
layer = nn.Linear(1, 1)  # 输入1维，输出1维

# 手动设置参数来模拟 y = 2x + 3
with torch.no_grad():
    layer.weight.data = torch.tensor([[2.0]])  # 斜率 = 2 (对应 β₁)
    layer.bias.data = torch.tensor([3.0])      # 截距 = 3 (对应 β₀)

# 测试
x = torch.tensor([[5.0]])  # x = 5
y = layer(x)                # y = 2*5 + 3 = 13
print(y)  # tensor([[13.]])

# 例子2: 多元线性回归 y = 1·x₁ + 2·x₂ - 3·x₃ + 5
layer = nn.Linear(3, 1)  # 3个输入特征，1个输出

with torch.no_grad():
    layer.weight.data = torch.tensor([[1.0, 2.0, -3.0]])  # [β₁, β₂, β₃]
    layer.bias.data = torch.tensor([5.0])                  # β₀

x = torch.tensor([[1.0, 2.0, 3.0]])  # [x₁, x₂, x₃]
y = layer(x)  # y = 1*1 + 2*2 + (-3)*3 + 5 = 1 + 4 - 9 + 5 = 1
print(y)  # tensor([[1.]])

# 例子3: bias=False 的情况（强制过原点）
layer_no_bias = nn.Linear(1, 1, bias=False)  # 没有截距项
with torch.no_grad():
    layer_no_bias.weight.data = torch.tensor([[2.0]])

x = torch.tensor([[0.0]])
y = layer_no_bias(x)  # y = 2*0 = 0 (强制过原点)
print(y)  # tensor([[0.]])
```

**何时使用 bias=False**:

```python
# 场景1: 数据已经中心化（均值为0）
# 如果特征已经减去了均值，可能不需要偏置
X_centered = X - X.mean(axis=0)
layer = nn.Linear(10, 5, bias=False)

# 场景2: 某些特殊的网络结构
# 例如：BatchNorm 后面的层通常不需要 bias
# 因为 BatchNorm 已经有了偏移参数
layer = nn.Sequential(
    nn.Linear(10, 20),
    nn.BatchNorm1d(20),  # BatchNorm 有自己的 bias
    nn.Linear(20, 5, bias=False),  # 所以这里不需要
)

# 场景3: 约束模型过原点（理论要求）
# 例如：物理模型中，零输入必须导致零输出
model = nn.Linear(3, 1, bias=False)  # y = w₁x₁ + w₂x₂ + w₃x₃
```

**参数形状**:

```python
layer = nn.Linear(10, 5)  # 输入10维，输出5维

# 权重矩阵 W: (out_features, in_features) = (5, 10)
print(layer.weight.shape)  # torch.Size([5, 10])

# 偏置向量 b: (out_features,) = (5,)
print(layer.bias.shape)    # torch.Size([5])

# 前向传播过程：
# 输入 x: (batch_size, in_features) = (32, 10)
# 输出 y: (batch_size, out_features) = (32, 5)
# 计算: y = x @ W.T + b
#      (32, 5) = (32, 10) @ (10, 5) + (5,)
#                               ↑ 广播到 (32, 5)
```

**总结**:

| 概念            | 统计回归          | PyTorch nn.Linear | 作用             |
| --------------- | ----------------- | ----------------- | ---------------- |
| **截距/常数项** | β₀                | `bias` (b)        | 允许直线不过原点 |
| **斜率/系数**   | β₁, β₂, ...       | `weight` (W)      | 特征的权重       |
| **完整公式**    | y = β₀ + Σ(βᵢ·xᵢ) | y = x·W^T + b     | 线性变换         |

**示例**:
```python
# 示例1: 将10维向量映射到5维
layer = nn.Linear(10, 5)
x = torch.randn(32, 10)  # batch_size=32, features=10
y = layer(x)              # 输出 shape: (32, 5)

# 示例2: iTransformer 中的嵌入层
# 将 n_factors 维因子映射到 d_model 维隐藏空间
self.embedding = nn.Linear(n_factors, d_model)
# 输入: (batch, n_vars, n_factors)
# 输出: (batch, n_vars, d_model)

# 示例3: iTransformer 中的输出层
# 将 d_model 维映射回 1 维（预测收益率）
self.projection = nn.Linear(d_model, 1)
# 输入: (batch, n_vars, d_model)
# 输出: (batch, n_vars, 1)
```

**与其他层对比**:
```python
# Linear vs Conv1d
nn.Linear(10, 5)         # 全连接，每个输出连接所有输入
nn.Conv1d(10, 5, 3)      # 卷积，局部连接，共享权重

# Linear vs Embedding
nn.Linear(vocab_size, d_model)      # 连续输入
nn.Embedding(vocab_size, d_model)   # 离散输入（索引）
```

---

### 2.2 `nn.LayerNorm` - 层归一化

**功能**: 对特征维度进行归一化，稳定训练

**数学公式**:
```
y = (x - E[x]) / sqrt(Var[x] + ε) * γ + β

E[x]:   均值
Var[x]: 方差
ε:      防止除零的小常数 (1e-5)
γ:      可学习的缩放参数
β:      可学习的偏移参数
```

**参数**:
```python
nn.LayerNorm(
    normalized_shape,   # 需要归一化的维度（整数或元组）
    eps=1e-5,          # 防止除零
    elementwise_affine=True,  # 是否学习 γ 和 β
)
```

**示例**:
```python
# 示例1: 对最后一个维度归一化
layer_norm = nn.LayerNorm(128)
x = torch.randn(32, 10, 128)  # (batch, seq_len, features)
y = layer_norm(x)             # 对每个样本的每个位置的128维特征归一化

# 示例2: 对多个维度归一化
layer_norm = nn.LayerNorm([10, 128])
x = torch.randn(32, 10, 128)
y = layer_norm(x)  # 对 (10, 128) 整体归一化

# 示例3: iTransformer 中的应用
self.norm = nn.LayerNorm(d_model)
# 在每个 encoder block 后使用
x = x + attention_output  # 残差连接
x = self.norm(x)          # 归一化，稳定训练
```

**LayerNorm vs BatchNorm**:
```python
# LayerNorm: 对特征维度归一化（每个样本独立）
# 适用于: NLP、Transformer、变长序列
layer_norm = nn.LayerNorm(d_model)
# 输入: (batch, seq_len, d_model)
# 归一化维度: d_model (对每个 (batch, seq_len) 位置独立归一化)

# BatchNorm: 对 batch 维度归一化（跨样本）
# 适用于: CNN、固定尺寸输入
batch_norm = nn.BatchNorm1d(d_model)
# 输入: (batch, d_model, seq_len)
# 归一化维度: batch (对每个特征在 batch 上归一化)
```

**为什么用 LayerNorm**:
1. **序列长度无关**: 不受序列长度变化影响
2. **batch size 无关**: 小 batch 也能稳定训练
3. **并行友好**: 每个样本独立计算

---

### 2.3 `nn.Dropout` - 随机失活

**功能**: 训练时随机将部分神经元输出置零，防止过拟合

**原理**:
```
训练时: y = x * mask / (1 - p)
       其中 mask 是随机生成的 0/1 向量

评估时: y = x  (不做任何处理)
```

**参数**:
```python
nn.Dropout(
    p=0.5,          # 失活概率（默认0.5，即50%的神经元被置零）
    inplace=False,  # 是否原地操作
)
```

**示例**:
```python
# 示例1: 基础用法
dropout = nn.Dropout(p=0.1)  # 10%的神经元被置零

# 训练模式
model.train()
x = torch.ones(10, 128)
y = dropout(x)  # 约10%的值为0，其余值乘以 1/(1-0.1) = 1.111

# 评估模式
model.eval()
y = dropout(x)  # 不做任何改变，y = x

# 示例2: iTransformer 中的应用
self.dropout = nn.Dropout(0.1)

# 在嵌入层后使用
x = self.embedding(x)
x = self.dropout(x)  # 防止过拟合

# 在注意力输出后使用
attn_output = self.attention(x)
attn_output = self.dropout(attn_output)
```

**不同的 Dropout 变体**:
```python
# 1D Dropout: 随机置零元素
nn.Dropout(p=0.1)
# 输入: (batch, features)
# 随机将10%的元素置零

# 2D Dropout: 随机置零整个通道
nn.Dropout2d(p=0.1)
# 输入: (batch, channels, height, width)
# 随机将10%的通道全部置零（用于CNN）

# 3D Dropout: 随机置零整个特征图
nn.Dropout3d(p=0.1)
# 输入: (batch, channels, depth, height, width)
```

**为什么用 Dropout**:
1. **防止过拟合**: 强制网络学习鲁棒的特征
2. **集成效果**: 相当于训练多个子网络的集成
3. **正则化**: 类似 L2 正则化的效果

---

### 2.4 `nn.MultiheadAttention` - 多头注意力机制

**功能**: Transformer 的核心组件，学习序列中不同位置的关系

**数学公式**:
```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

Q: Query  (查询)
K: Key    (键)
V: Value  (值)
d_k: Key 的维度
```

**多头机制**:
```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h)W^O

head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

**参数**:
```python
nn.MultiheadAttention(
    embed_dim,          # 嵌入维度 (d_model)
    num_heads,          # 注意力头数
    dropout=0.0,        # 注意力权重的 dropout
    bias=True,          # 是否使用偏置
    add_bias_kv=False,  # 是否在 K 和 V 上添加偏置
    batch_first=False,  # 输入是否是 (batch, seq, feature) 格式
)
```

**示例**:
```python
# 示例1: 基础自注意力
attention = nn.MultiheadAttention(
    embed_dim=128,   # d_model
    num_heads=8,     # 8个注意力头
    dropout=0.1,
    batch_first=True,  # 使用 (batch, seq, feature) 格式
)

x = torch.randn(32, 50, 128)  # (batch=32, n_vars=50, d_model=128)

# 自注意力: Q=K=V=x
attn_output, attn_weights = attention(x, x, x)
# attn_output: (32, 50, 128)
# attn_weights: (32, 50, 50)  注意力权重矩阵

# 示例2: iTransformer 中的应用
# iTransformer 特殊之处：在 n_vars 维度做注意力
x = x.transpose(0, 1)  # (n_vars, batch, d_model)
attn_output, _ = self.attention(x, x, x)
x = x.transpose(0, 1)  # 转回 (batch, n_vars, d_model)

# 示例3: 交叉注意力
encoder_output = torch.randn(32, 50, 128)
decoder_input = torch.randn(32, 20, 128)

cross_attention = nn.MultiheadAttention(128, 8, batch_first=True)
# Q 来自 decoder, K 和 V 来自 encoder
output, _ = cross_attention(
    query=decoder_input,      # (32, 20, 128)
    key=encoder_output,       # (32, 50, 128)
    value=encoder_output,     # (32, 50, 128)
)
# output: (32, 20, 128)  decoder 序列长度
```

**参数说明**:
```python
# num_heads: 注意力头数
# - 更多头: 学习多种不同的注意力模式
# - 太多头: 每个头的维度太小，表达能力下降
# 常见设置: d_model=128, num_heads=8, 每个头 128/8=16维

# batch_first: 输入格式
batch_first=True:  # (batch, seq_len, embed_dim)  更直观
batch_first=False: # (seq_len, batch, embed_dim)  传统格式

# dropout: 注意力权重的 dropout
# 在 softmax(QK^T/sqrt(d_k)) 后应用
```

**注意力机制的直觉理解**:
```python
# 假设我们有句子 "我 爱 北京 天安门"
# Query:  "我" 想知道应该关注哪些词
# Key:    每个词的"标签"，用于匹配
# Value:  每个词的实际内容

# 计算过程:
# 1. "我" 的 Query 与所有词的 Key 做点积 -> 相似度分数
# 2. Softmax 归一化 -> 注意力权重 [0.1, 0.2, 0.3, 0.4]
# 3. 加权求和 Value -> 新的 "我" 的表示（融入了上下文信息）
```

**Self-Attention vs Cross-Attention**:
```python
# Self-Attention: Q = K = V (序列关注自身)
self_attn = nn.MultiheadAttention(d_model, n_heads)
output, weights = self_attn(x, x, x)
# 用途: 编码器、学习序列内部关系

# Cross-Attention: Q ≠ K = V (序列1关注序列2)
cross_attn = nn.MultiheadAttention(d_model, n_heads)
output, weights = cross_attn(query=decoder, key=encoder, value=encoder)
# 用途: 解码器、机器翻译、图像标注
```

---

### 2.5 `nn.GELU` - 激活函数

**功能**: 高斯误差线性单元，Transformer 中常用的激活函数

**数学公式**:
```
GELU(x) = x * Φ(x)
其中 Φ(x) 是标准正态分布的累积分布函数

近似公式:
GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
```

**示例**:
```python
# 基础用法
gelu = nn.GELU()
x = torch.randn(10)
y = gelu(x)

# iTransformer 中的前馈网络
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = self.gelu(x)      # 激活函数
        x = self.linear2(x)
        return x
```

**常见激活函数对比**:
```python
x = torch.linspace(-3, 3, 100)

# 1. ReLU: 最常用，计算简单
relu = nn.ReLU()
y1 = relu(x)  # max(0, x)
# 优点: 计算快，梯度简单
# 缺点: Dead ReLU 问题（负数梯度为0）

# 2. GELU: Transformer 标配
gelu = nn.GELU()
y2 = gelu(x)  # x * Φ(x)
# 优点: 平滑，有概率解释
# 缺点: 计算稍慢

# 3. Tanh: 传统激活函数
tanh = nn.Tanh()
y3 = tanh(x)  # (e^x - e^-x)/(e^x + e^-x)
# 优点: 输出在 [-1, 1]，零中心
# 缺点: 梯度消失问题

# 4. Sigmoid: 二分类常用
sigmoid = nn.Sigmoid()
y4 = sigmoid(x)  # 1/(1 + e^-x)
# 优点: 输出在 [0, 1]，可解释为概率
# 缺点: 梯度消失严重

# 5. LeakyReLU: ReLU 改进版
leaky_relu = nn.LeakyReLU(negative_slope=0.01)
y5 = leaky_relu(x)  # max(0.01*x, x)
# 优点: 解决 Dead ReLU
# 缺点: 需要调整 negative_slope

# 6. SiLU (Swish): 新型激活函数
silu = nn.SiLU()
y6 = silu(x)  # x * sigmoid(x)
# 优点: 性能好，平滑
# 缺点: 计算比 ReLU 慢
```

**何时使用哪种激活函数**:
```python
# CNN 中: ReLU 或 LeakyReLU
nn.Sequential(
    nn.Conv2d(3, 64, 3),
    nn.ReLU(),
    nn.Conv2d(64, 128, 3),
    nn.ReLU(),
)

# Transformer 中: GELU
nn.Sequential(
    nn.Linear(d_model, d_ff),
    nn.GELU(),
    nn.Linear(d_ff, d_model),
)

# 输出层（回归）: 无激活函数
nn.Linear(d_model, 1)  # 直接输出

# 输出层（二分类）: Sigmoid
nn.Sequential(
    nn.Linear(d_model, 1),
    nn.Sigmoid(),  # 输出概率 [0, 1]
)

# 输出层（多分类）: 无激活函数 + CrossEntropyLoss
# 或者 Softmax（如果手动计算损失）
nn.Linear(d_model, n_classes)
```

---

### 2.6 `nn.ModuleList` - 模块列表

**功能**: 存储多个 `nn.Module`，自动注册参数

**为什么需要**:
```python
# ❌ 错误做法: 用 Python list
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(10, 10) for _ in range(5)]  # 参数不会被注册！

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

model = Model()
print(list(model.parameters()))  # 空！优化器无法更新这些层

# ✅ 正确做法: 用 nn.ModuleList
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(5)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

model = Model()
print(len(list(model.parameters())))  # 10 (5层 × 2参数/层)
```

**示例**:
```python
# iTransformer 中堆叠多个 encoder block
class iTransformer(nn.Module):
    def __init__(self, n_layers, d_model, n_heads):
        super().__init__()

        # 创建 n_layers 个 encoder block
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads)
            for _ in range(n_layers)
        ])

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model)
            for _ in range(n_layers)
        ])

    def forward(self, x):
        # 依次通过每一层
        for i, encoder_layer in enumerate(self.encoder_layers):
            x = encoder_layer(x)
            x = self.layer_norms[i](x)
        return x
```

**ModuleList vs Sequential**:
```python
# nn.Sequential: 按顺序执行，简单场景
model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 10),
)
output = model(input)  # 自动按顺序执行

# nn.ModuleList: 灵活控制，复杂场景
model = nn.ModuleList([
    nn.Linear(10, 20),
    nn.Linear(20, 10),
])
# 需要手动遍历
for layer in model:
    x = layer(x)

# ModuleList 优势: 可以有条件地执行
for i, layer in enumerate(model.layers):
    if some_condition:
        x = layer(x)  # 只在满足条件时执行
```

**ModuleList vs ModuleDict**:
```python
# ModuleList: 用索引访问
layers = nn.ModuleList([
    nn.Linear(10, 20),
    nn.Linear(20, 30),
])
x = layers[0](x)

# ModuleDict: 用键访问
layers = nn.ModuleDict({
    'encoder': nn.Linear(10, 20),
    'decoder': nn.Linear(20, 10),
})
x = layers['encoder'](x)
```

---

## 3. 损失函数

### 3.1 `nn.MSELoss` - 均方误差损失

**功能**: 回归任务的常用损失函数

**数学公式**:
```
MSE = (1/n) * Σ(y_pred - y_true)²

其中:
y_pred: 预测值
y_true: 真实值
n: 样本数量
```

**参数**:
```python
nn.MSELoss(
    reduction='mean',  # 'mean' | 'sum' | 'none'
)
```

**示例**:
```python
# 示例1: 基础用法
criterion = nn.MSELoss()

predictions = torch.tensor([1.0, 2.0, 3.0])
targets = torch.tensor([1.5, 2.5, 2.5])

loss = criterion(predictions, targets)
# loss = ((1.0-1.5)² + (2.0-2.5)² + (3.0-2.5)²) / 3
#      = (0.25 + 0.25 + 0.25) / 3
#      = 0.25

# 示例2: 不同 reduction 模式
criterion_mean = nn.MSELoss(reduction='mean')
criterion_sum = nn.MSELoss(reduction='sum')
criterion_none = nn.MSELoss(reduction='none')

loss_mean = criterion_mean(predictions, targets)  # 0.25
loss_sum = criterion_sum(predictions, targets)    # 0.75
loss_none = criterion_none(predictions, targets)  # [0.25, 0.25, 0.25]

# 示例3: iTransformer 中的应用
criterion = nn.MSELoss()

# 训练循环
for batch_factors, batch_returns in train_loader:
    predictions = model(batch_factors)  # (batch_size, n_vars)
    targets = batch_returns              # (batch_size, n_vars)

    loss = criterion(predictions, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

**常见损失函数对比**:
```python
# 1. MSELoss (L2 Loss): 回归任务
# 对异常值敏感（因为平方）
mse = nn.MSELoss()
loss = mse(pred, target)  # (pred - target)²

# 2. L1Loss (MAELoss): 回归任务
# 对异常值更鲁棒
l1 = nn.L1Loss()
loss = l1(pred, target)  # |pred - target|

# 3. SmoothL1Loss (Huber Loss): 回归任务
# 结合 L1 和 L2 优点，对异常值鲁棒
smooth_l1 = nn.SmoothL1Loss()
# |x| < 1 时类似 L2, |x| >= 1 时类似 L1

# 4. CrossEntropyLoss: 分类任务
ce = nn.CrossEntropyLoss()
logits = torch.randn(32, 10)  # (batch, n_classes)
targets = torch.randint(0, 10, (32,))  # (batch,)  类别索引
loss = ce(logits, targets)

# 5. BCELoss: 二分类任务
bce = nn.BCELoss()
pred = torch.sigmoid(torch.randn(32, 1))  # 预测概率
target = torch.randint(0, 2, (32, 1)).float()
loss = bce(pred, target)

# 6. BCEWithLogitsLoss: 二分类（数值稳定版）
bce_logits = nn.BCEWithLogitsLoss()
logits = torch.randn(32, 1)  # 不需要 sigmoid
target = torch.randint(0, 2, (32, 1)).float()
loss = bce_logits(logits, target)
```

**何时使用哪种损失函数**:
```python
# 回归任务 - 预测连续值
# 正态分布数据 -> MSELoss
# 有异常值 -> L1Loss 或 SmoothL1Loss

# 分类任务 - 预测类别
# 多分类 -> CrossEntropyLoss
# 二分类 -> BCEWithLogitsLoss

# 因子预测（我们的场景）
# 预测收益率 -> MSELoss
# 预测方向（涨/跌）-> BCEWithLogitsLoss
```

---

## 4. 优化器

### 4.1 `torch.optim.Adam` - Adam 优化器

**功能**: 自适应学习率优化算法，深度学习最常用

**核心思想**:
```
1. 计算梯度的一阶矩（均值）和二阶矩（方差）
2. 根据历史梯度自适应调整每个参数的学习率
3. 结合了 Momentum 和 RMSprop 的优点
```

**数学公式**:
```
m_t = β₁ * m_{t-1} + (1 - β₁) * g_t        # 一阶矩估计（动量）
v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²       # 二阶矩估计（方差）

m̂_t = m_t / (1 - β₁ᵗ)                     # 偏差修正
v̂_t = v_t / (1 - β₂ᵗ)

θ_t = θ_{t-1} - α * m̂_t / (√v̂_t + ε)     # 参数更新

其中:
g_t: 当前梯度
α: 学习率
β₁, β₂: 衰减率
ε: 数值稳定常数
```

**参数**:
```python
torch.optim.Adam(
    params,                 # 模型参数
    lr=0.001,              # 学习率（默认 0.001）
    betas=(0.9, 0.999),    # (β₁, β₂) 动量系数
    eps=1e-8,              # 数值稳定常数
    weight_decay=0,        # L2 正则化系数
    amsgrad=False,         # 是否使用 AMSGrad 变体
)
```

**示例**:
```python
# 示例1: 基础用法
model = MyModel()
optimizer = torch.optim.Adam(
    model.parameters(),  # 传入所有可训练参数
    lr=0.001,
)

# 训练循环
for epoch in range(num_epochs):
    for batch in dataloader:
        # 前向传播
        output = model(batch)
        loss = criterion(output, target)

        # 反向传播
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数

# 示例2: 不同层使用不同学习率
optimizer = torch.optim.Adam([
    {'params': model.encoder.parameters(), 'lr': 1e-4},  # 编码器小学习率
    {'params': model.decoder.parameters(), 'lr': 1e-3},  # 解码器大学习率
])

# 示例3: 添加权重衰减（L2 正则化）
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5,  # 相当于 L2 正则化
)

# 示例4: iTransformer 中的应用
model = iTransformer(...)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)

history = {
    'train_loss': [],
    'val_loss': [],
}

for epoch in range(n_epochs):
    # 训练
    model.train()
    for batch_factors, batch_returns in train_loader:
        predictions = model(batch_factors)
        loss = criterion(predictions, batch_returns)

        optimizer.zero_grad()  # 重要！清空上一步的梯度
        loss.backward()        # 计算当前梯度
        optimizer.step()       # 更新参数

    # 验证
    model.eval()
    with torch.no_grad():
        for batch_factors, batch_returns in val_loader:
            predictions = model(batch_factors)
            val_loss = criterion(predictions, batch_returns)
```

**常见优化器对比**:
```python
# 1. SGD (Stochastic Gradient Descent): 最基础
sgd = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,     # 添加动量
    nesterov=True,    # Nesterov 动量
)
# 优点: 简单，理论保证
# 缺点: 需要手动调整学习率，收敛慢

# 2. Adam: 最常用
adam = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)
# 优点: 自适应学习率，收敛快，鲁棒
# 缺点: 有时泛化性不如 SGD

# 3. AdamW: Adam + 权重衰减修正
adamw = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01,
)
# 优点: 修正了 Adam 的权重衰减问题
# 应用: Transformer 模型的标配

# 4. RMSprop: 早期自适应优化器
rmsprop = torch.optim.RMSprop(
    model.parameters(),
    lr=0.001,
)
# 优点: 适合 RNN
# 缺点: 被 Adam 取代

# 5. Adagrad: 自适应学习率
adagrad = torch.optim.Adagrad(
    model.parameters(),
    lr=0.01,
)
# 优点: 对稀疏数据好
# 缺点: 学习率衰减过快
```

**学习率调度器**:
```python
# 学习率衰减策略
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 1. StepLR: 每 N 个 epoch 衰减
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10,  # 每10个epoch
    gamma=0.1,     # 学习率乘以0.1
)

# 2. ExponentialLR: 指数衰减
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=0.95,  # 每个epoch学习率乘以0.95
)

# 3. CosineAnnealingLR: 余弦退火
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=50,  # 周期
    eta_min=1e-6,  # 最小学习率
)

# 4. ReduceLROnPlateau: 根据指标自适应
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',      # 监控指标越小越好
    factor=0.5,      # 衰减因子
    patience=5,      # 容忍 5 个 epoch 不改善
    min_lr=1e-6,     # 最小学习率
)

# 使用示例
for epoch in range(num_epochs):
    train_loss = train_one_epoch()
    val_loss = validate()

    # StepLR, ExponentialLR, CosineAnnealingLR
    scheduler.step()

    # ReduceLROnPlateau（需要传入监控指标）
    scheduler.step(val_loss)
```

**优化器选择建议**:
```python
# CNN (计算机视觉): SGD + Momentum
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=1e-4,
)

# Transformer (NLP): AdamW
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01,
)

# RNN (序列模型): Adam 或 RMSprop
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)

# 小数据集: Adam（更鲁棒）
# 大数据集: SGD（更好泛化）
```

---

## 5. 数据处理

### 5.1 `torch.utils.data.Dataset` - 数据集基类

**功能**: 定义数据的访问接口

**必须实现的方法**:
```python
__len__():     # 返回数据集大小
__getitem__(): # 返回第 i 个样本
```

**示例**:
```python
# 示例1: 简单数据集
class SimpleDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 使用
dataset = SimpleDataset(
    data=torch.randn(1000, 10),
    labels=torch.randint(0, 2, (1000,)),
)
print(len(dataset))  # 1000
sample = dataset[0]   # (tensor([...]), tensor(1))

# 示例2: 因子数据集（iTransformer）
class FactorDataset(Dataset):
    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        """
        factor_data: (T, F, N)  时间×因子×标的
        returns: (T, N)  时间×标的
        """
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)

    def __len__(self):
        return len(self.factor_data)

    def __getitem__(self, idx):
        return self.factor_data[idx], self.returns[idx]

# 使用
dataset = FactorDataset(
    factor_data=np.random.randn(1000, 10, 50),  # 1000个时间点
    returns=np.random.randn(1000, 50),
)

# 示例3: 自定义数据增强
class AugmentedDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x, y = self.data[idx], self.labels[idx]

        # 应用数据增强
        if self.transform:
            x = self.transform(x)

        return x, y

# 示例4: 从文件加载数据
class FileDataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # 动态加载，节省内存
        data = np.load(self.file_paths[idx])
        return torch.FloatTensor(data)
```

**Dataset vs IterableDataset**:
```python
# Dataset: 可索引（推荐，支持随机访问）
class MyDataset(Dataset):
    def __len__(self):
        return 1000

    def __getitem__(self, idx):
        return self.data[idx]

# IterableDataset: 可迭代（用于流式数据）
class MyIterableDataset(IterableDataset):
    def __iter__(self):
        for i in range(1000):
            yield self.data[i]
```

---

### 5.2 `torch.utils.data.DataLoader` - 数据加载器

**功能**: 批次化、打乱、并行加载数据

**参数**:
```python
DataLoader(
    dataset,              # Dataset 对象
    batch_size=1,         # 批次大小
    shuffle=False,        # 是否打乱数据
    num_workers=0,        # 并行加载进程数
    pin_memory=False,     # 是否锁页内存（GPU 加速）
    drop_last=False,      # 是否丢弃最后不完整的批次
    collate_fn=None,      # 自定义批次整理函数
)
```

**示例**:
```python
# 示例1: 基础用法
dataset = FactorDataset(factor_data, returns)

# 训练集: 打乱数据
train_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,    # 每个epoch打乱
)

# 验证/测试集: 不打乱
val_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=False,   # 保持顺序
)

# 使用
for batch_factors, batch_returns in train_loader:
    # batch_factors: (64, F, N)
    # batch_returns: (64, N)
    predictions = model(batch_factors)
    loss = criterion(predictions, batch_returns)

# 示例2: 并行加载（加速）
loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,      # 使用4个进程并行加载
    pin_memory=True,    # 如果使用GPU，设为True加速
)

# 示例3: 自定义 collate_fn
def my_collate_fn(batch):
    """
    batch: list of (factor, return) tuples
    """
    factors = [item[0] for item in batch]
    returns = [item[1] for item in batch]

    # 填充到相同长度（用于变长序列）
    factors_padded = torch.nn.utils.rnn.pad_sequence(factors, batch_first=True)
    returns_padded = torch.nn.utils.rnn.pad_sequence(returns, batch_first=True)

    return factors_padded, returns_padded

loader = DataLoader(
    dataset,
    batch_size=64,
    collate_fn=my_collate_fn,
)

# 示例4: 丢弃不完整批次
loader = DataLoader(
    dataset,
    batch_size=64,
    drop_last=True,  # 如果最后一批只有30个样本，丢弃
)
# 用途: 某些操作要求固定 batch_size（如 BatchNorm）
```

**参数详解**:
```python
# batch_size: 批次大小
# - 太小: 梯度噪声大，训练不稳定，但正则化效果好
# - 太大: 显存占用高，泛化能力可能下降
# 常用: 32, 64, 128, 256

# shuffle: 是否打乱
# 训练集: True  (防止模型记住数据顺序)
# 验证/测试集: False (保持顺序，便于分析)

# num_workers: 并行进程数
# - 0: 主进程加载（简单，适合调试）
# - >0: 多进程并行（加速，适合生产）
# 推荐: CPU 核心数 - 1

# pin_memory: 锁页内存
# - False: 普通内存（慢）
# - True: 锁页内存（快，仅GPU训练时使用）
# GPU 训练时设为 True

# drop_last: 是否丢弃最后一批
# - False: 保留所有数据（推荐）
# - True: 丢弃不完整批次（某些特殊需求）
```

**完整训练示例**:
```python
# 创建数据集
train_dataset = FactorDataset(train_factors, train_returns)
val_dataset = FactorDataset(val_factors, val_returns)

# 创建数据加载器
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)

# 训练循环
for epoch in range(n_epochs):
    # 训练
    model.train()
    for batch_factors, batch_returns in train_loader:
        batch_factors = batch_factors.to(device)
        batch_returns = batch_returns.to(device)

        predictions = model(batch_factors)
        loss = criterion(predictions, batch_returns)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 验证
    model.eval()
    with torch.no_grad():
        for batch_factors, batch_returns in val_loader:
            batch_factors = batch_factors.to(device)
            batch_returns = batch_returns.to(device)

            predictions = model(batch_factors)
            val_loss = criterion(predictions, batch_returns)
```

---

## 6. 张量操作

### 6.1 `torch.FloatTensor` - 创建浮点张量

**功能**: 将数据转换为 PyTorch 张量

**示例**:
```python
# 从 NumPy 数组创建
import numpy as np
np_array = np.array([[1, 2], [3, 4]])
tensor = torch.FloatTensor(np_array)
# tensor([[1., 2.],
#         [3., 4.]])

# 从 Python 列表创建
tensor = torch.FloatTensor([1, 2, 3, 4])
# tensor([1., 2., 3., 4.])

# iTransformer 中的应用
class FactorDataset(Dataset):
    def __init__(self, factor_data: np.ndarray, returns: np.ndarray):
        # 将 NumPy 数组转换为 PyTorch 张量
        self.factor_data = torch.FloatTensor(factor_data)
        self.returns = torch.FloatTensor(returns)
```

**其他张量创建方法**:
```python
# 1. torch.tensor(): 推断数据类型
tensor = torch.tensor([1, 2, 3])  # LongTensor (整数)
tensor = torch.tensor([1.0, 2.0, 3.0])  # FloatTensor (浮点)

# 2. torch.from_numpy(): 从 NumPy（共享内存）
np_array = np.array([1, 2, 3])
tensor = torch.from_numpy(np_array)  # 共享内存，修改会相互影响

# 3. torch.FloatTensor(): 强制浮点类型
tensor = torch.FloatTensor([1, 2, 3])  # tensor([1., 2., 3.])

# 4. torch.zeros(), torch.ones()
zeros = torch.zeros(3, 4)  # 全0
ones = torch.ones(3, 4)    # 全1

# 5. torch.randn(), torch.rand()
randn = torch.randn(3, 4)  # 标准正态分布
rand = torch.rand(3, 4)     # [0, 1) 均匀分布

# 6. torch.arange(), torch.linspace()
arange = torch.arange(0, 10, 2)  # [0, 2, 4, 6, 8]
linspace = torch.linspace(0, 10, 5)  # [0.0, 2.5, 5.0, 7.5, 10.0]
```

**张量数据类型**:
```python
# 浮点类型
torch.float32 (torch.float)   # 32位浮点（默认）
torch.float64 (torch.double)  # 64位浮点
torch.float16 (torch.half)    # 16位浮点（半精度）

# 整数类型
torch.int32 (torch.int)       # 32位整数
torch.int64 (torch.long)      # 64位整数（索引默认）
torch.int8                     # 8位整数
torch.uint8                    # 8位无符号整数

# 布尔类型
torch.bool                     # 布尔

# 类型转换
tensor = torch.FloatTensor([1, 2, 3])
tensor_int = tensor.int()      # 转整数
tensor_long = tensor.long()    # 转长整数
tensor_double = tensor.double()  # 转双精度
```

---

### 6.2 `tensor.to(device)` - 设备转换

**功能**: 将张量移动到指定设备（CPU/GPU）

**示例**:
```python
# 定义设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 移动张量
tensor_cpu = torch.randn(10, 10)
tensor_gpu = tensor_cpu.to(device)

# 移动模型
model = MyModel()
model = model.to(device)

# 训练时的完整流程
for batch_x, batch_y in dataloader:
    # 数据移动到GPU
    batch_x = batch_x.to(device)
    batch_y = batch_y.to(device)

    # 前向传播（在GPU上）
    output = model(batch_x)
    loss = criterion(output, batch_y)

    # 反向传播（在GPU上）
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

**设备管理详解**:
```python
# 1. 检查 CUDA 可用性
print(torch.cuda.is_available())  # True/False
print(torch.cuda.device_count())  # GPU 数量
print(torch.cuda.current_device())  # 当前 GPU ID
print(torch.cuda.get_device_name(0))  # GPU 名称

# 2. 指定设备
device = torch.device('cuda')      # 默认 GPU
device = torch.device('cuda:0')    # 第1个 GPU
device = torch.device('cuda:1')    # 第2个 GPU
device = torch.device('cpu')       # CPU

# 3. 灵活的设备选择
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 4. 查看张量所在设备
tensor = torch.randn(10).to('cuda')
print(tensor.device)  # cuda:0

# 5. 设备间转换
tensor_cpu = torch.randn(10)
tensor_gpu = tensor_cpu.to('cuda')
tensor_back_cpu = tensor_gpu.to('cpu')

# 6. 同设备操作（重要！）
# ❌ 错误: 不同设备的张量不能直接计算
tensor_cpu = torch.randn(10)
tensor_gpu = torch.randn(10).to('cuda')
result = tensor_cpu + tensor_gpu  # RuntimeError!

# ✅ 正确: 确保同设备
result = tensor_cpu.to('cuda') + tensor_gpu
```

---

### 6.3 `tensor.transpose()` 和 `tensor.permute()` - 维度变换

**功能**: 改变张量的维度顺序

**transpose 的本质**: 交换数据的两个轴（维度），**不改变数据本身**，只改变访问顺序

**2D 矩阵的 transpose（最直观）**:
```python
# 例子1: 2D 矩阵转置
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
print("原始矩阵 shape:", x.shape)  # torch.Size([2, 3])
print(x)
# tensor([[1, 2, 3],
#         [4, 5, 6]])

y = x.transpose(0, 1)  # 交换维度0和维度1
print("\n转置后 shape:", y.shape)  # torch.Size([3, 2])
print(y)
# tensor([[1, 4],
#         [2, 5],
#         [3, 6]])

# 可视化理解：
# 原始 (2, 3):        转置 (3, 2):
#   列0 列1 列2          列0 列1
# 行0 [1,  2,  3]     行0 [1,  4]
# 行1 [4,  5,  6]     行1 [2,  5]
#                     行2 [3,  6]
#
# 原来的"行"变成了"列"，原来的"列"变成了"行"
```

**3D 张量的 transpose**:
```python
# 例子2: 3D 张量转置（因子数据场景）
import torch

# 假设: 2个样本，3个因子，4个股票
x = torch.arange(24).reshape(2, 3, 4)
print("原始 shape:", x.shape)  # (2, 3, 4) = (batch, factors, stocks)
print("原始数据:\n", x)
# tensor([[[ 0,  1,  2,  3],     # batch 0, factor 0, stocks [0,1,2,3]
#          [ 4,  5,  6,  7],     # batch 0, factor 1, stocks [0,1,2,3]
#          [ 8,  9, 10, 11]],    # batch 0, factor 2, stocks [0,1,2,3]
#
#         [[12, 13, 14, 15],     # batch 1, factor 0, stocks [0,1,2,3]
#          [16, 17, 18, 19],     # batch 1, factor 1, stocks [0,1,2,3]
#          [20, 21, 22, 23]]])   # batch 1, factor 2, stocks [0,1,2,3]

# 交换维度1和维度2 (factors <-> stocks)
y = x.transpose(1, 2)
print("\n转置后 shape:", y.shape)  # (2, 4, 3) = (batch, stocks, factors)
print("转置后数据:\n", y)
# tensor([[[ 0,  4,  8],     # batch 0, stock 0, factors [0,1,2]
#          [ 1,  5,  9],     # batch 0, stock 1, factors [0,1,2]
#          [ 2,  6, 10],     # batch 0, stock 2, factors [0,1,2]
#          [ 3,  7, 11]],    # batch 0, stock 3, factors [0,1,2]
#
#         [[12, 16, 20],     # batch 1, stock 0, factors [0,1,2]
#          [13, 17, 21],     # batch 1, stock 1, factors [0,1,2]
#          [14, 18, 22],     # batch 1, stock 2, factors [0,1,2]
#          [15, 19, 23]]])   # batch 1, stock 3, factors [0,1,2]

# 理解：
# 原来: x[0, 1, 2] = 6  表示 batch0, factor1, stock2
# 转置后: y[0, 2, 1] = 6  现在是 batch0, stock2, factor1
# 数据位置改变了！

# 验证元素对应关系
print("\n验证:")
print(f"x[0, 1, 2] = {x[0, 1, 2]}")  # 6
print(f"y[0, 2, 1] = {y[0, 2, 1]}")  # 6 (同一个元素)
```

**真实场景：iTransformer 的因子数据**:
```python
# 例子3: 截面因子数据的转置
batch_size = 2
n_factors = 3
n_stocks = 4

# 原始数据: (batch, factors, stocks)
factor_data = torch.randn(batch_size, n_factors, n_stocks)
print("原始形状:", factor_data.shape)  # torch.Size([2, 3, 4])

# iTransformer 需要: (batch, stocks, factors)
# 因为它在 stocks 维度做注意力（学习股票间关系）
transposed = factor_data.transpose(1, 2)
print("转置后:", transposed.shape)  # torch.Size([2, 4, 3])

# 具体数据变化（用简化数据演示）
x = torch.tensor([
    [[1.0, 1.1, 1.2, 1.3],   # factor 0 的 4 个股票
     [2.0, 2.1, 2.2, 2.3],   # factor 1 的 4 个股票
     [3.0, 3.1, 3.2, 3.3]]   # factor 2 的 4 个股票
])  # shape: (1, 3, 4)

y = x.transpose(1, 2)
print("\n原始 (1, 3, 4) - 按因子组织:")
print(x[0])
# tensor([[1.0, 1.1, 1.2, 1.3],  # factor 0
#         [2.0, 2.1, 2.2, 2.3],  # factor 1
#         [3.0, 3.1, 3.2, 3.3]]) # factor 2

print("\n转置 (1, 4, 3) - 按股票组织:")
print(y[0])
# tensor([[1.0, 2.0, 3.0],  # stock 0 的 3 个因子
#         [1.1, 2.1, 3.1],  # stock 1 的 3 个因子
#         [1.2, 2.2, 3.2],  # stock 2 的 3 个因子
#         [1.3, 2.3, 3.3]]) # stock 3 的 3 个因子
```

**transpose vs permute**:
```python
# transpose: 只能交换两个维度
x = torch.randn(32, 10, 50)  # (batch, F, N)
y = x.transpose(1, 2)         # (batch, N, F)  交换维度1和2

# permute: 可以任意重排所有维度（更灵活）
x = torch.randn(32, 10, 50, 64)  # (batch, F, N, d_model)
y = x.permute(0, 2, 1, 3)         # (batch, N, F, d_model)
# 新维度0 = 原维度0 (batch)
# 新维度1 = 原维度2 (N)
# 新维度2 = 原维度1 (F)
# 新维度3 = 原维度3 (d_model)

# 等价的 transpose 操作（需要两步）
y_equivalent = x.transpose(1, 2)  # 只能一次交换两个维度
```

**关键理解**:
```python
# 1. transpose 不复制数据，只改变视图
x = torch.randn(3, 4)
y = x.transpose(0, 1)
x[0, 0] = 999
print(y[0, 0])  # 999！修改 x 会影响 y

# 2. 维度编号从 0 开始
# 3D 张量 (A, B, C):
#   维度0 = A
#   维度1 = B
#   维度2 = C

# 3. transpose(i, j) 交换维度 i 和维度 j
x.shape = (2, 3, 4)
x.transpose(0, 1).shape  # (3, 2, 4)  交换前两维
x.transpose(1, 2).shape  # (2, 4, 3)  交换后两维
x.transpose(0, 2).shape  # (4, 3, 2)  交换首尾维
```

**iTransformer 中的应用**:
```python
# iTransformer 的特殊之处：在 n_vars 维度做注意力
# 需要将 n_vars 放到 seq_len 位置

x = torch.randn(32, 10, 50)  # (batch, n_factors, n_vars)

# 方法1: transpose
x = x.transpose(1, 2)  # (batch, n_vars, n_factors)

# 方法2: permute（功能相同，permute更通用）
x = x.permute(0, 2, 1)  # (batch, n_vars, n_factors)

# 注意力计算需要 (seq_len, batch, d_model) 格式
x = x.transpose(0, 1)  # (n_vars, batch, n_factors)
attn_output, _ = self.attention(x, x, x)
x = x.transpose(0, 1)  # 转回 (batch, n_vars, n_factors)
```

**其他形状操作**:
```python
# 1. view / reshape: 改变形状（元素顺序不变）
x = torch.randn(32, 10)
y = x.view(8, 40)      # (8, 40)
z = x.reshape(4, 80)   # (4, 80)

# view vs reshape 区别:
# - view 要求内存连续，更快
# - reshape 总是有效，可能复制数据

# 2. squeeze / unsqueeze: 增删维度
x = torch.randn(32, 1, 10)
y = x.squeeze(1)        # (32, 10) 删除维度1
z = y.unsqueeze(1)      # (32, 1, 10) 在维度1添加

# 3. flatten: 展平
x = torch.randn(32, 10, 5)
y = x.flatten()         # (1600,) 全部展平
z = x.flatten(start_dim=1)  # (32, 50) 从维度1开始展平

# 4. expand / repeat: 复制
x = torch.randn(1, 10)
y = x.expand(32, 10)    # (32, 10) 不复制内存（view）
z = x.repeat(32, 1)     # (32, 10) 复制内存

# iTransformer 输出层示例
x = model(input)  # (batch, n_vars, d_model)
x = self.projection(x)  # (batch, n_vars, 1)
x = x.squeeze(-1)       # (batch, n_vars) 删除最后一维
```

---

## 7. 模型训练流程

### 7.1 训练模式 vs 评估模式

**`model.train()` 和 `model.eval()`**

**区别**:
```python
# 训练模式: 启用 Dropout 和 BatchNorm 的训练行为
model.train()
# - Dropout: 随机失活神经元
# - BatchNorm: 使用当前 batch 统计，更新running stats

# 评估模式: 禁用 Dropout 和 BatchNorm 的训练行为
model.eval()
# - Dropout: 不失活（所有神经元保留）
# - BatchNorm: 使用训练时保存的 running stats
```

**完整示例**:
```python
for epoch in range(n_epochs):
    # ========== 训练阶段 ==========
    model.train()  # 设置为训练模式

    train_losses = []
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        # 前向传播
        output = model(batch_x)  # Dropout 会随机失活
        loss = criterion(output, batch_y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    # ========== 验证阶段 ==========
    model.eval()  # 设置为评估模式（重要！）

    val_losses = []
    with torch.no_grad():  # 不计算梯度
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            output = model(batch_x)  # Dropout 不失活
            loss = criterion(output, batch_y)

            val_losses.append(loss.item())

    print(f'Epoch {epoch}: Train Loss = {np.mean(train_losses):.4f}, '
          f'Val Loss = {np.mean(val_losses):.4f}')
```

---

### 7.2 梯度清零 `optimizer.zero_grad()`

**为什么需要**:
```python
# PyTorch 默认会累积梯度
# 如果不清零，梯度会一直累加

# ❌ 错误示例（忘记清零）
for batch_x, batch_y in dataloader:
    output = model(batch_x)
    loss = criterion(output, batch_y)

    loss.backward()      # 梯度累加！
    optimizer.step()     # 使用累积的梯度更新
    # 结果: 梯度越来越大，训练崩溃

# ✅ 正确示例
for batch_x, batch_y in dataloader:
    output = model(batch_x)
    loss = criterion(output, batch_y)

    optimizer.zero_grad()  # 清空上一步的梯度
    loss.backward()        # 计算当前梯度
    optimizer.step()       # 更新参数
```

**梯度累积技巧**（模拟大 batch）:
```python
# 场景: 显存不够，batch_size 只能设为 8，但想要 64 的效果
accumulation_steps = 8  # 64 / 8

optimizer.zero_grad()
for i, (batch_x, batch_y) in enumerate(dataloader):
    output = model(batch_x)
    loss = criterion(output, batch_y)

    # 梯度累积
    loss = loss / accumulation_steps  # 平均
    loss.backward()  # 累加梯度

    # 每 8 步更新一次
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

---

### 7.3 反向传播 `loss.backward()`

**功能**: 自动计算所有参数的梯度

**示例**:
```python
# 前向传播
output = model(input)
loss = criterion(output, target)

# 反向传播
loss.backward()  # 自动计算 dL/dW (损失对每个参数的梯度)

# 查看梯度
for name, param in model.named_parameters():
    print(f'{name}: gradient shape = {param.grad.shape}')
```

**计算图和梯度**:
```python
# PyTorch 自动构建计算图
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2          # y = x²
z = 3 * y + 1       # z = 3y + 1 = 3x² + 1

# 反向传播
z.backward()

# 查看梯度
print(x.grad)  # dz/dx = 6x = 12.0

# 多次反向传播需要 retain_graph
y = x ** 2
y.backward(retain_graph=True)  # 第一次
y.backward()                     # 第二次（需要 retain_graph=True）
```

---

### 7.4 `torch.no_grad()` - 禁用梯度计算

**功能**: 在上下文中禁用梯度计算，节省内存和计算

**使用场景**:
```python
# 1. 验证/测试阶段
model.eval()
with torch.no_grad():
    for batch_x, batch_y in val_loader:
        output = model(batch_x)  # 不构建计算图
        loss = criterion(output, batch_y)

# 2. 推理阶段
with torch.no_grad():
    predictions = model(test_data)

# 3. 冻结某些层
for param in model.encoder.parameters():
    param.requires_grad = False  # 冻结编码器
# 只训练解码器
optimizer = torch.optim.Adam(model.decoder.parameters())
```

**性能对比**:
```python
import time

model = MyModel().to('cuda')
x = torch.randn(1000, 100).to('cuda')

# 有梯度（慢）
start = time.time()
for _ in range(100):
    y = model(x)
print(f'With grad: {time.time() - start:.2f}s')

# 无梯度（快）
start = time.time()
with torch.no_grad():
    for _ in range(100):
        y = model(x)
print(f'No grad: {time.time() - start:.2f}s')  # 快约 2-3 倍
```

---

## 8. 设备管理

### 8.1 CPU vs GPU

**选择设备**:
```python
# 方法1: 简单
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 方法2: torch.device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 方法3: 指定 GPU
device = torch.device('cuda:0')  # 第1个GPU
device = torch.device('cuda:1')  # 第2个GPU
```

**使用示例**:
```python
# 设置默认设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 移动模型
model = MyModel().to(device)

# 移动数据
for batch_x, batch_y in dataloader:
    batch_x = batch_x.to(device)
    batch_y = batch_y.to(device)

    output = model(batch_x)
    loss = criterion(output, batch_y)
```

**多GPU训练**:
```python
# 数据并行（DataParallel）
model = MyModel()
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)  # 自动分配到多个GPU
model = model.to('cuda')

# 分布式数据并行（DistributedDataParallel，更快）
# 需要更复杂的设置，参考官方文档
```

---

## 9. 模型保存与加载

### 9.1 `torch.save()` 和 `torch.load()`

**保存模型**:
```python
# 方法1: 只保存参数（推荐）
torch.save(model.state_dict(), 'model.pth')

# 方法2: 保存整个模型（不推荐，可能兼容性问题）
torch.save(model, 'model_full.pth')

# 方法3: 保存训练状态（用于恢复训练）
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')
```

**加载模型**:
```python
# 方法1: 加载参数
model = MyModel()
model.load_state_dict(torch.load('model.pth'))
model.eval()  # 设为评估模式

# 方法2: 加载整个模型
model = torch.load('model_full.pth')
model.eval()

# 方法3: 恢复训练
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']
loss = checkpoint['loss']
```

**完整训练示例（带早停和模型保存）**:
```python
best_val_loss = float('inf')
patience = 10
patience_counter = 0

for epoch in range(n_epochs):
    # 训练
    model.train()
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion)

    # 验证
    model.eval()
    val_loss = validate(model, val_loader, criterion)

    print(f'Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}')

    # 早停和保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0

        # 保存最佳模型
        torch.save(model.state_dict(), 'best_model.pth')
        print(f'Best model saved at epoch {epoch}')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch}')
            break

# 加载最佳模型用于测试
model.load_state_dict(torch.load('best_model.pth'))
model.eval()
test_loss = test(model, test_loader, criterion)
```

---

## 10. 常见技巧对比

### 10.1 过拟合 vs 欠拟合

**识别**:
```python
# 过拟合: 训练误差低，验证误差高
# Train Loss: 0.01, Val Loss: 0.50

# 欠拟合: 训练和验证误差都高
# Train Loss: 0.40, Val Loss: 0.42

# 良好拟合: 训练和验证误差都低且接近
# Train Loss: 0.05, Val Loss: 0.06
```

**解决方法**:
```python
# ===== 防止过拟合 =====

# 1. Dropout
model = nn.Sequential(
    nn.Linear(100, 50),
    nn.Dropout(0.5),  # 增大 dropout
    nn.Linear(50, 10),
)

# 2. Weight Decay (L2 正则化)
optimizer = torch.optim.Adam(
    model.parameters(),
    weight_decay=0.01,  # 增大权重衰减
)

# 3. 数据增强
# 增加训练数据的多样性

# 4. Early Stopping
# 验证误差不再下降时停止训练

# 5. 减小模型复杂度
model = SmallModel()  # 用更小的模型


# ===== 解决欠拟合 =====

# 1. 增加模型容量
model = nn.Sequential(
    nn.Linear(100, 512),  # 更大的隐藏层
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)

# 2. 训练更长时间
n_epochs = 200  # 增加 epoch

# 3. 调整学习率
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,  # 尝试更大的学习率
)

# 4. 特征工程
# 添加更多有用的特征

# 5. 减少正则化
optimizer = torch.optim.Adam(
    model.parameters(),
    weight_decay=0,  # 移除权重衰减
)
```

### 10.2 批次大小选择

**影响**:
```python
# 小 batch (8, 16, 32)
# 优点:
# - 更强的正则化效果（梯度噪声）
# - 显存占用小
# - 训练更新频繁
# 缺点:
# - 梯度估计不准
# - 训练不稳定
# - 可能无法利用并行计算

# 大 batch (128, 256, 512)
# 优点:
# - 梯度估计准确
# - 训练稳定
# - GPU 利用率高
# 缺点:
# - 显存占用大
# - 泛化能力可能下降
# - 训练更新少

# 推荐
batch_size = 64  # 折中选择，适合大多数情况
```

### 10.3 学习率调优

**学习率对训练的影响**:
```python
# 学习率太小 (1e-5)
# - 训练极慢
# - 容易陷入局部最优

# 学习率太大 (1.0)
# - 训练不稳定
# - 损失震荡甚至发散

# 学习率合适 (1e-3, 1e-4)
# - 训练稳定快速
# - 收敛到好的解

# 寻找最优学习率
# 1. 学习率范围测试（Learning Rate Range Test）
lrs = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
for lr in lrs:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_and_evaluate()

# 2. 使用学习率调度器
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5,
)

for epoch in range(n_epochs):
    train_loss = train()
    val_loss = validate()
    scheduler.step(val_loss)  # 根据验证损失调整学习率
```

---

## 总结

### 最小可运行示例

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 1. 定义数据集
class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.FloatTensor(data)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 2. 定义模型
class MyModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

# 3. 准备数据
import numpy as np
data = np.random.randn(1000, 10)
labels = np.random.randn(1000, 1)

train_dataset = MyDataset(data, labels)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 4. 初始化模型、损失、优化器
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MyModel(input_dim=10, hidden_dim=64, output_dim=1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. 训练循环
for epoch in range(10):
    model.train()
    epoch_loss = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        # 前向传播
        predictions = model(batch_x)
        loss = criterion(predictions, batch_y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f'Epoch {epoch+1}: Loss = {epoch_loss/len(train_loader):.4f}')

# 6. 保存模型
torch.save(model.state_dict(), 'model.pth')

# 7. 加载和推理
model.load_state_dict(torch.load('model.pth'))
model.eval()

with torch.no_grad():
    test_input = torch.randn(5, 10).to(device)
    predictions = model(test_input)
    print(predictions)
```

---

## 参考资源

- **PyTorch 官方文档**: https://pytorch.org/docs/
- **PyTorch 教程**: https://pytorch.org/tutorials/
- **Deep Learning with PyTorch**: https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf
- **论文**: Attention Is All You Need (Transformer 原论文)

---

**文档版本**: v1.0
**最后更新**: 2025-10-22
**适用于**: PyTorch 2.0+

