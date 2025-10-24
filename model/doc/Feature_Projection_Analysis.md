# 因子映射分析：是否需要将因子映射到高维空间？

## 核心问题

**当前实现**：因子数量（10维） → 映射 → 高维空间（128维）
**替代方案**：直接使用因子数量（10维），不做映射

---

## 当前实现分析

### 架构流程

```python
# 输入数据
x = (batch, n_factors, n_vars) = (64, 10, 50)
   ↓ transpose
x = (batch, n_vars, n_factors) = (64, 50, 10)
   ↓ factor_projection (nn.Linear(10, 128))
x = (batch, n_vars, d_model) = (64, 50, 128)
   ↓ Transformer (d_model=128)
   ↓ output_projection (nn.Linear(128, 1))
output = (batch, n_vars) = (64, 50)
```

### 参数量分析

```python
# 有映射（d_model=128）
factor_projection: 10 × 128 + 128 = 1,408
pos_embedding: 50 × 128 = 6,400
Transformer: ~200,000+ (主要参数)
output_projection: 128 × 1 + 1 = 129

总参数: ~208,000

# 无映射（d_model=10）
# factor_projection: 0 (删除)
pos_embedding: 50 × 10 = 500
Transformer: ~15,000+ (主要参数，大幅减少)
output_projection: 10 × 1 + 1 = 11

总参数: ~16,000 (减少92%！)
```

---

## 方案对比

### 方案1: 有因子映射（当前实现）

```python
class iTransformer(nn.Module):
    def __init__(self, n_vars, d_model=128, ...):
        super().__init__()
        # 需要映射层
        self.factor_projection = None  # 动态创建
        self.pos_embedding = nn.Parameter(torch.randn(1, n_vars, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,  # 高维特征空间
            nhead=8,
            dim_feedforward=512,
            ...
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.output_projection = nn.Linear(128, 1)

    def forward(self, x):
        # x: (batch, n_factors, n_vars) = (64, 10, 50)
        x = x.transpose(1, 2)  # (64, 50, 10)

        # 映射到高维
        if not hasattr(self, 'factor_projection'):
            n_factors = x.shape[-1]
            self.factor_projection = nn.Linear(n_factors, 128).to(x.device)
        x = self.factor_projection(x)  # (64, 50, 128)

        x = x + self.pos_embedding
        x = self.transformer_encoder(x)
        predictions = self.output_projection(x).squeeze(-1)
        return predictions
```

**优点**：
- ✅ **更强的表达能力**：128维可以编码更复杂的特征组合
- ✅ **Transformer的标准配置**：大多数成功的Transformer都用64-512维
- ✅ **Multi-head attention 更有效**：8个头，每个头16维（128/8），足够表达
- ✅ **更多的学习空间**：参数多，可以学到更复杂的模式
- ✅ **位置编码更丰富**：128维的位置向量可以编码更多信息

**缺点**：
- ❌ **参数量大**：~200K参数，需要更多训练数据
- ❌ **计算成本高**：Attention复杂度 O(n²d)，d=128较大
- ❌ **可能过拟合**：如果数据量不足，容易过拟合
- ❌ **训练时间长**：前向和反向传播都慢

---

### 方案2: 无因子映射（直接使用原始维度）

```python
class iTransformerNoProjection(nn.Module):
    def __init__(self, n_vars, n_factors=10, ...):
        super().__init__()
        # 不需要映射层，直接用 n_factors 作为 d_model
        d_model = n_factors  # 10

        self.pos_embedding = nn.Parameter(torch.randn(1, n_vars, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_factors,  # 直接使用因子维度（10）
            nhead=2,  # 只能用2个头（10不能被8整除）
            dim_feedforward=40,  # 比例缩小
            ...
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.output_projection = nn.Linear(n_factors, 1)

    def forward(self, x):
        # x: (batch, n_factors, n_vars) = (64, 10, 50)
        x = x.transpose(1, 2)  # (64, 50, 10)

        # 直接使用，不映射！
        x = x + self.pos_embedding  # (64, 50, 10)
        x = self.transformer_encoder(x)  # (64, 50, 10)
        predictions = self.output_projection(x).squeeze(-1)  # (64, 50)
        return predictions
```

**优点**：
- ✅ **参数量小**：~16K参数，减少92%
- ✅ **训练快**：前向传播和反向传播都快很多
- ✅ **不易过拟合**：参数少，正则化效果强
- ✅ **推理速度快**：部署时更高效
- ✅ **内存占用小**：适合资源受限环境

**缺点**：
- ❌ **表达能力受限**：10维特征空间可能不够表达复杂关系
- ❌ **Multi-head attention 受限**：10维只能分2个头或5个头，不够灵活
- ❌ **位置编码贫乏**：10维位置向量编码能力有限
- ❌ **特征交互受限**：Feed-forward层也很小，限制特征组合能力
- ❌ **欠拟合风险**：如果数据足够，模型容量可能不足

---

## 数学分析

### Attention 机制的维度依赖

**Multi-Head Attention 公式**：
```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

其中 d_k = d_model / n_heads
```

**维度对比**：

| 配置   | d_model | n_heads | d_k (每个头的维度) |
| ------ | ------- | ------- | ------------------ |
| 有映射 | 128     | 8       | 16                 |
| 无映射 | 10      | 2       | 5                  |

**影响**：
- `d_k` 越大，每个头能学到的关系越复杂
- `d_k=5` 太小，每个头只能学到很简单的线性关系
- `d_k=16` 比较合适，可以学到丰富的特征交互

### Feed-Forward Network

```python
# 有映射
FFN: d_model → d_ff → d_model
FFN: 128 → 512 → 128
参数: 128×512 + 512×128 ≈ 131K

# 无映射
FFN: 10 → 40 → 10
参数: 10×40 + 40×10 = 800
```

**影响**：
- FFN是Transformer学习非线性特征的关键
- 太小的FFN限制了特征组合能力

---

## 实验对比

### 理论性能预测

```python
# 场景1: 小数据集（<10K样本）
有映射: 容易过拟合，性能可能不如无映射
无映射: 正则化强，可能表现更好
推荐: 无映射 或 d_model=32

# 场景2: 中等数据集（10K-100K样本）
有映射: d_model=64-128 表现好
无映射: 可能欠拟合
推荐: d_model=64

# 场景3: 大数据集（>100K样本）
有映射: d_model=128-256 表现最好
无映射: 明显欠拟合
推荐: d_model=128-256
```

### 实际测试建议

```python
# 实验1: 基线（无映射）
model_baseline = iTransformerNoProjection(
    n_vars=50,
    n_factors=10,
    n_heads=2,
    n_layers=3,
)

# 实验2: 小映射
model_small = iTransformer(
    n_vars=50,
    d_model=32,
    n_heads=4,
    n_layers=3,
)

# 实验3: 中等映射（当前）
model_medium = iTransformer(
    n_vars=50,
    d_model=128,
    n_heads=8,
    n_layers=3,
)

# 实验4: 大映射
model_large = iTransformer(
    n_vars=50,
    d_model=256,
    n_heads=8,
    n_layers=3,
)
```

---

## 混合方案（推荐）

### 方案3: 自适应维度映射

```python
class AdaptiveiTransformer(nn.Module):
    """
    根据因子数量自适应选择 d_model

    规则：
    - 如果 n_factors < 16: d_model = n_factors (不映射)
    - 如果 16 <= n_factors < 64: d_model = 64
    - 如果 n_factors >= 64: d_model = 128
    """

    def __init__(self, n_vars, n_factors, ...):
        super().__init__()

        # 自适应选择 d_model
        if n_factors < 16:
            self.d_model = n_factors  # 直接使用
            self.use_projection = False
        elif n_factors < 64:
            self.d_model = 64
            self.use_projection = True
        else:
            self.d_model = 128
            self.use_projection = True

        # 根据是否映射决定架构
        if self.use_projection:
            self.factor_projection = nn.Linear(n_factors, self.d_model)

        # Transformer配置也自适应
        n_heads = max(2, self.d_model // 16)  # 至少2个头

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=self.d_model * 4,
            ...
        )
        ...
```

---

## 实战建议

### 对于加密货币截面预测

**数据规模估算**：
```python
# 假设配置
symbols = 50  # 50个币种
frequency = "30m"  # 30分钟
months = 12  # 12个月数据

# 样本数
samples_per_day = 48  # 24小时 / 0.5小时
total_samples = 48 × 30 × 12 = 17,280

# 数据量级：中等（10K-100K）
```

**推荐配置**：
```python
# 配置1: 平衡方案（推荐）
model = iTransformer(
    n_vars=50,
    d_model=64,  # 适中的维度
    n_heads=8,
    n_layers=2,  # 层数可以少一点
    dropout=0.2,  # 增大dropout防止过拟合
)
# 参数量: ~50K
# 训练速度: 中等
# 预期性能: 最佳

# 配置2: 轻量方案（快速验证）
model = iTransformer(
    n_vars=50,
    d_model=32,
    n_heads=4,
    n_layers=2,
    dropout=0.1,
)
# 参数量: ~13K
# 训练速度: 快
# 预期性能: 可能略逊，但足够快速验证

# 配置3: 无映射方案（极简）
model = iTransformerNoProjection(
    n_vars=50,
    n_factors=10,
    n_heads=2,
    n_layers=3,
    dropout=0.1,
)
# 参数量: ~16K
# 训练速度: 最快
# 预期性能: 作为基线，可能欠拟合
```

---

## 特殊情况分析

### 情况1: 因子数量很多（如100个因子）

```python
# 问题: 100维输入，要不要映射？

# 方案A: 不映射（d_model=100）
优点: 不增加维度，减少参数
缺点: 100维已经很大，Attention计算慢

# 方案B: 降维映射（d_model=64）
优点: 降维，加速计算，起到特征选择作用
缺点: 可能损失信息

# 推荐: 方案B（降维）
model = iTransformer(n_vars=50, d_model=64, ...)
# 100 → 64 的映射相当于特征选择/压缩
```

### 情况2: 因子数量很少（如3个因子）

```python
# 问题: 只有3个因子，要不要映射？

# 方案A: 不映射（d_model=3）
问题: 3维太小，Transformer几乎学不到东西

# 方案B: 映射到更高维（d_model=32）
优点: 给模型足够的表达空间
缺点: 参数量相对因子数变大

# 推荐: 方案B（升维）
model = iTransformer(n_vars=50, d_model=32, ...)
# 3 → 32 的映射类似特征扩展
```

---

## 总结

### 核心原则

**因子映射的作用**：
1. **维度适配**：将任意维度的因子映射到Transformer友好的维度
2. **特征增强**：通过线性变换增加特征表达能力
3. **参数共享**：不同时间点共享同一个映射矩阵

**是否需要映射的决策树**：

```
因子数量 n_factors 是多少？
├─ n_factors < 16
│  └─ 不映射或小幅映射 (d_model = n_factors or 32)
│     理由: 维度够用，避免过拟合
│
├─ 16 <= n_factors <= 64
│  └─ 适度映射 (d_model = 64)
│     理由: 平衡表达能力和效率
│
└─ n_factors > 64
   └─ 降维映射 (d_model = 64 or 128)
      理由: 降维加速，特征压缩
```

### 最终推荐

**对于你的场景（10个因子，50个标的）**：

```python
# 推荐配置（按优先级）

# 1. 快速验证 - 无映射基线
model_baseline = iTransformerNoProjection(
    n_vars=50, n_factors=10, n_heads=2, n_layers=2
)
# → 先跑这个，建立基线性能

# 2. 轻量高效 - 小映射
model_light = iTransformer(
    n_vars=50, d_model=32, n_heads=4, n_layers=2
)
# → 如果基线不够好，试这个

# 3. 标准配置 - 中等映射（当前）
model_standard = iTransformer(
    n_vars=50, d_model=64, n_heads=8, n_layers=2
)
# → 如果数据足够（>10K样本），用这个

# 4. 仅在数据量很大时（>50K样本）
model_large = iTransformer(
    n_vars=50, d_model=128, n_heads=8, n_layers=3
)
```

**实验流程**：
1. 先跑 `model_baseline`（无映射），建立性能基线
2. 再跑 `model_light`（d_model=32），看是否提升
3. 最后跑 `model_standard`（d_model=64），对比最终效果
4. 根据结果选择最优配置

---

## 参考文献

- iTransformer 原论文通常使用 d_model=512
- BERT 使用 d_model=768
- GPT-2 Small 使用 d_model=768
- Vision Transformer 使用 d_model=768

但这些都是大规模模型，你的场景更小，建议用 32-64 维。

