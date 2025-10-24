# 位置编码分析：iTransformer 截面因子预测

## 核心问题

**iTransformer 的位置编码是给标的（stocks）用的，不是给时间用的！**

### 场景分析

```python
# 数据结构
输入: (batch, n_factors, n_vars) = (64, 10, 50)
     - 64个时间点（batch）
     - 10个因子
     - 50个股票（标的）

转置后: (batch, n_vars, n_factors) = (64, 50, 10)
       - 每个batch有50个token（50个股票）
       - 每个token是10维向量（10个因子）

# Attention 在哪个维度？
在 n_vars（50个股票）维度做 self-attention
→ 学习股票之间的关系
→ 位置编码是给股票的，不是给时间的
```

### 标的顺序的特点

1. **顺序固定**：每个batch中，股票的顺序是固定的
   ```python
   symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', ...]  # 固定顺序
   # 每个batch都是这个顺序，不会变化
   ```

2. **顺序无意义**：股票之间没有天然的先后关系
   ```python
   # BTC 和 ETH 的顺序可以互换，不影响它们的本质关系
   # 不像文本："我爱你" vs "你爱我" 顺序很重要
   ```

3. **关系有意义**：股票之间有相关性、因果关系
   ```python
   # BTC 涨 → 山寨币可能跟涨
   # 美股科技股 → 有行业联动效应
   ```

---

## 位置编码方案对比

### 方案1: 可学习位置编码（当前实现）

```python
self.pos_embedding = nn.Parameter(torch.randn(1, n_vars, d_model))
```

**原理**：
- 为每个标的学习一个固定的向量
- 训练过程中这个向量会更新

**优点**：
- ✅ 灵活，可以学到标的间的隐含关系
- ✅ 如果标的顺序有意义（如按市值排序），可以学到这种模式
- ✅ 可以捕捉某些"位置偏好"（如第1个总是大盘币）

**缺点**：
- ❌ 增加参数：50 × 128 = 6,400个参数
- ❌ 对新标的泛化能力差（固定了50个位置）
- ❌ 如果顺序完全随机，这些参数是浪费

**适用场景**：
- 标的顺序有意义（如按市值、流动性排序）
- 标的数量固定
- 训练数据充足

---

### 方案2: 正弦余弦位置编码（Transformer原始）

```python
def get_sinusoidal_encoding(n_position, d_model):
    """
    生成正弦余弦位置编码

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    position = torch.arange(n_position).unsqueeze(1)  # (n_position, 1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
    )

    pe = torch.zeros(n_position, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度用sin
    pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度用cos

    return pe.unsqueeze(0)  # (1, n_position, d_model)
```

**原理**：
- 使用数学函数生成位置编码
- 不同位置有不同的频率组合
- 可以外推到未见过的位置

**优点**：
- ✅ 不增加可训练参数
- ✅ 泛化能力强（可以用于不同数量的标的）
- ✅ 有理论保证（相对位置信息）

**缺点**：
- ❌ 假设了位置的连续性和顺序性
- ❌ 对于金融标的，位置0和位置1之间没有"连续"的概念
- ❌ 可能不适合学习标的间的非线性关系

**适用场景**：
- 序列有明确的顺序关系（如时间序列、文本）
- 需要泛化到不同长度的序列
- 位置关系是连续的

---

### 方案3: 无位置编码

```python
# 直接删除位置编码
# self.pos_embedding = ...  # 注释掉

def forward(self, x):
    x = x.transpose(1, 2)
    x = self.factor_projection(x)
    # x = x + self.pos_embedding  # 不加位置编码
    x = self.transformer_encoder(x)
    predictions = self.output_projection(x)
    return predictions.squeeze(-1)
```

**原理**：
- Transformer 完全依赖 attention 机制
- 不提供任何位置信息

**优点**：
- ✅ 对标的顺序完全不敏感（排列不变性）
- ✅ 减少参数
- ✅ 泛化能力最强

**缺点**：
- ❌ 模型无法区分不同标的（如果因子值相同）
- ❌ 失去了学习"特定标的特征"的能力

**适用场景**：
- 标的顺序完全随机
- 只关心因子值本身，不关心是哪个标的
- 标的可互换（任意排列都等价）

---

### 方案4: 行业/属性编码（推荐用于金融）

```python
class IndustryPositionEncoding(nn.Module):
    """基于行业/属性的位置编码"""

    def __init__(self, n_industries, d_model):
        super().__init__()
        # 为每个行业学习一个编码
        self.industry_embedding = nn.Embedding(n_industries, d_model)

    def forward(self, industry_ids):
        """
        Args:
            industry_ids: (n_vars,) 每个标的的行业ID
                         例如: [0, 0, 1, 2, 1, ...]
                         0=DeFi, 1=Layer1, 2=Meme
        Returns:
            (1, n_vars, d_model) 行业编码
        """
        return self.industry_embedding(industry_ids).unsqueeze(0)

# 使用示例
# 定义每个币的行业
coin_industries = {
    'BTCUSDT': 0,   # 价值存储
    'ETHUSDT': 1,   # 智能合约平台
    'BNBUSDT': 2,   # 交易所币
    'SOLUSDT': 1,   # 智能合约平台
    'DOGEUSDT': 3,  # Meme币
    # ...
}
```

**优点**：
- ✅ 有金融意义（相同行业的币种可能有相似特征）
- ✅ 可解释性强
- ✅ 可以泛化到新币种（只要知道行业）
- ✅ 参数少（只需要行业数×d_model）

**缺点**：
- ❌ 需要额外的行业分类信息
- ❌ 行业分类可能不准确或有争议

---

### 方案5: 市值编码

```python
class MarketCapEncoding(nn.Module):
    """基于市值的连续编码"""

    def __init__(self, d_model):
        super().__init__()
        # 将市值映射到 d_model 维
        self.mcap_projection = nn.Linear(1, d_model)

    def forward(self, market_caps):
        """
        Args:
            market_caps: (n_vars,) 每个标的的市值（对数尺度）
                        例如: [log(600B), log(400B), log(80B), ...]
        Returns:
            (1, n_vars, d_model)
        """
        mcap_log = torch.log(market_caps + 1e-8).unsqueeze(-1)  # (n_vars, 1)
        encoding = self.mcap_projection(mcap_log)  # (n_vars, d_model)
        return encoding.unsqueeze(0)
```

**优点**：
- ✅ 市值是重要的金融特征
- ✅ 连续值，可以反映标的规模
- ✅ 可以随时间更新

**缺点**：
- ❌ 需要实时市值数据
- ❌ 市值变化时需要重新编码

---

### 方案6: 混合编码（最推荐）

```python
class HybridPositionEncoding(nn.Module):
    """混合多种特征的位置编码"""

    def __init__(self, n_vars, d_model, use_learnable=True, use_industry=True):
        super().__init__()

        # 1. 可学习的基础编码（捕捉未知的位置模式）
        if use_learnable:
            self.learnable_pe = nn.Parameter(torch.randn(1, n_vars, d_model // 2))

        # 2. 行业编码（显式的类别信息）
        if use_industry:
            self.industry_embedding = nn.Embedding(10, d_model // 2)  # 假设10个行业

        self.use_learnable = use_learnable
        self.use_industry = use_industry

    def forward(self, industry_ids=None):
        encodings = []

        if self.use_learnable:
            encodings.append(self.learnable_pe)

        if self.use_industry and industry_ids is not None:
            ind_enc = self.industry_embedding(industry_ids).unsqueeze(0)
            encodings.append(ind_enc)

        # 拼接不同的编码
        if len(encodings) > 1:
            return torch.cat(encodings, dim=-1)  # (1, n_vars, d_model)
        return encodings[0]
```

---

## 金融时间序列的特殊考虑

### 1. 截面预测 vs 时序预测

**iTransformer（截面预测）**：
- 预测同一时刻不同标的的相对表现
- 关注标的间的横向比较
- 位置编码帮助区分不同标的

**传统时序预测**：
- 预测单个标的的未来走势
- 关注时间上的纵向延续
- 位置编码表示时间先后

### 2. 标的顺序的金融意义

**有意义的排序**：
```python
# 按市值排序
symbols = sorted(symbols, key=lambda x: market_cap[x], reverse=True)
# → 可学习位置编码可能学到"大盘币"vs"小币"的模式

# 按行业聚类排序
symbols = sort_by_industry(symbols)
# → 相邻标的可能有相似特征
```

**无意义的排序**：
```python
# 字母顺序
symbols = sorted(symbols)  # ['AAVEUSDT', 'ADAUSDT', 'ALGOUSDT', ...]
# → 位置编码意义不大
```

---

## 实验建议

### 对比实验设计

```python
# 实验1: 可学习位置编码（基线）
model_learned = iTransformer(n_vars=50, use_pos_encoding='learned')

# 实验2: 无位置编码
model_no_pos = iTransformer(n_vars=50, use_pos_encoding=None)

# 实验3: 正弦余弦编码
model_sinusoidal = iTransformer(n_vars=50, use_pos_encoding='sinusoidal')

# 实验4: 行业编码
model_industry = iTransformer(n_vars=50, use_pos_encoding='industry')

# 对比指标
for model in [model_learned, model_no_pos, model_sinusoidal, model_industry]:
    ic, sharpe, max_dd = evaluate(model)
    print(f'{model.name}: IC={ic:.4f}, Sharpe={sharpe:.2f}, MaxDD={max_dd:.2%}')
```

### 预期结果

| 方案     | IC    | Sharpe | 参数量 | 泛化性 | 可解释性 |
| -------- | ----- | ------ | ------ | ------ | -------- |
| 可学习   | ⭐⭐⭐⭐  | ⭐⭐⭐⭐   | 高     | 中     | 低       |
| 无编码   | ⭐⭐⭐   | ⭐⭐⭐    | 最低   | 最高   | 最高     |
| 正弦余弦 | ⭐⭐    | ⭐⭐     | 低     | 高     | 中       |
| 行业编码 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐  | 中     | 高     | 最高     |

---

## 推荐方案

### 💡 对于加密货币截面预测

**推荐：混合编码（可学习 + 行业）**

原因：
1. **可学习部分**：捕捉数据中的隐含模式
2. **行业部分**：显式利用金融知识
3. **平衡**：性能和可解释性的最佳折中

### 🚀 快速验证

**建议顺序**：
1. 先尝试**无位置编码**（最简单）
2. 如果效果不佳，尝试**可学习位置编码**（当前实现）
3. 如果想提升，尝试**行业编码**
4. 最终采用**混合编码**

---

## 代码实现示例

见下一个文件：`position_encoding_variants.py`

