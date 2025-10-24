# iTransformer 截面因子预测模型 - 新手指南

## 📚 什么是深度学习？

深度学习是一种让计算机"学习"的方法，类似于人类学习：
- **传统编程**：程序员写规则 → 计算机执行
- **深度学习**：给计算机大量数据 → 它自己学会规则

例如：
- 传统方法：手工设计"如果均线上穿，就买入"
- 深度学习：给模型历史数据，它自己学会什么时候该买入

## 🎯 这个模型做什么？

**输入**：50个股票的10个技术指标（如均线、成交量等）
**输出**：每个股票未来1天的预测收益率
**用途**：做多预测收益高的股票，做空预测收益低的股票

## 🏗️ 模型架构：iTransformer

### 为什么叫"Inverted" Transformer？

传统Transformer用于文本：
```
时间1  时间2  时间3  时间4  ...
  ↓     ↓     ↓     ↓
[在时间维度做attention，学习时间模式]
```

iTransformer用于截面预测：
```
股票1  股票2  股票3  股票4  ...
  ↓     ↓     ↓     ↓
[在股票维度做attention，学习股票间关系]
```

### 核心思想：Attention机制

想象你在选股：
- 你不会只看一个股票
- 你会看：AAPL涨了，TSLA怎么样？科技股整体如何？
- **Attention就是让模型也这样"关注"相关的股票**

```
计算AAPL的预测收益时：
├─ 看TSLA（高科技相关）权重 0.8 ✓
├─ 看NVDA（芯片相关）权重 0.7 ✓
├─ 看JPM（银行不相关）权重 0.1
└─ 看XOM（能源不相关）权重 0.05
```

模型会自动学习这些权重！

## 🔧 安装依赖

```bash
pip install torch numpy pandas scipy matplotlib tqdm
```

如果有NVIDIA GPU（推荐）：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 🚀 快速开始

### 1. 最简单的运行方式

```python
cd /home/yin/code/agent/factor_tree_server/model
python itransformer_cs.py
```

就这么简单！模型会自动：
- 加载数据
- 训练模型
- 评估性能
- 保存结果

### 2. 自定义参数

```python
from model.itransformer_cs import run_itransformer_experiment

results = run_itransformer_experiment(
    symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"],  # 你的股票列表
    factors=[
        "ts_mean(@close,30)",      # 30期均线
        "ts_std(@volume,30)",       # 成交量波动
        "ts_corr(@close,@volume,20)", # 价量相关性
    ],
    start_month="202405",
    end_month="202410",
    # 模型参数（可以调整）
    d_model=128,      # 特征维度，越大越强但越慢
    n_layers=3,       # 网络层数，越多越深但可能过拟合
    batch_size=64,    # 批次大小
    n_epochs=100,     # 训练轮数
    lr=0.001,         # 学习率
)

print(f"IC: {results['ic']:.4f}")
print(f"Sharpe: {results['sharpe_ratio']:.4f}")
```

## 📊 理解输出指标

| 指标              | 含义                   | 好的值 |
| ----------------- | ---------------------- | ------ |
| **IC**            | 预测和实际收益的相关性 | > 0.05 |
| **IC IR**         | IC的稳定性             | > 0.5  |
| **Sharpe Ratio**  | 风险调整后收益         | > 2.0  |
| **Annual Return** | 年化收益率             | > 0.3  |
| **Max Drawdown**  | 最大回撤               | < -0.2 |

**举例说明**：
- IC = 0.08：预测和真实收益有8%的相关性（很好！）
- Sharpe = 2.5：每承担1单位风险，获得2.5单位收益
- Annual Return = 0.35：一年盈利35%
- Max Drawdown = -0.12：最大亏损12%

## 🎓 深度学习核心概念

### 1. 前向传播 (Forward Pass)

数据在网络中从左到右流动：
```
输入因子 → 线性层 → Transformer → 输出预测
(10维)      (128维)    (128维)     (1维)
```

### 2. 损失函数 (Loss Function)

衡量预测和真实值的差距：
```python
MSE = mean((预测收益率 - 真实收益率)^2)
```
例如：
- 预测: [0.02, -0.01, 0.03]
- 真实: [0.03, -0.02, 0.02]
- MSE = mean([(0.02-0.03)^2, (-0.01-(-0.02))^2, (0.03-0.02)^2])
     = mean([0.0001, 0.0001, 0.0001]) = 0.0001

### 3. 反向传播 (Backward Pass)

计算损失对每个参数的梯度（导数）：
```
损失 0.0001
  ↓
梯度 ← 输出层权重的梯度：-0.0012
  ↓
梯度 ← Transformer权重的梯度：[-0.003, 0.002, ...]
  ↓
梯度 ← 输入层权重的梯度：[0.001, -0.004, ...]
```

### 4. 参数更新 (Optimizer Step)

根据梯度调整参数：
```python
新权重 = 旧权重 - 学习率 × 梯度

例如：
旧权重 = 0.5
梯度 = -0.002
学习率 = 0.001

新权重 = 0.5 - 0.001 × (-0.002)
       = 0.5 + 0.000002
       = 0.500002
```

每个参数都这样更新，经过成千上万次迭代后，模型就学会了！

### 5. 为什么需要训练集、验证集、测试集？

```
全部数据
├── 训练集 (70%)：用于学习参数
│   模型在这部分数据上"练习"
│
├── 验证集 (10%)：用于调整超参数和早停
│   模型在这部分数据上"考试"，但不计入最终成绩
│   如果验证集表现不好，就停止训练（避免过拟合）
│
└── 测试集 (20%)：用于最终评估
    模型从未见过这部分数据
    这是"真实考试"，评估模型的真实能力
```

**为什么这样做？**
- 如果只用训练集：模型可能"死记硬背"（过拟合）
- 验证集帮助我们知道何时停止训练
- 测试集给出模型的真实表现

## 🛠️ 调参指南

### 模型太差？试试这些：

1. **增加模型容量**
   ```python
   d_model=256,    # 从128增加到256
   n_layers=6,     # 从3增加到6
   ```

2. **增加训练时间**
   ```python
   n_epochs=200,   # 从50增加到200
   patience=20,    # 从10增加到20（更有耐心）
   ```

3. **降低学习率**
   ```python
   lr=0.0005,      # 从0.001减少到0.0005
   ```

4. **增加数据**
   - 使用更多股票
   - 使用更长的时间范围
   - 添加更多因子

### 模型过拟合？（训练集好，测试集差）

1. **减少模型容量**
   ```python
   d_model=64,     # 从128减少到64
   n_layers=2,     # 从3减少到2
   ```

2. **增加Dropout**
   ```python
   dropout=0.2,    # 从0.1增加到0.2
   ```

3. **早点停止**
   ```python
   patience=5,     # 从10减少到5
   ```

### 训练太慢？

1. **减少batch_size**
   ```python
   batch_size=32,  # 从64减少到32（节省显存）
   ```

2. **减少数据量**
   - 使用更少的股票（先用10个试试）
   - 缩短时间范围

3. **使用GPU**
   ```python
   device="cuda"   # 而不是"cpu"
   ```

## 📈 输出文件说明

训练完成后，会生成以下文件：

```
output/itransformer_cs/
├── model.pth                    # 训练好的模型（可以加载继续使用）
├── results.json                 # 所有评估指标
├── predictions.csv              # 测试集的预测值
├── ic_series.csv               # IC时间序列
├── long_short_returns.csv      # 多空收益序列
├── train_history.csv           # 训练历史（每轮的损失）
└── analysis.png                # 4张分析图表
    ├─ 训练损失曲线
    ├─ IC时间序列
    ├─ 累计收益曲线
    └─ IC分布直方图
```

## 🎯 实战案例

### 案例1: 预测加密货币

```python
results = run_itransformer_experiment(
    symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT"],
    factors=[
        "ts_mean(@close,30)",
        "ts_std(@close,20)",
        "ts_corr(@close,@volume,20)",
        "ts_rsi(@close,14)",
    ],
    start_month="202401",
    end_month="202410",
)
```

### 案例2: 只用均线因子

```python
results = run_itransformer_experiment(
    symbols=my_symbols,
    factors=[
        "ts_mean(@close,5)",
        "ts_mean(@close,10)",
        "ts_mean(@close,20)",
        "ts_mean(@close,60)",
    ],
    start_month="202405",
    end_month="202410",
)
```

## ❓ 常见问题

### Q: 为什么要标准化？
A: 不同因子的量纲不同（价格可能是1000，成交量可能是10亿）。标准化让所有因子在同一尺度上，模型更容易学习。

### Q: 什么是过拟合？
A: 模型在训练集上表现很好，但在测试集上很差。就像学生死记硬背考题，换个题目就不会了。

### Q: GPU和CPU有什么区别？
A: GPU并行计算能力强，训练速度快10-100倍。但GPU需要单独购买，CPU电脑自带但慢。

### Q: 为什么训练损失下降，验证损失上升？
A: 这是过拟合的信号！模型开始"死记硬背"训练数据。早停机制会在这时停止训练。

### Q: 可以用这个模型实盘交易吗？
A: 建议先用历史数据充分验证！实盘前考虑：
   - 交易成本（手续费、滑点）
   - 流动性（能否成交）
   - 模型衰减（市场会变化）

## 📚 进阶学习资源

1. **Transformer原理**：
   - "Attention is All You Need" 论文
   - 李沐《动手学深度学习》

2. **PyTorch教程**：
   - PyTorch官方教程
   - Fast.ai课程

3. **量化金融**：
   - 《量化投资：以Python为工具》
   - Alphalens因子分析库

## 🤝 贡献与反馈

如果你有任何问题或建议，欢迎：
- 提交Issue
- 发起Pull Request
- 联系作者

---

**祝你训练顺利！🚀**

