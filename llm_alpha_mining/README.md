# LLM-Powered MCTS Alpha Mining Framework

基于大语言模型和蒙特卡洛树搜索的全自动Alpha因子挖掘框架，灵感来源于清华大学2025年发表的论文 "Navigating the Alpha Jungle"。

## 🎯 核心特性

### 1. **全自动因子挖掘**
- ✅ **无需手动输入种子**：LLM基于金融理论自动生成初始种子
- ✅ **批量探索**：自动生成多个种子，探索不同的因子假设
- ✅ **MCTS优化**：对每个种子进行蒙特卡洛树搜索优化
- ✅ **智能去重**：自动去除重复因子，保留最佳版本

### 2. **金融理论驱动的种子生成**
基于7大金融理论自动生成因子种子：
1. **Momentum & Mean Reversion** - 动量与均值回归
2. **Order Flow & Liquidity** - 订单流与流动性
3. **Volatility & Risk** - 波动率与风险
4. **Market Microstructure** - 市场微观结构
5. **Statistical Arbitrage** - 统计套利
6. **Volume-Price Relationship** - 量价关系
7. **Multi-timeframe Analysis** - 多时间框架分析

### 3. **MCTS智能搜索**
- UCT（Upper Confidence Bound for Trees）选择策略
- 动态预算分配：发现突破性因子时自动增加搜索预算
- 多维度定向优化（IC、ICIR、Long-Short收益、多样性）
- 频繁子树避免（FSA）机制

### 4. **完整的DSL支持**
- 85+个时间序列、横截面、统计算子
- 100+个预计算衍生字段
- 加密货币市场特有字段（订单流、规模分桶等）
- 自动验证和错误修正

---

## 🚀 快速开始

### 安装依赖
```bash
pip install -r requirements.txt
```

### 自动挖掘模式（推荐）

这是**论文中描述的核心工作流程**：框架自动生成种子并优化。

```bash
# 基础自动挖掘：生成10个种子，每个优化30次迭代
python -m llm_alpha_mining.main --mode auto

# 高级自动挖掘：更多种子和迭代
python -m llm_alpha_mining.main --mode auto \
  --num-seeds 20 \
  --iters-per-seed 50 \
  --init-budget 5 \
  --budget-inc 2 \
  --top-k 100 \
  --output results/mining_$(date +%Y%m%d_%H%M%S).json \
  --verbose
```

### 手动模式（可选）

如果你有特定的种子想要测试：

```bash
# 使用自定义种子
python -m llm_alpha_mining.main --mode manual \
  --seed "@price_ret_30 * sign(@amt_imb_30)" \
  --iters 50 \
  --output results/manual_run.json
```

---

## 📋 完整参数说明

### 模式选择
```bash
--mode {auto,manual}  # 挖掘模式（默认：auto）
```

### 自动模式参数
```bash
--num-seeds N         # 生成种子数量（默认：10）
--iters-per-seed N    # 每个种子的MCTS迭代次数（默认：30）
--top-k N             # 返回top-k因子（默认：50）
```

### 手动模式参数
```bash
--seed FORMULA        # 初始种子公式（manual模式必需）
--iters N             # MCTS迭代次数（默认：50）
```

### 通用参数
```bash
--init-budget N       # 初始迭代预算（默认：3）
--budget-inc N        # 发现突破时的预算增量（默认：1）
--uct-c FLOAT         # UCT探索常数（默认：1.0）
--output PATH         # 输出JSON文件路径
--log-dir PATH        # 日志目录（默认：logs）
--verbose             # 详细日志模式
```

---

## 💡 工作流程

### 自动挖掘流程（论文核心）

```
1. 初始化
   └─ 创建LlmMctsMiner实例

2. 循环生成种子（重复num_seeds次）
   ├─ 2.1 LLM基于金融理论生成种子
   │      - 选择一个金融理论（动量、订单流等）
   │      - 生成相应的初始公式
   │      - 验证和自动修正
   │
   ├─ 2.2 MCTS优化种子（iterations_per_seed次）
   │      ├─ Selection: UCT选择最优节点
   │      ├─ Expansion: LLM定向改进公式
   │      ├─ Evaluation: 回测计算多维度指标
   │      ├─ Backpropagation: 更新Q值和访问次数
   │      └─ Dynamic Budget: 突破时增加预算
   │
   └─ 2.3 收集该种子的所有优化结果

3. 聚合与去重
   ├─ 合并所有种子的结果
   ├─ 按公式去重（保留最佳）
   └─ 按score排序

4. 返回Top-K因子
```

### 单次MCTS优化流程

```
Root (seed)
    │
    ├─ Iteration 1
    │   ├─ 选择目标维度（如：ic）
    │   ├─ LLM生成改进公式
    │   ├─ 验证 & 禁用子树检查
    │   ├─ 回测评估
    │   └─ 反向传播Q值
    │
    ├─ Iteration 2
    │   ├─ UCT选择最优路径
    │   ├─ 选择目标维度（如：icir）
    │   ├─ LLM生成改进公式
    │   └─ ...
    │
    └─ ...直到预算耗尽或达到最大迭代次数
```

---

## 📊 输出格式

### JSON结构
```json
{
  "config": {
    "mode": "auto",
    "num_seeds": 10,
    "iterations_per_seed": 30,
    "init_budget": 3,
    "budget_inc": 1,
    "uct_c": 1.0,
    "top_k": 50
  },
  "results": [
    {
      "formula": "ts_zscore(@amt_imb_30, 60) * sign(@price_ret_10)",
      "ic": 0.0456,
      "icir": 1.234,
      "long_short_mean": 0.0012,
      "rankic": 0.0423,
      "rankicir": 1.156,
      "turnover": 0.35,
      "stability": 0.89,
      "diversity": 0.76,
      "score": 0.523,
      "visits": 15
    },
    // ... more factors
  ],
  "summary": {
    "total_formulas": 342,
    "best_score": 0.523,
    "best_formula": "ts_zscore(@amt_imb_30, 60) * sign(@price_ret_10)"
  }
}
```

### 日志输出
```
INFO | 🚀 Starting Automated Alpha Mining
INFO | Configuration:
INFO |   - Seeds to generate: 10
INFO |   - Iterations per seed: 30
INFO | ================================================================================
INFO | 🌱 Seed 1/10
INFO | Generating novel seed formula from financial theory...
INFO | Generated seed candidate (attempt 1): ts_rank(@amt_imb_30, 60)
INFO | ✓ Valid seed generated: ts_rank(@amt_imb_30, 60)
INFO | Starting MCTS search with seed: ts_rank(@amt_imb_30, 60)
INFO | Root evaluation - IC: 0.0234, ICIR: 0.8912, LS: 0.0005, Score: 0.3421
INFO | === Iteration 1/30, Budget: 3 ===
INFO | Target dimension: icir
INFO | Generated formula: ts_zscore(ts_rank(@amt_imb_30, 60), 30)
INFO | Child evaluation - IC: 0.0345, ICIR: 1.1234, Score: 0.4523
INFO | 🎯 Breakthrough! New max score: 0.4523, budget +1
INFO | ...
INFO | ✓ Seed 1 completed: 45 factors, best score: 0.5234
INFO | ================================================================================
INFO | 📊 Mining Summary
INFO | Successful seeds: 9/10
INFO | Total factors evaluated: 387
INFO | Unique factors: 342
INFO | Best factor: ts_zscore(@amt_imb_30, 60) * sign(@price_ret_10)
INFO | ✅ Automated Alpha Mining Completed
```

---

## 🎨 使用示例

### 示例1：快速探索
```bash
# 快速生成5个种子，每个探索20次
python -m llm_alpha_mining.main --mode auto \
  --num-seeds 5 \
  --iters-per-seed 20
```

### 示例2：深度挖掘
```bash
# 生成30个种子，每个深度探索100次
python -m llm_alpha_mining.main --mode auto \
  --num-seeds 30 \
  --iters-per-seed 100 \
  --init-budget 10 \
  --budget-inc 3 \
  --top-k 200 \
  --output results/deep_mining.json \
  --verbose
```

### 示例3：批量实验
```bash
#!/bin/bash
# 运行多次实验，探索不同的参数组合

for budget in 3 5 10; do
  for uct in 0.5 1.0 1.5; do
    python -m llm_alpha_mining.main --mode auto \
      --num-seeds 10 \
      --iters-per-seed 30 \
      --init-budget $budget \
      --uct-c $uct \
      --output "results/budget${budget}_uct${uct}.json"
  done
done
```

### 示例4：Python API使用
```python
from llm_alpha_mining import LlmMctsMiner

# 创建挖掘器
miner = LlmMctsMiner(uct_c=1.0)

# 自动挖掘
results = miner.mine(
    num_seeds=10,
    iterations_per_seed=30,
    init_budget=3,
    budget_inc=1,
    top_k=50
)

# 查看结果
best = results[0]
print(f"Best factor: {best['formula']}")
print(f"Score: {best['score']:.4f}")
print(f"IC: {best['ic']:.4f}")
print(f"ICIR: {best['icir']:.4f}")

# 或者手动指定种子
results = miner.search(
    seed="@price_ret_30 * sign(@amt_imb_30)",
    iterations=50,
    init_budget=5,
    budget_inc=2
)
```

---

## 📈 评估指标

框架计算以下多维度指标：

| 指标                | 说明                              | 优化目标                 |
| ------------------- | --------------------------------- | ------------------------ |
| **IC**              | Information Coefficient，预测能力 | 越大越好（>0.03为优秀）  |
| **ICIR**            | IC Information Ratio，稳定性      | 越大越好（>1.0为优秀）   |
| **Long-Short Mean** | 多空组合平均收益                  | 越大越好（>0.001为优秀） |
| **RankIC**          | 基于排序的IC                      | 越大越好                 |
| **RankICIR**        | 基于排序的ICIR                    | 越大越好                 |
| **Turnover**        | 换手率                            | 越小越好（<0.5为优秀）   |
| **Stability**       | 稳定性评分                        | 越大越好（>0.8为优秀）   |
| **Diversity**       | 与现有因子的正交性                | 越大越好（>0.6为优秀）   |
| **Score**           | 综合评分（加权平均）              | 越大越好                 |

综合评分公式（可在`scoring.py`中自定义）：
```python
score = (
    w_ic * ic +
    w_icir * icir +
    w_ls * long_short_mean +
    w_div * diversity -
    w_turn * turnover
)
```

---

## 🔧 配置

### LLM配置（settings.py）
```python
LLM_API_BASE = "http://localhost:11434/v1"  # Ollama/vLLM端点
LLM_MODEL = "qwen2.5:14b"                   # 模型名称
LLM_TEMPERATURE = 0.7                        # 温度参数
LLM_MAX_TOKENS = 512                         # 最大token数
```

支持任何兼容OpenAI API的服务（Ollama、vLLM、OpenAI等）。

### 回测配置（config.py）
```python
cs_symbols = ["BTCUSDT", "ETHUSDT", ...]
factor_start_month = "202301"
factor_end_month = "202412"
frequency = "1h"
ret_frequency = "4h"
```

### 评分权重（scoring.py）
```python
def aggregate_score(metrics: Dict[str, float]) -> float:
    ic = metrics.get("ic", 0.0)
    icir = metrics.get("icir", 0.0)
    ls = metrics.get("long_short_mean", 0.0)
    div = metrics.get("diversity", 1.0)
    turn = metrics.get("turnover", 0.5)

    # 自定义权重
    score = (
        2.0 * ic +
        1.5 * icir +
        1000.0 * ls +
        0.5 * div -
        0.3 * turn
    )
    return score
```

---

## 🎓 核心算法

### 种子生成算法
```python
def generate_seed():
    # 1. LLM基于金融理论生成初始公式
    prompt = "Generate a factor based on [Momentum/OrderFlow/...]"
    formula = llm.chat(prompt)

    # 2. 提取纯公式
    extracted = extract_formula_from_llm_output(formula)

    # 3. 自动修正
    corrected = auto_correct_formula(extracted)

    # 4. 验证
    is_valid = validate_formula(corrected)

    # 5. 重试机制（最多5次）
    if not is_valid:
        retry()

    return corrected
```

### MCTS算法
```python
def search(seed):
    root = Node(seed)
    evaluate(root)

    for iteration in range(max_iterations):
        # Selection: UCT选择
        node = select_best_uct(root)

        # Expansion: 定向改进
        dimension = pick_weakest_dimension(node)
        improved = llm_refine(node.formula, dimension)

        # Validation
        if is_forbidden(improved) or is_duplicate(improved):
            continue

        child = Node(improved)
        node.add_child(child)

        # Evaluation
        evaluate(child)

        # Backpropagation
        reward = child.q_value
        for n in path:
            n.visits += 1
            n.q_value = max(n.q_value, reward)

        # Dynamic Budget
        if child.q_value > max_score:
            max_score = child.q_value
            budget += budget_inc  # 奖励突破

    return collect_all_nodes(root)
```

---

## 📚 DSL语法参考

### 时间序列算子（核心）
```python
ts_diff(x, d)       # d期差分
ts_ret(x, d)        # d期收益率
ts_mean(x, d)       # d期均值
ts_std(x, d)        # d期标准差
ts_zscore(x, d)     # Z-score标准化
ts_rank(x, d)       # 排名归一化[0,1]
ts_mom(x, d)        # 动量: x/mean(x,d)
ts_ema(x, d)        # 指数移动平均
ts_corr(x, y, d)    # 滚动相关性
ts_rsi(x, d)        # 相对强弱指标
```

### 可用字段（必须使用@前缀）
```python
# 价格
@open, @high, @low, @close, @vwap

# 成交量
@volume, @amount, @count

# 订单流
@buy_amt, @sell_amt, @amt_imb, @cnt_imb

# 预计算动量
@price_ret_30, @price_mom_60, @vwap_pos_30

# 大单特征
@huge_amt_rt_10, @large_cnt_rt_30, @huge_amt_imb_30
```

完整DSL文档见项目根目录的`Cursor Rules`。

---

## 🛠️ 故障排除

### LLM连接失败
```bash
# 检查LLM服务
curl http://localhost:11434/v1/models

# 修改settings.py中的API地址
```

### 种子生成失败
- 检查LLM是否正常运行
- 增加温度参数（更多创造性）
- 检查prompt是否完整

### 评估失败
- 检查回测配置（config.py）
- 确保数据文件存在
- 查看日志中的详细错误

### 无有效因子
- 增加种子数量（--num-seeds）
- 增加每个种子的迭代次数
- 调整UCT参数（--uct-c）
- 检查评分权重是否合理

---

## 🚀 性能优化建议

1. **并行化**：修改evaluator.py启用`parallel=True`
2. **缓存**：避免重复评估相同公式
3. **批量生成**：LLM一次生成多个候选
4. **GPU加速**：使用GPU进行回测计算
5. **分布式**：多机并行运行不同种子

---

## 📖 论文参考

本框架完整实现了论文中的核心算法：

**Navigating the Alpha Jungle: An LLM-Powered MCTS Framework for Formulaic Factor Mining**
- 作者：清华大学团队
- 发表：2025年5月
- 核心创新：
  1. **自动种子生成**：基于金融理论的种子生成（本次实现）
  2. **MCTS优化**：智能搜索与定向改进
  3. **FSA机制**：频繁子树避免
  4. **多维度反馈**：针对性优化不同维度
  5. **动态预算**：突破时奖励更多探索

---

## 📝 更新日志

### v2.0 (2025-10-16)
- ✅ 添加全自动挖掘模式（`mine`方法）
- ✅ 实现基于金融理论的种子生成
- ✅ 支持auto/manual双模式CLI
- ✅ 完整实现论文核心工作流程
- ✅ 添加批量种子探索和去重

### v1.0 (2025-10-15)
- ✅ 基础MCTS框架
- ✅ LLM定向改进
- ✅ 多维度评估
- ✅ FSA机制
- ✅ 动态预算分配

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

本项目遵循项目根目录的许可证。

---

**🎯 开始使用：**
```bash
# 一键启动自动挖掘
python -m llm_alpha_mining.main --mode auto --verbose
```
