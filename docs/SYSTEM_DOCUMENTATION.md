# 加密货币大模型因子挖掘系统 (Factor Tree Server)

## 完整技术文档

---

## 目录

1. [系统概述](#1-系统概述)
2. [系统架构](#2-系统架构)
3. [核心模块详解](#3-核心模块详解)
4. [因子表达式DSL语法](#4-因子表达式dsl语法)
5. [基础数据字段](#5-基础数据字段)
6. [算子体系](#6-算子体系)
7. [因子回测引擎](#7-因子回测引擎)
8. [LLM因子挖掘系统](#8-llm因子挖掘系统)
9. [MCTS自动搜索引擎](#9-mcts自动搜索引擎)
10. [遗传编程因子发现](#10-遗传编程因子发现)
11. [MCP服务接口](#11-mcp服务接口)
12. [配置与部署](#12-配置与部署)
13. [使用指南](#13-使用指南)
14. [模型预测系统](#14-模型预测系统)
15. [实盘系统验证](#15-实盘系统验证)

---

## 1. 系统概述

### 1.1 项目简介

**Factor Tree Server** 是一个专为加密货币市场设计的**大模型驱动量化因子挖掘系统**。系统结合了：

- **大语言模型 (LLM)** 生成因子表达式
- **蒙特卡洛树搜索 (MCTS)** 自动优化因子
- **遗传编程 (GP)** 进化搜索算法
- **高性能因子计算引擎** (factor_tree_py)
- **MCP协议服务** 提供标准化接口

### 1.2 核心能力

| 能力           | 描述                                    |
| -------------- | --------------------------------------- |
| **因子生成**   | 基于LLM理解金融逻辑，自动生成因子表达式 |
| **因子回测**   | 支持时序(CTA)和截面(CS)两种回测模式     |
| **自动优化**   | MCTS + 树状搜索迭代改进因子性能         |
| **多标的支持** | 支持Binance/OKX等交易所多币种数据       |
| **性能评估**   | Sharpe、IC、ICIR、年化收益等全方位指标  |

### 1.3 技术栈

```
├── Python 3.10+
├── factor_tree_py      # C++编写的高性能因子计算引擎
├── LangChain           # LLM调用框架
├── FastMCP             # MCP协议服务框架
├── Pandas/NumPy        # 数据处理
├── Matplotlib          # 可视化
└── DeepSeek/GPT        # 大语言模型
```

---

## 2. 系统架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Factor Tree Server                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   MCP Server │    │  LLM Mining  │    │    MCTS      │                   │
│  │   (main.py)  │    │   Module     │    │   Engine     │                   │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘                   │
│         │                   │                   │                            │
│         ▼                   ▼                   ▼                            │
│  ┌─────────────────────────────────────────────────────────────┐            │
│  │                    因子回测引擎                               │            │
│  │  ┌─────────────────┐          ┌─────────────────┐           │            │
│  │  │ feature_bt_ts   │          │ feature_bt_cs   │           │            │
│  │  │ (时序CTA回测)    │          │ (截面CS回测)     │           │            │
│  │  └────────┬────────┘          └────────┬────────┘           │            │
│  └───────────┼────────────────────────────┼────────────────────┘            │
│              │                            │                                  │
│              ▼                            ▼                                  │
│  ┌─────────────────────────────────────────────────────────────┐            │
│  │                   factor_tree_py (C++)                       │            │
│  │              高性能因子表达式解析与计算引擎                     │            │
│  └─────────────────────────────────────────────────────────────┘            │
│              │                                                               │
│              ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐            │
│  │                      数据层                                   │            │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │            │
│  │  │ trades_field │  │    K线数据    │  │   symbols    │       │            │
│  │  │  (逐笔聚合)   │  │   (OHLCV)    │  │   (标的列表)  │       │            │
│  │  └──────────────┘  └──────────────┘  └──────────────┘       │            │
│  └─────────────────────────────────────────────────────────────┘            │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 目录结构

```
factor_tree_server/
├── main.py                     # MCP服务入口
├── config.py                   # 全局配置
├── start_server.sh             # 服务启动脚本
│
├── feature_bt_ts.py            # 时序因子回测引擎
├── feature_bt_cs.py            # 截面因子回测引擎
│
├── mcts.py                     # MCTS自动因子搜索
├── mcts_improved.py            # 改进版MCTS
├── gp_learn.py                 # 遗传编程因子发现
│
├── llm_alpha_mining/           # LLM因子挖掘模块
│   ├── optimizer.py            # 树状优化器
│   ├── llm_client.py           # LLM客户端
│   ├── mcp_client.py           # MCP回测客户端
│   ├── mcts_engine.py          # LLM+MCTS引擎
│   ├── tree_node.py            # 因子树节点
│   ├── prompts.py              # Prompt模板
│   └── settings.py             # LLM配置
│
├── load_data/                  # 数据加载模块
│   ├── trades_field_loader.py  # 逐笔聚合数据加载
│   ├── kline_loader.py         # K线数据加载
│   └── factor_loader.py        # 因子数据加载
│
├── util/                       # 工具模块
│   ├── evaluate.py             # 评估指标计算
│   ├── factor_helper.py        # 因子辅助函数
│   ├── helper.py               # 通用工具
│   └── math.py                 # 数学函数
│
├── dump_data/                  # 数据导出模块
├── features/                   # 因子存储
├── symbols/                    # 标的配置
├── output/                     # 输出目录
└── logs/                       # 日志目录
```

---

## 3. 核心模块详解

### 3.1 MCP服务模块 (main.py)

MCP (Model Context Protocol) 服务是系统的对外接口，基于 FastMCP 框架构建。

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("factor_tree_server")

@mcp.tool(
    name="evaluate_crossection_factor",
    description="计算单个截面因子指标"
)
def evaluate_crossection_factor(expression: str, reason: str) -> dict:
    """
    截面因子评估接口

    Args:
        expression: 因子表达式，如 "ts_rank(@close, 20)"
        reason: 因子逻辑说明

    Returns:
        dict: 包含sharpe_ratio, ic, icir等指标
    """
    return evaluate_cs_factor(...)
```

**支持的MCP工具**:
- `evaluate_crossection_factor`: 截面因子回测
- `evaluate_timeserise_factor`: 时序因子回测
- `evaluate_timeserise_factors`: 批量时序因子回测

### 3.2 配置模块 (config.py)

集中管理所有系统配置：

```python
# 数据路径配置
diskdir = "/media/yin/Fanxiang7702TB1"
datadir = f"{diskdir}/crypto_data"
repositorydir = "/home/yin/code/quant/factor_tree_server"

# 回测参数
frequency = "1m"           # 数据频率
ret_frequency = "2h"       # 预测周期
factor_start_month = "202405"
factor_end_month = "202503"

# 目标标的
symbols = ["BTCUSDT", "ETHUSDT"]

# 因子窗口限制
valid_frequencies = [5, 10, 20, 30, 60, 240, 1440, 10080, 40320]

# 质量阈值
min_sharpe = 2.0
correlation_threshold = 0.3
```

---

## 4. 因子表达式DSL语法

### 4.1 语法规则

系统使用自定义DSL (Domain Specific Language) 描述因子表达式：

```
表达式 ::= 字段 | 常量 | 算子(参数列表)
字段   ::= @字段名
算子   ::= 算子名(表达式 [, 表达式]* [, 窗口参数])
```

### 4.2 表达式示例

```python
# 简单字段引用
"@close"

# 时序算子
"ts_mean(@close, 30)"                    # 30期收盘价均值
"ts_zscore(@volume, 60)"                 # 60期成交量Z-score

# 组合表达式
"ts_mean(@close, 30) - ts_mean(@close, 60)"  # 双均线差
"ts_rank(ts_ret(@close, 20), 120)"           # 动量排名

# 复杂嵌套
"ts_corr(ts_ret(@close, 5), ts_sum(@volume, 5), 30)"  # 量价相关性

# 中缀运算
"(@close - ts_mean(@close, 20)) / ts_std(@close, 20)"  # 等价于ts_zscore
```

### 4.3 衍生字段自动展开

系统支持预定义的衍生字段，会自动展开为基础表达式：

```python
FIELD_MAP = {
    "@vwap": "@amount/@volume",
    "@ret_oc": "(@close/@open-1)",
    "@amt_imb": "imbalance(@buy_amt,@sell_amt)",
    "@price_ret_30": "ts_ret(@close,30)",
    "@highlow_60": "((@close-ts_min(@low,60))/(ts_max(@high,60)-ts_min(@low,60))-0.5)",
    # ... 100+ 预定义字段
}
```

---

## 5. 基础数据字段

### 5.1 价格字段

| 字段     | 说明                                 |
| -------- | ------------------------------------ |
| `@open`  | 期间开盘价（首笔交易价格）           |
| `@high`  | 期间最高价                           |
| `@low`   | 期间最低价                           |
| `@close` | 期间收盘价（末笔交易价格）           |
| `@vwap`  | 成交量加权平均价 = @amount / @volume |
| `@twap`  | 时间加权平均价                       |

### 5.2 成交量额字段

| 字段      | 说明                 |
| --------- | -------------------- |
| `@volume` | 期间总成交量（币数） |
| `@amount` | 期间总成交额（USDT） |
| `@count`  | 期间总交易笔数       |

### 5.3 买卖分解字段

| 字段        | 说明                                |
| ----------- | ----------------------------------- |
| `@buy_cnt`  | 主动买入笔数 (is_buyer_maker=False) |
| `@sell_cnt` | 主动卖出笔数 (is_buyer_maker=True)  |
| `@buy_vol`  | 主动买入成交量                      |
| `@sell_vol` | 主动卖出成交量                      |
| `@buy_amt`  | 主动买入成交额                      |
| `@sell_amt` | 主动卖出成交额                      |

### 5.4 订单流不平衡字段

| 字段       | 计算公式                | 说明                       |
| ---------- | ----------------------- | -------------------------- |
| `@amt_imb` | (买额-卖额)/(买额+卖额) | 成交额不平衡度，范围[-1,1] |
| `@vol_imb` | (买量-卖量)/(买量+卖量) | 成交量不平衡度             |
| `@cnt_imb` | (买笔-卖笔)/(买笔+卖笔) | 笔数不平衡度               |
| `@pin`     | \|vol_imb\| / (1 + tps) | 知情交易概率               |

### 5.5 分桶字段 (按成交额分位数)

分桶边界: `[0, 0.30, 0.90, 0.99, 1.0]` → 标签: `small, mid, large, huge`

每个桶的字段：
```
@{bucket}_cnt      - 该桶交易笔数
@{bucket}_vol      - 该桶成交量
@{bucket}_amt      - 该桶成交额
@{bucket}_buy_cnt  - 该桶主动买入笔数
@{bucket}_sell_cnt - 该桶主动卖出笔数
@{bucket}_buy_amt  - 该桶主动买入成交额
@{bucket}_sell_amt - 该桶主动卖出成交额
@{bucket}_amt_imb  - 该桶成交额不平衡度
```

### 5.6 预计算衍生字段

**价格动量系列**:
```
@price_ret_5/10/30/60/120    - ts_ret(@close, window)
@price_mom_5/10/30/60/120    - @close/ts_mean(@close, window) - 1
@vwap_pos_5/10/30/60         - @close/ts_mean(@vwap, window) - 1
```

**订单流系列**:
```
@amt_imb_5/10/30/60          - 累积订单流不平衡
@huge_amt_imb_5/10/30/60     - 大单累积买卖不平衡
@huge_amt_rt_5/10/30         - 大单成交额占比
```

---

## 6. 算子体系

### 6.1 时序统计算子 (ts_前缀)

| 算子            | 参数           | 说明           |
| --------------- | -------------- | -------------- |
| `ts_mean(x, w)` | x:序列, w:窗口 | 滑动窗口均值   |
| `ts_std(x, w)`  | x:序列, w:窗口 | 滑动窗口标准差 |
| `ts_sum(x, w)`  | x:序列, w:窗口 | 滑动窗口总和   |
| `ts_min(x, w)`  | x:序列, w:窗口 | 滑动窗口最小值 |
| `ts_max(x, w)`  | x:序列, w:窗口 | 滑动窗口最大值 |
| `ts_ema(x, w)`  | x:序列, w:窗口 | 指数移动平均   |

### 6.2 时序变换算子

| 算子              | 计算公式          | 说明             |
| ----------------- | ----------------- | ---------------- |
| `ts_delay(x, d)`  | x[t-d]            | 延迟d期          |
| `ts_diff(x, d)`   | x[t] - x[t-d]     | d期差分          |
| `ts_ret(x, d)`    | x[t]/x[t-d] - 1   | d期收益率        |
| `ts_mom(x, w)`    | x / ts_mean(x, w) | 动量指标         |
| `ts_zscore(x, w)` | (x - mean) / std  | Z-score标准化    |
| `ts_rank(x, w)`   | rank(x) / w       | 百分位排名 [0,1] |
| `ts_demean(x, w)` | x - ts_mean(x, w) | 去均值           |

### 6.3 高阶统计算子

| 算子                  | 说明                               |
| --------------------- | ---------------------------------- |
| `ts_skew(x, w)`       | 偏度，衡量分布偏斜程度             |
| `ts_kurt(x, w)`       | 峰度，衡量分布尖峭程度             |
| `ts_accelerate(x, w)` | 加速度 = x[t] - 2*x[t-w] + x[t-2w] |
| `ts_rsi(x, w)`        | 相对强弱指标                       |
| `ts_autocorr(x, w)`   | 自相关系数                         |

### 6.4 双变量算子

| 算子                    | 说明             |
| ----------------------- | ---------------- |
| `ts_corr(x, y, w)`      | Pearson相关系数  |
| `ts_rankcorr(x, y, w)`  | Spearman相关系数 |
| `ts_cov(x, y, w)`       | 协方差           |
| `ts_wmean(x, y, w)`     | y加权的x均值     |
| `ts_ols_beta(x, y, w)`  | 线性回归斜率     |
| `ts_ols_alpha(x, y, w)` | 线性回归截距     |

### 6.5 元素运算

```python
# 四则运算
add(x, y), subtract(x, y), multiply(x, y), divide(x, y)
# 等价于: x + y, x - y, x * y, x / y

# 比较运算
greater(x, y)  # x > y 返回1，否则0
less(x, y)     # x < y 返回1，否则0

# 条件运算
if(condition, x, y)  # condition > 0 返回x，否则y

# 数学函数
abs(x), sign(x), minus(x), sqrt(x), power2(x)
log1p(x), expm1(x), symlog1p(x)
relu(x)  # max(0, x)

# 不平衡度计算
imbalance(x, y)  # (x-y)/(|x|+|y|)
```

### 6.6 窗口参数限制

系统只允许以下窗口大小：

```python
valid_windows = [5, 10, 20, 30, 60, 120]  # 短周期
# 长周期仅用于支撑/阻力位计算
long_windows = [10080, 40320]  # 一周、一月
```

---

## 7. 因子回测引擎

### 7.1 截面因子回测 (feature_bt_cs.py)

截面回测评估因子在同一时刻对多个标的的预测能力。

**核心类**: `CrossSectionEvaluator`

**回测流程**:
```
1. 加载多标的数据
2. 计算因子值 → FactorTree引擎
3. 截面排名 → cs_rank标准化
4. 分组构建 → 10分组
5. 多空组合 → 做多Top10%，做空Bottom10%
6. 收益计算 → 逐期收益
7. 指标评估 → Sharpe, IC, ICIR, 年化收益等
```

**核心函数**:
```python
def evaluate_cs_factor(
    expression: str,              # 因子表达式
    reason: str,                  # 因子逻辑说明
    symbols_file_path: str,       # 标的列表文件
    start_month: str,             # 开始月份 YYYYMM
    end_month: str,               # 结束月份 YYYYMM
    frequency: str = "5m",        # 数据频率
    ret_frequency: str = "15m",   # 预测周期
    seg_num: int = 10,            # 分组数量
    delay_month: int = 3,         # 标的上市延迟筛选
    parallel: bool = True,        # 是否并行计算
    if_draw: bool = True,         # 是否绘制图表
    force_bt: bool = True,        # 是否强制回测
) -> dict
```

**返回指标**:
```python
{
    "sharpe_ratio": 2.5,          # 夏普比率
    "annual_return": 0.35,        # 年化收益率
    "ic": 0.03,                   # IC均值
    "rankic": 0.05,               # RankIC均值
    "icir": 0.8,                  # IC信息比率
    "rankicir": 1.2,              # RankIC信息比率
    "max_drawdown": -0.15,        # 最大回撤
    "calmar_ratio": 2.3,          # 卡玛比率
    "turnover_rate": 0.6,         # 换手率
    "long_short_mean": 0.002,     # 多空组合平均收益
    "seg_returns": [...],         # 各分组平均收益
}
```

### 7.2 时序因子回测 (feature_bt_ts.py)

时序回测评估单一标的的CTA策略表现。

**回测流程**:
```
1. 加载单标的数据
2. 计算因子值
3. 信号归一化 → Z-score
4. 仓位生成 → 因子值即仓位
5. 收益计算
6. 指标评估
```

**核心函数**:
```python
def evaluate_timeseries_factor(
    symbols: list[str],           # 标的列表
    expression: str,              # 因子表达式
    reason: str,                  # 因子逻辑
    ret_frequency: str,           # 预测周期
    start_month: str,
    end_month: str,
    frequency: str = "1m",
    leverage: float = 1.0,        # 杠杆倍数
    trade_mode: str = "both",     # long/short/both
) -> dict
```

### 7.3 因子计算引擎 (factor_tree_py)

底层使用C++编写的高性能因子计算库：

```python
import factor_tree_py as ft

# 解析表达式
parsed = ft.FactorTree.parse_expression("ts_mean(@close, 30)")
input_cols = ft.FactorTree.get_input_names(parsed)  # ["close"]

# 创建计算树
factor_tree = ft.FactorTree(num_symbols=1)
factor_tree.create_tree(parsed)

# 逐行计算
for _, row in df.iterrows():
    data = {"close": np.array([row["close"]], dtype=np.float64)}
    factor_value = factor_tree.update(data)
```

---

## 8. LLM因子挖掘系统

### 8.1 系统架构

```
llm_alpha_mining/
├── optimizer.py      # 主优化器 - 树状因子探索
├── llm_client.py     # LLM API封装
├── mcp_client.py     # 因子回测调用
├── tree_node.py      # 因子树节点结构
├── mcts_engine.py    # MCTS+LLM引擎
├── prompts.py        # Prompt模板
└── settings.py       # 配置
```

### 8.2 SimpleFactorOptimizer

基于树状结构的因子优化器：

```python
class SimpleFactorOptimizer:
    """
    因子优化流程:
    1. generate_root_factor() - LLM生成根因子
    2. optimize_factor() - 迭代优化
       - improve_return: 提升收益
       - improve_stability: 提升稳定性
       - improve_turnover: 降低换手率
    3. explore_tree() - 深度优先探索
    """

    def __init__(self, custom_prompt: str = ""):
        self.llm_client = LLMClient()
        self.mcp_client = MCPClient()
        self.trees: List[FactorTree] = []
```

**因子质量判定**:
```python
def is_quality_factor(sharpe: float, ar: float, turnover_rate: float) -> bool:
    return (
        abs(sharpe) > 2.0 and          # Sharpe绝对值 > 2
        abs(ar) > 1.0 and              # 年化收益绝对值 > 1
        turnover_rate < 0.85           # 换手率 < 85%
    )
```

### 8.3 LLM客户端

```python
class LLMClient:
    """基于LangChain的LLM客户端"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.openai_model,  # deepseek-reasoner
            openai_api_base=settings.openai_base_url,
            temperature=settings.llm_temperature,
        )

    def chat_with_tools(self, system: str, user: str, tools: List) -> Dict:
        """调用LLM生成因子"""
        pass
```

### 8.4 Prompt模板

**系统Prompt核心要点**:
```python
SYSTEM_PROMPT = """
你是世界顶尖量化因子研究基金经理...

要求：
- 表达式适度简短，避免过长嵌套
- 多用(+-*/)，方便观察因子结构
- 注意字段之间的量纲是否一致
- 不要使用截面算子(cs_*)
- 窗口大小只能是: [5, 10, 20, 30, 60, 120]

评估方式：
通过截面排名，取头部和尾部等权做多做空...
"""
```

**工具定义**:
```python
FACTOR_GENERATION_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_factors",
        "parameters": {
            "factors": [{
                "expression": "因子表达式",
                "reasoning": "因子逻辑说明"
            }]
        }
    }
}
```

### 8.5 树节点结构

```python
@dataclass
class TreeNode:
    node_id: int
    depth: int
    expression: str
    reasoning: str
    optimization_direction: str  # "root", "improve_return", etc.

    # 回测结果
    sharpe: float = 0.0
    ar: float = 0.0
    turnover_rate: float = 0.0
    is_quality: bool = False

    # 树结构
    parent: Optional[TreeNode] = None
    children: List[TreeNode] = field(default_factory=list)
```

---

## 9. MCTS自动搜索引擎

### 9.1 因子搜索空间

```python
class FactorGenerator:
    """因子表达式生成器"""

    # 基础字段
    base_fields = ["@close", "@volume", "@amount", "@count", ...]

    # 一元算子
    unary_operators = ["ts_mean", "ts_std", "ts_zscore", "ts_rank", ...]

    # 二元算子
    binary_operators = ["ts_corr", "ts_cov", "imbalance", ...]

    # 窗口参数
    cta_windows = [5, 10, 20, 30, 60, 240, 1440]
```

### 9.2 MCTS算法流程

```python
class FactorNode:
    """MCTS节点"""
    expression: str
    eval_metric: float
    visits: int
    total_reward: float
    children: list

    def ucb_score(self, exploration_weight=1.414):
        """UCB1选择策略"""
        exploitation = self.total_reward / self.visits
        exploration = exploration_weight * sqrt(log(parent.visits) / self.visits)
        return exploitation + exploration
```

**搜索过程**:
```
1. Selection - UCB选择最优路径
2. Expansion - 生成新的因子表达式
3. Simulation - 回测评估
4. Backpropagation - 更新节点统计
```

### 9.3 LLM-MCTS混合引擎

```python
class LlmMctsMiner:
    """LLM增强的MCTS因子挖掘"""

    def search(self, seed: str, iterations: int = 50):
        """
        1. LLM生成种子因子
        2. MCTS探索优化
        3. 多样性奖励
        4. 动态预算分配
        """
        root = Node(formula=seed)

        for it in range(iterations):
            # 选择
            node = self._select(root)

            # LLM精炼
            target_dim = self._pick_dimension(node)  # ic/icir/diversity
            improved = self._refine(node.formula, target_dim)

            # 评估
            self._evaluate_and_score(child, existing_vecs)

            # 反向传播
            self._backpropagate(path, reward)
```

---

## 10. 遗传编程因子发现

### 10.1 GPLearn集成

```python
class FactorTreeGPLearn:
    """
    结合factor_tree和gplearn的自动因子生成器
    """

    def __init__(
        self,
        population_size=50,        # 种群大小
        generations=3,             # 进化代数
        tournament_size=7,         # 锦标赛大小
        stopping_criteria=0.01,    # 停止准则
        init_depth=(1, 3),         # 初始深度
        parsimony_coefficient=0.001,  # 简约系数
    ):
        self.feature_names = [
            "close", "volume", "amount", "vwap",
            "buy_vol", "sell_vol", "amt_imb",
            "large_amt_imb", "ret_rv", ...
        ]
```

### 10.2 自定义适应度函数

```python
def custom_fitness(y, y_pred, weights):
    """
    以Sharpe比率作为适应度
    """
    # 计算因子与收益的相关性
    correlation = np.corrcoef(y_pred, y)[0, 1]

    # 计算稳定性
    rolling_corr = pd.Series(y_pred).rolling(100).corr(pd.Series(y))
    stability = rolling_corr.mean() / (rolling_corr.std() + 1e-6)

    return correlation * stability
```

---

## 11. MCP服务接口

### 11.1 服务配置

`.vscode/mcp.json`:
```json
{
    "servers": {
        "factor_tree_server": {
            "type": "stdio",
            "command": "bash",
            "args": ["/home/yin/code/agent/factor_tree_server/start_server.sh"]
        }
    }
}
```

### 11.2 启动脚本

```bash
#!/bin/bash
source /home/yin/anaconda3/etc/profile.d/conda.sh
conda activate factor
python /home/yin/code/agent/factor_tree_server/main.py
```

### 11.3 API接口

**截面因子评估**:
```
Tool: evaluate_crossection_factor
Input:
  - expression: string  # 因子表达式
  - reason: string      # 因子逻辑说明
Output:
  - sharpe_ratio: float
  - annual_return: float
  - ic: float
  - rankic: float
  - icir: float
  - max_drawdown: float
  - turnover_rate: float
  - ...
```

**时序因子评估**:
```
Tool: evaluate_timeserise_factor
Input:
  - expression: string
  - reason: string
  - ret_frequency: string  # 预测周期，如"30m"
Output:
  - sharpe_ratio: float
  - bps_return: float
  - annualized_return: float
  - ...
```

---

## 12. 配置与部署

### 12.1 环境要求

```yaml
# env.yml
name: factor
dependencies:
  - python=3.10
  - pandas
  - numpy
  - matplotlib
  - langchain
  - langchain-openai
  - mcp
  - pyarrow
```

### 12.2 数据目录结构

```
/media/yin/Fanxiang7702TB1/crypto_data/
├── binance/
│   └── futures/
│       ├── klines/          # K线数据
│       │   └── 1m/
│       │       └── YYYYMM/
│       │           └── BTCUSDT.parquet
│       └── trades/
│           └── field/       # 逐笔聚合数据
│               └── 1m/
│                   └── YYYYMM/
│                       └── BTCUSDT.parquet
└── okx/
    └── ...
```

### 12.3 LLM配置

```python
# settings.py
class Settings:
    openai_base_url = "https://api.deepseek.com"
    openai_api_key = "sk-xxx"
    openai_model = "deepseek-reasoner"
    llm_temperature = 1.5

    # 因子质量阈值
    min_sharpe_threshold = 2.0
    min_ar_threshold = 1.0
    max_turnover_rate_threshold = 0.85

    # 生成设置
    num_candidates_per_generation = 2
    max_tree_depth = 4
```

---

## 13. 使用指南

### 13.1 直接调用回测

```python
from feature_bt_cs import evaluate_cs_factor
import config

result = evaluate_cs_factor(
    expression="ts_rank(ts_ret(@close, 20), 60)",
    reason="20期动量在60期内的排名",
    symbols_file_path=config.binance_symbols_file_path,
    start_month="202401",
    end_month="202412",
    frequency="5m",
    ret_frequency="15m",
    parallel=True,
    if_draw=True,
)

print(f"Sharpe: {result['sharpe_ratio']:.2f}")
print(f"IC: {result['ic']:.4f}")
print(f"年化收益: {result['annual_return']:.2%}")
```

### 13.2 启动MCP服务

```bash
# 启动服务
./start_server.sh

# 或直接运行
conda activate factor
python main.py
```

### 13.3 LLM因子挖掘

```python
from llm_alpha_mining.optimizer import SimpleFactorOptimizer

optimizer = SimpleFactorOptimizer(
    custom_prompt="请重点关注大单订单流不平衡指标"
)

# 生成根因子
root = optimizer.generate_root_factor()

# 迭代优化
for direction in ["improve_return", "improve_stability", "improve_turnover"]:
    child = optimizer.optimize_factor(root, direction)
    if child and child.is_quality:
        print(f"发现优质因子: {child.expression}")
```

### 13.4 MCTS搜索

```python
from mcts import FactorMCTS

mcts = FactorMCTS(
    exploration_weight=1.414,
    max_depth=5,
)

# 运行搜索
best_factors = mcts.search(
    iterations=100,
    target_sharpe=2.5,
)

for factor in best_factors:
    print(f"{factor['expression']}: Sharpe={factor['sharpe']:.2f}")
```

### 13.5 保存优质因子

```python
from feature_bt_ts import save_factors
import config

# 保存回测结果
save_factors(
    high_value_file=config.saved_factors_cs,  # 优质因子
    all_file=config.all_factors_cs,           # 所有因子
    clean_file=True,                          # 清理临时文件
)
```

---

## 14. 模型预测系统

系统除了因子挖掘外，还提供了完整的**截面预测模型**，将挖掘到的因子作为特征输入，使用机器学习/深度学习模型预测各标的的未来收益率。

### 14.1 模型架构概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                    截面预测模型系统                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  输入: (T, F, N) = (时间点, 因子数, 标的数)                          │
│        例如: (10000, 50, 100) 表示1万个时间点，50个因子，100个标的     │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                    数据预处理                                   │  │
│  │  1. 截面标准化 (zscore / rank)                                 │  │
│  │  2. 收益率计算 (ret_frequency周期)                             │  │
│  │  3. 训练/验证/测试集划分                                        │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                              │                                       │
│              ┌───────────────┼───────────────┐                      │
│              ▼               ▼               ▼                      │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐                 │
│  │   LightGBM   │ │     MLP      │ │  Transformer │                 │
│  │   (lgbm_cs)  │ │   (mlp_cs)   │ │(itransformer)│                 │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘                 │
│         │                │                │                          │
│         └────────────────┼────────────────┘                          │
│                          ▼                                           │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                    评估与回测                                   │  │
│  │  预测值作为因子 → 截面排名 → 分组构建 → 多空组合                  │  │
│  │  指标: IC, RankIC, ICIR, Sharpe, 年化收益, 最大回撤             │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                      │
│  输出: (T, N) = 每个时间点每个标的的预测收益率                        │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 14.2 LightGBM 截面预测模型 (lgbm_cs.py)

LightGBM 是基于梯度提升树的模型，具有训练速度快、不需要GPU、特征重要性可解释等优点。

#### 核心思想

```
数据流：
输入: (T, F, N) = (时间点数, 因子数, 标的数)
     ↓ reshape
     (T*N, F) - 每个样本是一个标的在某个时间点的因子向量
     ↓ LightGBM训练/预测
     (T*N,) ↓ reshape
输出: (T, N) - 每个时间点每个标的的预测收益率
```

#### 模型特点

| 特点         | 说明                       |
| ------------ | -------------------------- |
| **训练效率** | CPU即可训练，速度快        |
| **可解释性** | 提供特征重要性排序         |
| **鲁棒性**   | 对缺失值和异常值鲁棒       |
| **非线性**   | 自动捕获因子间的非线性交互 |

#### 核心参数

```python
lgbm_params = {
    "objective": "regression",      # 回归任务
    "metric": "l2",                 # MSE损失
    "boosting_type": "gbdt",        # 梯度提升
    "num_leaves": 31,               # 叶子节点数
    "learning_rate": 0.05,          # 学习率
    "feature_fraction": 0.9,        # 特征采样比例
    "bagging_fraction": 0.8,        # 样本采样比例
    "bagging_freq": 5,              # 采样频率
    "reg_alpha": 0.1,               # L1正则化
    "reg_lambda": 0.1,              # L2正则化
}
```

#### 使用示例

```python
from model.lgbm_cs import run_lgbm_experiment

results = run_lgbm_experiment(
    symbols=symbols,                # 标的列表
    factors=factors,                # 因子表达式列表
    start_month="202401",
    end_month="202412",
    frequency="30m",                # 数据频率
    ret_frequency="1d",             # 预测周期
    lgbm_params=lgbm_params,
    n_estimators=100,               # 最大迭代次数
    early_stopping_rounds=10,       # 早停轮数
    train_size=0.5,                 # 训练集比例
    val_size=0.1,                   # 验证集比例
    seg_num=10,                     # 分组数量
    norm_func="rank",               # 截面标准化方法
    trade_mode="both",              # long/short/both
)

print(f"IC: {results['ic']:.4f}")
print(f"Sharpe: {results['sharpe_ratio']:.4f}")
```

### 14.3 MLP 截面预测模型 (mlp_cs.py)

MLP (多层感知机) 是神经网络基线模型，用于：
1. 建立深度学习性能基线
2. 验证数据预处理流程
3. 对比树模型和神经网络

#### 模型架构

```python
class SimpleMLP(nn.Module):
    """
    支持多层堆叠的MLP模型

    架构选项：
    - 无隐藏层：n_factors → 1  (最简单线性模型)
    - 单层隐藏层：n_factors → hidden_dim → 1
    - 多层隐藏层：n_factors → hidden_dim → ... → 1
    """

    def forward(self, x):
        # 输入: (batch, n_factors, n_vars) = (64, 50, 100)
        # 转置: (batch, n_vars, n_factors) = (64, 100, 50)
        # 每个标的独立预测
        # 输出: (batch, n_vars) = (64, 100)
```

#### 损失函数选择

系统提供三种损失函数：

```python
# 1. MSE损失（默认）
loss_func = "mse"

# 2. IC损失 - 直接优化截面相关性
loss_func = "ic_loss"
# 公式: -mean(corr(pred, target))

# 3. WPCC损失 - 加权Pearson相关系数（多空策略优化）
loss_func = "wpcc_loss"
# 权重分布: U型曲线，头尾高权重，中间低权重
# 适合多空策略：关注能否准确预测极端收益
```

#### 使用示例

```python
from model.mlp_cs import run_mlp_experiment

results = run_mlp_experiment(
    symbols=symbols,
    factors=factors,
    start_month="202401",
    end_month="202412",
    frequency="30m",
    ret_frequency="1d",
    hidden_dim=128,                 # 隐藏层维度 (None=纯线性)
    n_layers=2,                     # 隐藏层数量
    dropout=0.1,                    # Dropout比例
    n_epochs=100,                   # 训练轮数
    lr=0.001,                       # 学习率
    batch_size=64,                  # 批大小
    patience=10,                    # 早停耐心值
    loss_func="wpcc_loss",          # 损失函数
    device="cuda",                  # 计算设备
)
```

### 14.4 其他模型支持

系统还支持多种深度学习模型：

| 模型文件             | 模型类型     | 说明                               |
| -------------------- | ------------ | ---------------------------------- |
| `itransformer_cs.py` | iTransformer | 逆转的Transformer，将标的作为token |
| `lstm_cs.py`         | LSTM         | 循环神经网络，捕获时序依赖         |
| `resnet_cs.py`       | ResNet       | 残差网络                           |
| `model_cs.py`        | 四分支集成   | 噪声增强的四分支集成模型           |
| `timesnet_cs.py`     | TimesNet     | 时间序列专用网络                   |
| `informer_cs.py`     | Informer     | 长序列预测Transformer              |

### 14.5 数据加载器

统一的数据加载接口 (`model/util/model_dataloader_upgrade.py`)：

```python
from model.util.model_dataloader_upgrade import prepare_cs_model_data

data = prepare_cs_model_data(
    symbols=symbols,
    factors=factors,
    start_month="202401",
    end_month="202412",
    frequency="30m",
    parallel=True,           # 并行加载
    force_recache=False,     # 是否忽略缓存
)

factor_data = data["factor_data"]   # (T, F, N) 因子数据
close_df = data["close_df"]         # (T, N) 收盘价
timestamps = data["timestamps"]     # 时间戳列表
```

### 14.6 截面标准化方法

两种标准化方法对比：

```python
# 1. Z-score标准化
def zscore_normalize(x, axis=1):
    x_mean = np.nanmean(x, axis=axis, keepdims=True)
    x_std = np.nanstd(x, axis=axis, keepdims=True)
    return (x - x_mean) / x_std

# 2. Rank标准化 (推荐)
def rank_normalize(x, axis=1):
    ranks = np.argsort(np.argsort(x, axis=axis), axis=axis)
    n_valid = np.sum(~np.isnan(x), axis=axis, keepdims=True)
    return ranks / (n_valid - 1)  # 归一化到 [0, 1]
```

**Rank标准化的优势**：
- IC提升明显，比RankIC还高
- MLP收益明显提升
- 对异常值更鲁棒

### 14.7 实盘预测器

训练好的模型可以部署到实盘：

```python
# LightGBM 预测器
from realtrade.predictor.lgbm_predictor import LGBMPredictor

predictor = LGBMPredictor()
predictor.load_model(model_path="output/lgbm_cs")

predictions = predictor.predict(
    normalized_factors=factors,     # (n_factors, n_symbols)
    factor_expressions=expressions, # 因子表达式列表
    symbols=symbols,                # 标的列表
)

# MLP 预测器
from realtrade.predictor.mlp_predictor import MLPPredictor

predictor = MLPPredictor()
predictor.load_model(
    model_path="output/mlp_cs",
    config={"hidden_dim": 128, "n_layers": 2}
)
```

### 14.8 模型输出文件

训练完成后，模型目录包含：

```
output/lgbm_cs/
├── model.txt                       # LightGBM模型文件
├── model_config.json               # 模型配置
├── factor_idx_dict.json            # 因子→索引映射
├── symbol_idx_dict.json            # 标的→索引映射
├── feature_importance.csv          # 特征重要性排序
├── predictions.csv                 # 预测结果
├── ic_series.csv                   # IC时间序列
├── rankic_series.csv               # RankIC时间序列
├── long_short_returns.csv          # 多空收益序列
├── comprehensive_analysis.png      # 综合分析图
├── training_analysis.png           # 训练分析图
└── symbol_selection_stats/         # 标的选中频率统计
```

### 14.9 模型对比实验结论

| 模型           | IC        | RankIC    | Sharpe  | 年化收益 | 训练时间   |
| -------------- | --------- | --------- | ------- | -------- | ---------- |
| LightGBM       | 0.03-0.05 | 0.04-0.06 | 2.0-3.0 | 30%-50%  | 快 (CPU)   |
| MLP (无隐藏层) | 0.02-0.04 | 0.03-0.05 | 1.5-2.5 | 20%-40%  | 中等       |
| MLP (多层)     | 0.03-0.05 | 0.04-0.06 | 2.0-3.0 | 30%-50%  | 中等 (GPU) |
| iTransformer   | 0.04-0.06 | 0.05-0.07 | 2.5-3.5 | 40%-60%  | 慢 (GPU)   |

**建议**：
- 快速验证：使用LightGBM
- 生产部署：LightGBM + MLP集成
- 研究实验：尝试Transformer类模型

---

## 15. 实盘系统验证

### 15.1 系统概述

实盘交易系统位于 `realtrade/` 目录，是一个**高度解耦的自动化交易系统**，支持：

- **多交易所**：Binance、OKX
- **多模型**：LightGBM、MLP
- **WebSocket实时数据**：低延迟行情订阅
- **自动调仓**：根据模型预测自动执行

### 15.2 系统架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RealtimeTradingSystem                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌────────────────┐    ┌────────────────┐    ┌────────────────┐             │
│  │  DataCollector │───▶│ FieldAggregator│───▶│FactorTreeManager│            │
│  │  (数据采集)     │    │  (字段聚合)     │    │   (因子计算)    │             │
│  └───────┬────────┘    └────────────────┘    └───────┬────────┘             │
│          │                                           │                       │
│          ▼                                           ▼                       │
│  ┌────────────────┐    ┌────────────────┐    ┌────────────────┐             │
│  │ MarketDataSource│   │CrossSectionNorm│───▶│SignalGenerator │             │
│  │  (行情数据源)   │    │  (截面标准化)   │    │  (信号生成)    │             │
│  └────────────────┘    └────────────────┘    └───────┬────────┘             │
│                                                      │                       │
│                                                      ▼                       │
│  ┌────────────────┐    ┌────────────────┐    ┌────────────────┐             │
│  │  OrderExecutor │◀───│  OrderManager  │◀───│PositionManager │             │
│  │  (订单执行器)   │    │   (订单管理)    │    │   (仓位管理)    │             │
│  └────────────────┘    └────────────────┘    └────────────────┘             │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 15.3 核心模块

#### 15.3.1 数据采集器 (DataCollector)

```python
class DataCollector:
    """
    从交易所WebSocket采集实时trades数据
    - 维护固定时间窗口的缓冲区
    - 支持批量订阅（避免连接风暴）
    - 自动重连机制
    """
    def __init__(self, symbols, market_data_source, buffer_minutes=35):
        self.trade_buffers = {symbol: deque() for symbol in symbols}

    async def start(self):
        # 批量订阅trades和book_ticker
        for batch in batched(symbols, batch_size=10):
            await subscribe_batch(batch)
            await asyncio.sleep(0.5)  # 批次间延迟
```

#### 15.3.2 字段聚合器 (FieldAggregator)

```python
class FieldAggregator:
    """
    将原始trades聚合为118个基础字段
    - 使用BucketThresholdLoader动态加载分桶阈值
    - 输出与回测时完全一致的字段格式
    """
    def aggregate_period(self, symbol, trades, period_start) -> pl.DataFrame:
        # 聚合逐笔交易为基础字段
        pass
```

#### 15.3.3 因子树管理器 (FactorTreeManager)

```python
class FactorTreeManager:
    """
    管理因子计算的状态
    - 使用factor_tree_py C++引擎
    - 支持状态保存/加载（用于warmup恢复）
    - 使用MD5哈希作为状态文件名
    """
    def __init__(self, factor_expressions, symbols, state_dir):
        self.factor_trees = {
            expr: ft.FactorTree(len(symbols)) for expr in factor_expressions
        }
        self._load_states()  # 加载历史状态

    def compute_all_factors(self, latest_fields) -> np.ndarray:
        # 返回shape (n_factors, n_symbols)的因子矩阵
        pass
```

#### 15.3.4 信号生成器 (SignalGenerator)

```python
class SignalGenerator:
    """
    使用预测器接口生成交易信号
    - 支持LGBM和MLP预测器
    - 输入：标准化后的因子矩阵
    - 输出：预测收益率向量
    """
    def generate_signals(self, normalized_factors) -> np.ndarray:
        return self.predictor.predict(
            normalized_factors,
            self.factor_expressions,
            self.symbols
        )
```

#### 15.3.5 仓位管理器 (PositionManager)

```python
class PositionManager:
    """
    根据预测排名计算目标仓位
    - 将symbol按预测值分为seg_num组
    - 做多最高组，做空最低组
    """
    def __init__(self, seg_num=20, long_segments=[19], short_segments=[0]):
        pass

    def calculate_target_positions(self, predictions, symbols) -> Dict[str, float]:
        # 返回 {symbol: position_ratio}
        # 正数做多，负数做空，0平仓
        pass
```

#### 15.3.6 订单管理器 (OrderManager)

```python
class OrderManager:
    """
    执行调仓订单
    - 支持限价单（maker only）和市价单
    - 自动重试机制
    - 超时处理策略（ignore/market）
    """
    def __init__(self, order_executor, symbol_info_manager, total_capital,
                 use_limit_order=True, use_maker_only=True,
                 limit_order_timeout=30, order_retry_num=3):
        pass

    async def execute_rebalance(self, target_positions, current_positions):
        # 并发处理所有symbol的调仓
        pass
```

### 15.4 工厂模式

系统使用工厂模式实现组件解耦：

```python
# 行情数据源工厂
class MarketDataSourceFactory:
    @staticmethod
    def create(source_type: str, testnet=False) -> IMarketDataSource:
        if source_type == "binance":
            return BinanceMarketDataSource(testnet=testnet)
        elif source_type == "okx":
            return OKXMarketDataSource(testnet=testnet)

# 订单执行器工厂
class OrderExecutorFactory:
    @staticmethod
    def create(executor_type: str, testnet=False) -> IOrderExecutor:
        if executor_type == "binance":
            return BinanceWSOrderExecutor(testnet=testnet)
        elif executor_type == "okx":
            return OKXWSOrderExecutor(testnet=testnet)

# 预测器工厂
class PredictorFactory:
    @staticmethod
    def create(model_type: str) -> IPredictor:
        if model_type == "lgbm":
            return LGBMPredictor()
        elif model_type == "mlp":
            return MLPPredictor()
```

### 15.5 主循环流程

```python
async def _process_period(self, period_start, period_end, cycle_start):
    """单周期处理流程（8个步骤）"""

    # 1. 收集trades数据
    period_trades = collect_trades_for_period(period_start, period_end)

    # 2. 聚合字段（118个基础字段）
    latest_fields = aggregate_fields(period_trades)

    # 3. 计算因子（使用factor_tree_py）
    factor_matrix = factor_tree_manager.compute_all_factors(latest_fields)

    # 4. 截面标准化（zscore或rank）
    normalized_factors = normalizer.normalize_factors(factor_matrix)

    # 5. 生成信号（模型预测）
    predictions = signal_generator.generate_signals(normalized_factors)

    # 6. Warmup检查
    if not warmup_manager.can_trade():
        return  # 等待warmup完成

    # 7. 计算目标仓位
    target_positions = position_manager.calculate_target_positions(predictions)

    # 8. 执行调仓
    orders = await order_manager.execute_rebalance(target_positions, current_positions)
```

### 15.6 配置文件

`config/realtrade.json` 示例：

```json
{
    "market_data_source": "binance",
    "order_executor": "binance",
    "testnet": false,

    "model_type": "lgbm",
    "model_path": "output/model/lgbm_cs/baseline_30m",

    "period_minutes": 30,
    "buffer_minutes": 35,
    "warmup_rounds": 30,
    "stabilization_minutes": 30,

    "seg_num": 20,
    "long_segments": [19],
    "short_segments": [0],

    "total_capital": 10000.0,
    "use_limit_order": true,
    "use_maker_only": true,
    "limit_order_timeout": 10,
    "order_retry_num": 3,
    "order_timeout": "ignore",

    "state_dir": "cache/factor_tree_states",
    "bucket_threshold_file": "config/bucket_thresholds.json",

    "api_key": "your_api_key",
    "api_secret": "your_api_secret",
    "http_proxy": "http://127.0.0.1:7890"
}
```

### 15.7 配置参数说明

| 参数                | 类型   | 说明                                    |
| ------------------- | ------ | --------------------------------------- |
| market_data_source  | string | 行情数据源：binance/okx                 |
| order_executor      | string | 订单执行器：binance/okx                 |
| testnet             | bool   | 是否使用测试网                          |
| model_type          | string | 预测模型：lgbm/mlp                      |
| model_path          | string | 模型文件目录                            |
| period_minutes      | int    | 交易周期（分钟）                        |
| warmup_rounds       | int    | Warmup周期数（自动分析或手动指定）      |
| seg_num             | int    | 分组数量（用于多空选股）                |
| long_segments       | list   | 做多的分组ID（最后一组=19）             |
| short_segments      | list   | 做空的分组ID（第一组=0）                |
| total_capital       | float  | 总资金量（USDT）                        |
| use_limit_order     | bool   | 是否使用限价单                          |
| use_maker_only      | bool   | 是否只做maker（PostOnly）               |
| limit_order_timeout | int    | 限价单超时时间（秒）                    |
| order_retry_num     | int    | 订单失败重试次数                        |
| order_timeout       | string | 超时处理：ignore（忽略）/market（市价） |

### 15.8 启动命令

```bash
# 使用默认配置
python -m realtrade.main

# 指定配置文件
python -m realtrade.main --config config/realtrade_okx.json

# 设置日志级别
python -m realtrade.main --log-level DEBUG --log-file logs/realtrade.log
```

### 15.9 接口定义

#### IMarketDataSource（行情数据源接口）

```python
class IMarketDataSource(ABC):
    @abstractmethod
    async def connect(self, symbols: List[str]): pass

    @abstractmethod
    async def subscribe_trades(self, symbol: str) -> asyncio.Queue: pass

    @abstractmethod
    async def subscribe_book_ticker(self, symbol: str) -> asyncio.Queue: pass

    @abstractmethod
    def get_best_price(self, symbol: str) -> Tuple[float, float]: pass
```

#### IOrderExecutor（订单执行器接口）

```python
class IOrderExecutor(ABC):
    @abstractmethod
    async def initialize(self, api_key, api_secret, **kwargs): pass

    @abstractmethod
    async def place_order(self, symbol, side, quantity, price=None,
                         order_type=OrderType.LIMIT) -> Order: pass

    @abstractmethod
    async def cancel_order(self, symbol, order_id) -> bool: pass

    @abstractmethod
    async def get_positions(self) -> Dict[str, float]: pass
```

#### IPredictor（预测器接口）

```python
class IPredictor(ABC):
    @abstractmethod
    def load_model(self, model_path: str, model_config: dict): pass

    @abstractmethod
    def predict(self, factors: np.ndarray, factor_names: List[str],
               symbols: List[str]) -> np.ndarray: pass

    @abstractmethod
    def get_model_info(self) -> dict: pass
```

### 15.10 Warmup机制

```python
class WarmupManager:
    """
    管理系统warmup状态
    - 因子计算需要历史数据积累
    - 自动分析因子表达式计算所需周期数
    """
    def __init__(self, warmup_periods: int):
        self.warmup_periods = warmup_periods
        self.completed_periods = 0

    def can_trade(self) -> bool:
        return self.completed_periods >= self.warmup_periods

def analyze_warmup_requirements(factor_expressions: List[str]) -> int:
    """
    自动分析因子表达式，计算所需warmup周期数
    - 解析ts_*算子的window参数
    - 返回最大window值
    """
    max_window = 1
    for expr in factor_expressions:
        # 解析表达式中的window参数
        windows = extract_windows(expr)
        max_window = max(max_window, max(windows))
    return max_window
```

### 15.11 目录结构

```
realtrade/
├── __init__.py
├── main.py                 # 启动入口
├── system.py               # RealtimeTradingSystem主类
├── factory.py              # 工厂类（组件创建）
├── core/                   # 核心数据类型
│   ├── data_types.py       # Trade, Order, BookTicker等
│   ├── normalizer.py       # CrossSectionNormalizer
│   ├── symbol_info_manager.py  # Symbol交易规则管理
│   ├── time_aligner.py     # 时间对齐工具
│   └── bucket_threshold.py # 分桶阈值加载器
├── market/                 # 行情数据源
│   ├── base.py             # IMarketDataSource接口
│   ├── binance.py          # Binance实现
│   └── okx.py              # OKX实现
├── executor/               # 订单执行器
│   ├── base.py             # IOrderExecutor接口
│   ├── binance_ws.py       # Binance WebSocket实现
│   └── okx_ws.py           # OKX WebSocket实现
├── predictor/              # 预测器
│   ├── base.py             # IPredictor接口
│   ├── lgbm_predictor.py   # LightGBM预测器
│   └── mlp_predictor.py    # MLP预测器
└── modules/                # 功能模块
    ├── data_collector.py   # 数据采集
    ├── field_aggregator.py # 字段聚合
    ├── factor_tree_manager.py  # 因子计算
    ├── signal_generator.py # 信号生成
    ├── position_manager.py # 仓位管理
    ├── order_manager.py    # 订单管理
    └── warmup_manager.py   # Warmup管理
```

### 15.12 日志输出示例

```
2024-01-15 08:00:00 - 实盘交易系统初始化完成
2024-01-15 08:00:00 - 行情数据源: Binance永续合约
2024-01-15 08:00:00 - 订单执行器: Binance WebSocket
2024-01-15 08:00:00 - 预测模型: LightGBM
2024-01-15 08:00:00 - Symbol数量: 50
2024-01-15 08:00:00 - 因子数量: 100
2024-01-15 08:00:00 - 周期: 30分钟
...
2024-01-15 08:30:00 - ⏰ 等待 1800秒 到 2024-01-15T09:00:00
2024-01-15 09:00:00 - 开始处理周期: 08:30:00-09:00:00
2024-01-15 09:00:00 - 📊 收集trades数据...
2024-01-15 09:00:01 - 收集到 48 个symbol的trades数据 [耗时: 0.523s]
2024-01-15 09:00:01 - ⚙️  聚合字段...
2024-01-15 09:00:02 - 聚合完成: 48 个symbol [耗时: 1.234s]
2024-01-15 09:00:02 - 🧮 计算因子...
2024-01-15 09:00:03 - 因子计算完成: 4800/5000 个有效值 [耗时: 0.876s]
2024-01-15 09:00:03 - 📐 截面标准化（方法: rank）...
2024-01-15 09:00:03 - 🤖 生成信号...
2024-01-15 09:00:03 - 信号生成完成: 有效预测 48/50 [耗时: 0.012s]
2024-01-15 09:00:03 - 📊 计算目标仓位...
2024-01-15 09:00:03 - 💰 执行调仓...
2024-01-15 09:00:05 - 调仓完成: 5 个订单 [耗时: 2.345s]
2024-01-15 09:00:05 - ✅ 周期完成: 5 个订单, 总耗时 5.2秒
```

### 15.13 注意事项

1. **API权限**：需要开启合约交易和WebSocket权限
2. **网络环境**：建议使用代理或云服务器（低延迟）
3. **资金安全**：先在测试网验证，再使用小资金实盘
4. **状态恢复**：系统重启后会自动加载因子树状态，无需重新warmup
5. **风险控制**：建议设置交易所端的止损止盈

---

## 附录

### A. 评估指标定义

| 指标          | 公式                      | 说明           |
| ------------- | ------------------------- | -------------- |
| Sharpe Ratio  | E[R] / σ[R] × √365        | 风险调整后收益 |
| Sortino Ratio | E[R] / σ[R-] × √365       | 下行风险调整   |
| Calmar Ratio  | 年化收益 / 最大回撤       | 回撤调整收益   |
| IC            | corr(factor, return)      | 信息系数       |
| RankIC        | spearman(factor, return)  | 排名信息系数   |
| ICIR          | mean(IC) / std(IC)        | IC信息比率     |
| Turnover      | Σ\|Δposition\| / T        | 换手率         |
| Max Drawdown  | max(peak - trough) / peak | 最大回撤       |

### B. 因子设计建议

1. **简洁性**: 表达式嵌套不超过3层
2. **可解释性**: 每个因子都有明确的金融逻辑
3. **稳定性**: 避免过拟合，关注样本外表现
4. **多样性**: 因子间相关性 < 0.3
5. **时效性**: 短周期因子(5-60分钟)效果更好

### C. 常见因子类型

```python
# 动量因子
"ts_ret(@close, 20)"
"ts_rank(ts_ret(@close, 20), 60)"

# 反转因子
"minus(ts_zscore(@close, 60))"
"0.5 - ts_rsi(@close, 20)"

# 订单流因子
"ts_mean(@amt_imb, 30)"
"imbalance(@huge_buy_amt, @huge_sell_amt)"

# 波动率因子
"ts_std(@ret_oc, 30)"
"ts_kurt(@hl_spread_pct, 60)"

# 量价关系
"ts_corr(@close, @volume, 30)"
"ts_ols_beta(@volume, @close, 60)"
```

---

**文档版本**: v1.1
**更新日期**: 2025-12-14
**作者**: Factor Tree Server Team

