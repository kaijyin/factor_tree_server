# Quant Agent - 自主因子研究员 Agent 设计文档

## 一、现有系统分析与不足

### 1.1 现有 `llm_alpha_mining` 系统分析

| 模块             | 功能         | 不足                                 |
| ---------------- | ------------ | ------------------------------------ |
| `optimizer.py`   | 树状因子搜索 | 固定工作流，无法自主决策下一步行动   |
| `mcts_engine.py` | MCTS 搜索    | 搜索策略固定，无法根据反馈动态调整   |
| `llm_client.py`  | LLM 调用     | 仅支持单轮 tool_call，无多轮对话能力 |
| `mcp_client.py`  | 因子评估     | 硬编码参数，无法灵活调整回测配置     |
| `prompts.py`     | 提示词       | 静态提示，无法根据上下文动态构建     |
| `tree_node.py`   | 节点结构     | 仅记录指标，无法追踪完整实验过程     |

### 1.2 核心不足总结

1. **无自主决策能力**：工作流是预定义的 `generate_root → optimize_factor` 循环，LLM 无法决定"下一步该做什么"
2. **无外部知识获取**：不能搜索学术论文、技术博客来获取新思路
3. **上下文管理粗糙**：仅将历史因子列表拼接到 prompt，无结构化记忆管理，context 会无限膨胀
4. **工具接口不规范**：回测参数硬编码在 `mcp_client.py`，LLM 无法灵活控制回测配置（如预测周期、symbols等）
5. **无反馈驱动的迭代**：评估结果只用于选择最优因子，不用于驱动下一步策略调整
6. **无实验去重**：仅靠文本提示"避免重复"，缺乏结构化的实验记录与相似度检测
7. **无多阶段研究流程**：缺少"搜索资料→形成假设→设计因子→回测验证→分析结果→迭代优化"的完整研究循环

---

## 二、设计理念

### 2.1 参考 Anthropic Agent 工程最佳实践

借鉴 Anthropic "Building Effective Agents" 博文的核心原则：

1. **保持简单**：Agent 的核心就是 LLM + 工具 + 循环，不过度抽象
2. **透明性**：每一步决策过程清晰可见，可追溯
3. **精心设计 ACI（Agent-Computer Interface）**：工具定义要像给初级开发者写文档一样清晰
4. **Evaluator-Optimizer 模式**：生成因子后自动评估，根据评估反馈迭代优化

### 2.2 Agent 架构选择

采用 **Autonomous Agent Loop** 模式：

```
while not done:
    observation = gather_context()          # 收集当前状态
    action = llm.decide(observation)        # LLM 决定下一步
    result = execute_tool(action)           # 执行工具
    memory.update(result)                   # 更新记忆
    done = check_stopping_condition()       # 检查停止条件
```

Agent 拥有完整自主权决定：
- 什么时候搜索资料
- 什么时候生成新假设
- 什么时候回测
- 什么时候优化现有因子
- 什么时候放弃某个方向

---

## 三、系统架构

```
quant_agent/
├── __init__.py              # 包初始化
├── agent.py                 # Agent 主循环（核心）
├── config.py                # Agent 配置
├── tools/                   # 工具层
│   ├── __init__.py
│   ├── registry.py          # 工具注册中心
│   ├── backtest.py          # 回测工具
│   ├── search.py            # 网络搜索工具
│   ├── memory_tools.py      # 记忆管理工具
│   └── analysis.py          # 结果分析工具
├── memory/                  # 记忆系统
│   ├── __init__.py
│   ├── experiment_store.py  # 实验记录存储
│   └── context_builder.py   # 上下文构建器
├── llm/                     # LLM 交互层
│   ├── __init__.py
│   └── client.py            # LLM 客户端（支持多轮对话+工具调用）
├── prompts/                 # 提示词
│   ├── __init__.py
│   └── system.py            # 系统提示词
└── main.py                  # 入口
```

---

## 四、核心模块设计

### 4.1 Agent 主循环 (`agent.py`)

Agent 的核心是一个 **Agentic Loop**，借鉴 Claude Code 的实现模式：

```python
class QuantResearchAgent:
    """
    自主因子研究员 Agent。

    核心循环：
    1. 构建上下文（记忆 + 当前状态）
    2. LLM 决定下一步行动（调用工具）
    3. 执行工具，获取结果
    4. 更新记忆
    5. 检查停止条件
    """

    def run(self, research_goal: str, max_iterations: int):
        """运行 Agent 主循环"""
        # 初始化
        self.memory.set_goal(research_goal)

        for i in range(max_iterations):
            # 1. 构建当前上下文
            context = self.context_builder.build(self.memory)

            # 2. LLM + 工具调用（多轮）
            messages = self._build_messages(context)
            response = self.llm.chat_with_tools(messages, self.tools)

            # 3. 处理工具调用
            while response.has_tool_calls():
                tool_results = self._execute_tools(response.tool_calls)
                self.memory.add_tool_results(tool_results)
                response = self.llm.continue_with_results(tool_results)

            # 4. 提取 Agent 思考和决策
            self.memory.add_reasoning(response.content)

            # 5. 检查停止条件
            if self._should_stop():
                break
```

关键设计决策：
- **单次迭代允许多次工具调用**：一个思考步骤中 LLM 可以连续调用多个工具
- **工具结果立即反馈**：每次工具调用结果都回传给 LLM，形成内循环
- **结构化记忆**：每次迭代的输入输出都记录到实验存储

### 4.2 工具系统 (`tools/`)

#### 4.2.1 工具注册中心 (`registry.py`)

所有工具统一注册，自动生成 OpenAI function calling 格式的 schema：

```python
class ToolRegistry:
    """工具注册中心，统一管理所有可用工具"""

    def register(self, func, name, description, parameters):
        """注册工具"""

    def get_tool_schemas(self) -> list[dict]:
        """获取所有工具的 OpenAI function calling schema"""

    def execute(self, tool_name: str, arguments: dict) -> str:
        """执行工具调用"""
```

#### 4.2.2 回测工具 (`backtest.py`)

封装为 LLM 可直接调用的工具，参数完全由 LLM 控制：

```python
@tool(
    name="evaluate_factor",
    description="回测单个CTA时序因子。输入因子表达式和回测参数，返回详细的回测指标。",
    parameters={
        "expression": "因子表达式，如 ts_mean(@close, 30)",
        "reason": "因子逻辑说明",
        "ret_frequency": "预测周期，如 30m, 60m",
        "symbols": "回测品种列表（可选）",
    }
)
def evaluate_factor(expression, reason, ret_frequency, symbols=None):
    """调用底层回测引擎"""
```

#### 4.2.3 搜索工具 (`search.py`)

支持多种信息来源：

```python
@tool(name="web_search", ...)
def web_search(query: str) -> str:
    """搜索互联网，获取量化研究论文、技术博客等信息"""

@tool(name="search_arxiv", ...)
def search_arxiv(query: str, max_results: int = 5) -> str:
    """搜索 arXiv 上的量化金融论文"""
```

#### 4.2.4 记忆管理工具 (`memory_tools.py`)

让 LLM 能主动管理自己的记忆：

```python
@tool(name="record_idea", ...)
def record_idea(idea: str, category: str, source: str = "") -> str:
    """记录一个新的研究想法"""

@tool(name="record_conclusion", ...)
def record_conclusion(conclusion: str, evidence: list[str]) -> str:
    """记录一个研究结论"""

@tool(name="get_experiment_history", ...)
def get_experiment_history(filter_by: str = None) -> str:
    """获取实验历史记录"""

@tool(name="check_similar_experiments", ...)
def check_similar_experiments(expression: str) -> str:
    """检查是否有相似的已做过实验，避免重复"""
```

#### 4.2.5 分析工具 (`analysis.py`)

```python
@tool(name="analyze_backtest_result", ...)
def analyze_backtest_result(result: dict) -> str:
    """深度分析回测结果，给出优化建议"""

@tool(name="compare_factors", ...)
def compare_factors(expressions: list[str]) -> str:
    """比较多个因子的表现"""
```

### 4.3 记忆系统 (`memory/`)

#### 4.3.1 实验存储 (`experiment_store.py`)

结构化存储所有实验记录，支持检索和去重：

```python
@dataclass
class Experiment:
    id: str
    timestamp: str
    expression: str
    reason: str
    category: str          # 趋势/反转/量价/订单流/波动率...
    ret_frequency: str
    metrics: dict          # sharpe, bps_return, ic, etc.
    status: str            # success/failed/error
    parent_id: str = None  # 来源实验（优化自哪个因子）
    idea_source: str = ""  # 想法来源（搜索/自主生成/优化）

class ExperimentStore:
    """实验存储，支持持久化和检索"""

    def add(self, experiment: Experiment)
    def get_successes(self, min_sharpe=2.0) -> list[Experiment]
    def get_failures() -> list[Experiment]
    def find_similar(self, expression: str, threshold=0.7) -> list[Experiment]
    def get_statistics() -> dict  # 总实验数、成功率、各类别分布等
    def save() / load()  # 持久化到 JSON
```

#### 4.3.2 上下文构建器 (`context_builder.py`)

智能构建 LLM 上下文，避免 token 爆炸：

```python
class ContextBuilder:
    """
    智能构建上下文。

    策略：
    - 最近 N 个实验的完整记录
    - 所有成功因子的摘要
    - 失败因子的表达式列表（不含详细结果）
    - 当前研究方向和待验证假设
    - token 预算控制
    """

    def build(self, memory: ExperimentStore, max_tokens: int = 4000) -> str:
        """构建上下文字符串"""
```

### 4.4 LLM 客户端 (`llm/client.py`)

支持多轮对话 + 工具调用的 LLM 客户端：

```python
class AgentLLMClient:
    """
    支持 Agent Loop 的 LLM 客户端。

    特点：
    - 支持多轮工具调用
    - 自动管理消息历史
    - 支持流式输出
    - 错误重试
    """

    def chat_with_tools(self, messages, tools) -> AgentResponse:
        """发送消息并获取可能包含工具调用的响应"""

    def continue_with_results(self, tool_results) -> AgentResponse:
        """将工具结果反馈给 LLM，继续对话"""
```

### 4.5 提示词系统 (`prompts/system.py`)

动态构建系统提示词，包含：
- 角色定义
- 可用工具说明
- 研究方法论
- 数据字段文档
- 算子文档
- 质量标准
- 当前研究状态

---

## 五、关键流程

### 5.1 典型研究流程

```
Agent 启动
    │
    ├─ [搜索阶段] web_search / search_arxiv 获取灵感
    │
    ├─ [假设阶段] record_idea 记录研究想法
    │
    ├─ [去重检查] check_similar_experiments 检查是否重复
    │
    ├─ [回测阶段] evaluate_factor 执行回测
    │
    ├─ [分析阶段] 分析回测结果
    │   ├─ 如果 sharpe > 2.0: 记录成功，尝试优化
    │   ├─ 如果 sharpe 为负且绝对值高: 取反重新回测
    │   └─ 如果效果差: 记录失败原因，调整方向
    │
    ├─ [决策阶段] LLM 自主决定下一步
    │   ├─ 继续优化当前因子
    │   ├─ 尝试新的研究方向
    │   ├─ 搜索更多资料
    │   └─ 结束当前方向
    │
    └─ 循环...
```

### 5.2 反馈驱动的自适应策略

Agent 根据实验结果自动调整策略：

- **连续失败 > 3 次**：切换研究方向或搜索新资料
- **发现高 sharpe 但负值因子**：自动取反测试
- **某类因子表现好**：深入探索该类别的变体
- **某类因子全部失败**：标记为低优先级，减少探索

---

## 六、工具接口规范

### 6.1 evaluate_factor 工具

```json
{
    "name": "evaluate_factor",
    "description": "回测单个CTA时序因子表达式的性能。因子值即仓位：>0做多，<0做空，=0不操作。返回sharpe_ratio、bps_return、annualized_return等指标。质量目标：sharpe>2, bps_return>1。",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "因子表达式。使用@前缀引用字段，如ts_mean(@close,30)。必须符合算子文档语法。"
            },
            "reason": {
                "type": "string",
                "description": "因子逻辑说明，解释因子的经济直觉和预测逻辑。"
            },
            "ret_frequency": {
                "type": "string",
                "description": "预测收益率周期。可选值：5m, 10m, 20m, 30m, 60m, 240m。推荐30m或60m。"
            }
        },
        "required": ["expression", "reason", "ret_frequency"]
    }
}
```

### 6.2 web_search 工具

```json
{
    "name": "web_search",
    "description": "搜索互联网获取量化研究资料。可以搜索学术论文、技术博客、CTA策略等。返回搜索结果摘要。",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询词。建议使用英文关键词，如 'CTA momentum factor cryptocurrency'。"
            },
            "max_results": {
                "type": "integer",
                "description": "最大返回结果数，默认5。",
                "default": 5
            }
        },
        "required": ["query"]
    }
}
```

### 6.3 record_experiment 工具

```json
{
    "name": "record_experiment",
    "description": "记录一次实验的结果和结论。每次回测后必须调用，用于维护实验上下文。",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "因子表达式"
            },
            "category": {
                "type": "string",
                "enum": ["趋势", "反转", "量价", "订单流", "波动率", "微观结构", "多因子融合", "其他"],
                "description": "因子类别"
            },
            "conclusion": {
                "type": "string",
                "description": "实验结论和后续思考"
            }
        },
        "required": ["expression", "category", "conclusion"]
    }
}
```

---

## 七、与现有系统的集成

- 复用 `feature_bt_ts.py` 中的 `evaluate_timeseries_factor` 作为回测引擎
- 复用 `util/factor_helper.py` 中的 `parse_expression` 做表达式验证
- 复用 `config.py` 中的回测配置
- 复用 `load_data/` 中的数据加载器
- 实验结果保存到 `output/quant_agent/` 目录

---

## 八、质量保障

1. **表达式验证**：回测前自动调用 `parse_expression` 验证语法
2. **参数校验**：窗口参数只允许 `[5, 10, 20, 30, 60, 240, 1440, 10000, 40000]`
3. **去重检测**：基于表达式文本相似度 + 结构相似度
4. **实验持久化**：所有实验记录保存到 JSON，Agent 重启后可恢复
5. **停止条件**：最大迭代次数 / 连续无改善次数 / 达到目标指标
