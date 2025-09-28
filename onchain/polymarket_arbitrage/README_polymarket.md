# Polymarket WebSocket套利机器人

这是一个基于Polymarket WebSocket API的无风险套利交易机器人，实现了两种主要的套利策略。

## 功能特性

### 套利策略

1. **二元预测套利**
   - 监控单个预测项目的Yes/No选项
   - 当总概率 < 1时，同时买入所有选项
   - 当总概率 > 1时，同时卖出所有选项

2. **多选项预测套利**
   - 监控单个预测项目的多个选项
   - 当所有Yes选项概率总和 < 1时，全部做多
   - 当所有Yes选项概率总和 > 1时，全部做空

### 核心组件

- **WebSocket监听器**: 实时接收Polymarket市场数据
- **套利引擎**: 分析价格数据，识别套利机会
- **风险管理器**: 控制交易风险和仓位管理
- **交易执行器**: 执行套利交易（需要API密钥）

## 安装和配置

### 1. 安装依赖

```bash
pip install -r requirements_polymarket.txt
```

### 2. 配置环境变量

创建`.env`文件：

```bash
# Polymarket API配置
POLYMARKET_API_KEY=your_api_key
POLYMARKET_SECRET_KEY=your_secret_key
POLYMARKET_PASSPHRASE=your_passphrase

# 数据库配置（可选）
DATABASE_PASSWORD=your_db_password
```

### 3. 修改配置

编辑`polymarket_config.py`中的配置参数：

```python
# 要监控的市场ID列表
MARKETS_TO_MONITOR = [
    "0x1234567890abcdef1234567890abcdef12345678",  # 替换为实际市场ID
    # 添加更多市场...
]

# 套利参数
ARBITRAGE_CONFIG = {
    "min_profit_threshold": 0.01,  # 最小利润阈值（1%）
    "max_slippage": 0.005,         # 最大滑点（0.5%）
}
```

## 使用方法

### 基本使用

```python
from polymarket_arbitrage import PolymarketArbitrageBot

# 创建套利机器人
markets = ["market_id_1", "market_id_2"]
bot = PolymarketArbitrageBot(markets)

# 启动监控
import asyncio
asyncio.run(bot.start())
```

### 运行示例

```bash
# 运行套利检测演示
python example_usage.py demo

# 监控特定市场
python example_usage.py monitor

# 实时监控模式
python example_usage.py realtime
```

## 套利原理

### 1. 二元预测套利

对于二元预测市场（Yes/No），理论上Yes和No的概率之和应该等于1。当市场出现偏差时：

- **总概率 < 1**: 买入所有选项，无论哪个选项获胜都能盈利
- **总概率 > 1**: 卖出所有选项，无论结果如何都能获得初始收入与支付之间的差额

示例：
```
Yes价格: 0.45 (45%概率)
No价格:  0.50 (50%概率)
总概率:  0.95 < 1

策略: 买入Yes + 买入No
成本: 0.45 + 0.50 = 0.95
收益: 1.00 (无论哪个获胜)
利润: 1.00 - 0.95 = 0.05 (5%)
```

### 2. 多选项预测套利

对于多选项预测市场，所有选项的概率之和应该等于1：

- **总概率 < 1**: 买入所有选项
- **总概率 > 1**: 卖出所有选项

示例：
```
选项A: 0.35 (35%概率)
选项B: 0.40 (40%概率)  
选项C: 0.35 (35%概率)
总概率: 1.10 > 1

策略: 卖出所有选项
收入: 0.35 + 0.40 + 0.35 = 1.10
支付: 1.00 (只需支付给获胜选项)
利润: 1.10 - 1.00 = 0.10 (10%)
```

## 风险管理

### 风险控制措施

1. **仓位限制**: 控制单笔交易和总仓位大小
2. **交易频率限制**: 限制每日交易次数
3. **滑点保护**: 设置最大可接受滑点
4. **止损机制**: 设置最大日亏损限额

### 注意事项

1. **市场流动性**: 低流动性市场可能难以快速执行交易
2. **交易费用**: 需要考虑交易手续费对利润的影响
3. **网络延迟**: WebSocket延迟可能导致价格变化
4. **API限制**: 需要遵守Polymarket的API使用限制

## 代码结构

```
polymarket_arbitrage.py     # 主要套利逻辑
├── PolymarketWebSocket    # WebSocket连接管理
├── ArbitrageEngine        # 套利引擎
├── RiskManager           # 风险管理
└── PolymarketArbitrageBot # 主控制器

polymarket_config.py        # 配置文件
example_usage.py           # 使用示例
requirements_polymarket.txt # 依赖包列表
```

## API参考

### MarketData

```python
@dataclass
class MarketData:
    market_id: str      # 市场ID
    condition_id: str   # 条件ID
    outcome_token: str  # 结果代币
    price: float        # 价格（概率）
    timestamp: datetime # 时间戳
    volume: float       # 成交量
```

### ArbitrageOpportunity

```python
@dataclass
class ArbitrageOpportunity:
    strategy_type: str     # 策略类型："binary"或"multi_option"
    market_id: str         # 市场ID
    condition_id: str      # 条件ID
    action: str           # 操作："buy_all"或"sell_all"
    expected_profit: float # 预期利润
    confidence: float     # 置信度
    tokens: List[str]     # 相关代币列表
    prices: List[float]   # 对应价格列表
```

## 开发和测试

### 运行测试

```bash
pytest tests/
```

### 开发模式

```python
# 使用沙盒环境
API_CONFIG["sandbox"] = True

# 启用详细日志
LOGGING_CONFIG["level"] = "DEBUG"
```

## 免责声明

本软件仅供教育和研究目的使用。加密货币和预测市场交易涉及重大风险，可能导致资金损失。使用本软件进行实际交易前，请：

1. 充分了解相关风险
2. 在沙盒环境中充分测试
3. 使用小额资金进行初步测试
4. 遵守当地法律法规

开发者不对使用本软件造成的任何损失承担责任。

## 贡献

欢迎提交问题报告和功能请求。如需贡献代码，请：

1. Fork本项目
2. 创建功能分支
3. 提交Pull Request

## 许可证

MIT License - 详见LICENSE文件
