# Solana聪明钱识别系统

## 概述

这是一个用于识别Solana区块链上聪明钱钱包的系统。通过分析钱包的历史DeFi交易记录，系统能够判断一个钱包是否为聪明钱，并提供详细的性能指标。

## 核心功能

### 1. 聪明钱识别标准

系统根据以下标准判断钱包是否为聪明钱：

#### 收益率和胜率要求
- **最低胜率**: 默认60%，可配置
- **最低平均收益率**: 默认10%，可配置
- **最低总收益率**: 默认50%，可配置
- **最低Sharpe比率**: 默认1.0，可配置
- **最大回撤阈值**: 默认-30%，可配置

#### 交易次数要求
- **最少交易次数**: 默认50次，确保有足够的数据样本
- **最多交易次数**: 默认1000次，避免过于频繁的交易
- **最少盈利交易次数**: 默认30次

#### 资金规模要求
- **最低钱包价值**: 默认$1,000，确保有足够的资金实力
- **最高钱包价值**: 默认$1,000,000，避免巨鲸钱包
- **最低单笔交易金额**: 默认$100
- **最高单笔交易金额**: 默认$50,000
- **最低总交易量**: 默认$10,000

#### 时间要求
- **最少交易天数**: 默认30天，确保有足够的时间跨度
- **最高日交易频率**: 默认10次/天，避免过度交易
- **最少分析周期**: 默认90天

#### 交易特征要求
- **最少交易代币种类**: 默认5种，确保交易多样性
- **最高rug pull比例**: 默认10%，控制风险
- **最短持仓时间**: 默认1小时
- **最长持仓时间**: 默认7天

#### 风险控制要求
- **最大连续亏损次数**: 默认5次
- **最低盈亏比**: 默认1.5
- **最高波动率**: 默认50%

## 文件结构

```
on_chain/solana/
├── solana_smart_money.py      # 核心分析引擎
├── smart_money_config.py      # 配置管理
├── smart_money_api.py         # API接口
└── README.md                  # 本文档
```

## 安装依赖

```bash
pip install aiohttp pandas numpy
```

## 使用方法

### 1. 基本使用

```python
import asyncio
from smart_money_api import quick_check, find_smart_money

# 快速检查单个钱包
async def check_wallet():
    wallet_address = "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU"
    is_smart_money = await quick_check(wallet_address, "moderate")
    print(f"是否为聪明钱: {is_smart_money}")

# 从钱包列表中找出聪明钱
async def find_smart_wallets():
    wallet_addresses = [
        "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU",
        "9WzDXwBbmkg8ZTbNMqUxvQRAyrZzDsGYdLVL9zYtAWWM",
    ]
    smart_money_list = await find_smart_money(wallet_addresses, "moderate")
    print(f"聪明钱钱包: {smart_money_list}")

asyncio.run(check_wallet())
asyncio.run(find_smart_wallets())
```

### 2. 详细分析

```python
import asyncio
from smart_money_api import SmartMoneyAPI
from smart_money_config import get_config

async def detailed_analysis():
    # 创建API实例
    config = get_config("moderate", min_win_rate=0.65)
    api = SmartMoneyAPI(config)

    # 分析单个钱包
    wallet_address = "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU"
    result = await api.is_smart_money(wallet_address)

    print(f"钱包: {result['wallet_address']}")
    print(f"是否为聪明钱: {result['is_smart_money']}")
    print(f"原因: {result['reason']}")

    if result['metrics']:
        metrics = result['metrics']
        print(f"总交易数: {metrics['total_trades']}")
        print(f"胜率: {metrics['win_rate']:.2%}")
        print(f"平均收益率: {metrics['avg_return']:.2%}")
        print(f"总收益率: {metrics['total_return']:.2%}")
        print(f"Sharpe比率: {metrics['sharpe_ratio']:.2f}")
        print(f"最大回撤: {metrics['max_drawdown']:.2%}")

asyncio.run(detailed_analysis())
```

### 3. 批量分析和排名

```python
import asyncio
from smart_money_api import analyze_and_rank

async def batch_analysis():
    wallet_addresses = [
        "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU",
        "9WzDXwBbmkg8ZTbNMqUxvQRAyrZzDsGYdLVL9zYtAWWM",
        "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",
    ]

    # 分析并排名
    ranked_results = await analyze_and_rank(wallet_addresses, "moderate")

    for i, result in enumerate(ranked_results):
        print(f"\n排名 {i+1}:")
        print(f"钱包: {result['wallet_address']}")
        print(f"Sharpe比率: {result['metrics']['sharpe_ratio']:.2f}")
        print(f"胜率: {result['metrics']['win_rate']:.2%}")

asyncio.run(batch_analysis())
```

### 4. 自定义配置

```python
from smart_money_config import SmartMoneyConfig, get_config

# 方法1: 使用预定义模板
config = get_config("conservative")  # 保守配置
config = get_config("moderate")      # 中等配置
config = get_config("aggressive")    # 激进配置

# 方法2: 自定义参数
config = get_config("moderate",
                   min_win_rate=0.7,
                   min_avg_return=0.15,
                   min_trades=100)

# 方法3: 完全自定义
config = SmartMoneyConfig(
    min_win_rate=0.65,
    min_avg_return=0.12,
    min_total_return=0.6,
    min_trades=80,
    min_wallet_value=5000,
    max_wallet_value=500000,
    min_trade_size=200,
    max_trade_size=20000,
    min_trading_days=45,
    max_trading_frequency=6,
    min_uniq_tokens=8,
    max_rug_pull_ratio=0.08,
    min_hold_time_hours=2
)
```

## 配置模板说明

### Conservative (保守配置)
- 胜率要求: 70%
- 平均收益率: 15%
- 最少交易: 100次
- 钱包价值: $10,000 - $500,000
- 交易金额: $500 - $20,000
- 适用场景: 风险厌恶型投资者

### Moderate (中等配置)
- 胜率要求: 60%
- 平均收益率: 10%
- 最少交易: 50次
- 钱包价值: $5,000 - $1,000,000
- 交易金额: $200 - $50,000
- 适用场景: 平衡型投资者

### Aggressive (激进配置)
- 胜率要求: 55%
- 平均收益率: 8%
- 最少交易: 30次
- 钱包价值: $2,000 - $2,000,000
- 交易金额: $100 - $100,000
- 适用场景: 风险偏好型投资者

## 输出指标说明

### 基础指标
- **total_trades**: 总交易次数
- **win_rate**: 胜率 (盈利交易/总交易)
- **avg_return**: 平均收益率
- **total_return**: 总收益率
- **wallet_value_usd**: 钱包总价值(USD)

### 交易特征
- **avg_trade_size**: 平均交易金额
- **trading_days**: 交易天数
- **daily_frequency**: 日交易频率
- **uniq_tokens**: 交易代币种类数
- **avg_hold_time**: 平均持仓时间

### 风险指标
- **sharpe_ratio**: Sharpe比率
- **max_drawdown**: 最大回撤
- **rug_pull_ratio**: Rug pull比例
- **volatility**: 波动率

## 注意事项

1. **API限制**: 系统使用Solana RPC API，请注意请求频率限制
2. **数据质量**: 分析结果依赖于链上数据的完整性和准确性
3. **历史表现**: 历史表现不代表未来收益，仅供参考
4. **网络费用**: 大量API请求可能产生费用
5. **延迟处理**: 由于需要获取大量历史数据，分析可能需要较长时间

## 扩展功能

### 1. 添加新的DEX支持
在`solana_smart_money.py`中的`_is_swap_transaction`方法中添加新的swap程序ID。

### 2. 自定义指标
在`_calculate_metrics`方法中添加新的计算指标。

### 3. 数据缓存
可以添加Redis或数据库缓存来提高性能。

### 4. 实时监控
可以添加实时监控功能，持续跟踪钱包表现。

## 故障排除

### 常见问题

1. **API请求失败**
   - 检查网络连接
   - 确认RPC URL是否正确
   - 检查请求频率是否过高

2. **数据解析错误**
   - 确认钱包地址格式正确
   - 检查交易数据是否完整
   - 验证代币价格API是否正常

3. **配置验证失败**
   - 检查配置参数是否合理
   - 确认数值范围是否正确
   - 验证逻辑关系是否一致

## 贡献指南

欢迎提交Issue和Pull Request来改进这个系统。

## 许可证

MIT License
