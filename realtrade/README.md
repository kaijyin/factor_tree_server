# 实盘交易系统

高度解耦的实盘交易系统，支持多交易所、多模型、高内聚低耦合设计。

## 核心特性

1. **高度解耦**: 行情、交易、模型完全分离
2. **易于扩展**: 支持多交易所（Binance、OKX）、多模型（LGBM、MLP）
3. **灵活配置**: 行情和交易可来自不同交易所
4. **状态高效**: FactorTree内部维护历史，其他状态在内存
5. **Warmup机制**: 因子预热后才开始交易

## 目录结构

```
realtrade/
├── core/                    # 核心数据类型和工具
│   ├── data_types.py       # Trade, Order等数据结构
│   ├── time_aligner.py     # 时间对齐工具
│   ├── normalizer.py       # 截面标准化
│   └── bucket_threshold.py # 分桶阈值加载器
├── market/                  # 行情数据源
│   ├── base.py             # IMarketDataSource接口
│   ├── binance.py          # Binance实现
│   └── okx.py              # OKX实现
├── executor/                # 订单执行器
│   ├── base.py             # IOrderExecutor接口
│   ├── binance.py          # Binance实现
│   └── okx.py              # OKX实现
├── predictor/               # 预测模型
│   ├── base.py             # IPredictor接口
│   ├── lgbm_predictor.py   # LightGBM实现
│   └── mlp_predictor.py    # MLP实现
├── modules/                 # 业务模块
│   ├── data_collector.py   # 数据采集器
│   ├── field_aggregator.py # 字段聚合器
│   ├── factor_tree_manager.py # 因子树管理器
│   ├── signal_generator.py # 信号生成器
│   ├── position_manager.py # 仓位管理器
│   ├── order_manager.py    # 订单管理器
│   └── warmup_manager.py   # Warmup管理器
├── factory.py               # 工厂类
├── system.py                # 主系统
├── main.py                  # 启动脚本
└── README.md                # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install lightgbm torch polars websockets binance-connector python-okx factor-tree
```

### 2. 准备工作

#### 2.1 预计算分桶阈值

```bash
python scripts/precompute_bucket_thresholds.py \
  --symbols BTCUSDT ETHUSDT BNBUSDT \
  --month 202411 \
  --output config/bucket_thresholds.json
```

#### 2.2 准备模型文件

确保模型目录包含以下文件：
- `model.txt` (LGBM) 或 `model.pth` (MLP)
- `factor_idx_dict.json`
- `symbol_idx_dict.json`

#### 2.3 配置API密钥

复制配置示例并填写实际值：

```bash
cp config/realtrade_example.json config/realtrade.json
# 编辑 config/realtrade.json，填写 API 密钥
```

### 3. 启动系统

```bash
cd realtrade
python main.py --config ../config/realtrade.json
```

## 配置说明

### 基础配置

```json
{
  "symbols": ["BTCUSDT", "ETHUSDT"],  // 交易对列表
  "factor_expressions": [              // 因子表达式
    "ts_mean(@close, 30)",
    "imbalance(@buy_amt,@sell_amt)"
  ],
  "period_minutes": 30,                // 周期（分钟）
  "buffer_minutes": 35                 // 数据缓冲时间
}
```

### 数据源与执行器

```json
{
  "market_data_source": "binance",     // 行情源: binance/okx
  "order_executor": "binance",         // 执行器: binance/okx
  "testnet": false                     // 是否使用测试网
}
```

### 模型配置

**LGBM模型**:
```json
{
  "model_type": "lgbm",
  "model_path": "output/model/lgbm_cs/baseline_30m",
  "model_config": {}
}
```

**MLP模型**:
```json
{
  "model_type": "mlp",
  "model_path": "output/model/mlp_cs/deep_mlp",
  "model_config": {
    "hidden_dim": 64,
    "n_layers": 4,
    "dropout": 0.1
  }
}
```

### 交易策略

```json
{
  "seg_num": 20,                       // 分组数量
  "long_segments": [19],               // 做多分组（最高排名）
  "short_segments": [0],               // 做空分组（最低排名）
  "max_position_per_symbol": 0.1,     // 单标的最大仓位
  "slippage": 0.0001,                  // 滑点（0.01%）
  "use_limit_order": true,             // 是否使用限价单
  "limit_order_timeout": 30            // 限价单超时（秒）
}
```

### API密钥

**Binance**:
```json
{
  "api_key": "YOUR_BINANCE_API_KEY",
  "api_secret": "YOUR_BINANCE_API_SECRET"
}
```

**OKX**:
```json
{
  "api_key": "YOUR_OKX_API_KEY",
  "api_secret": "YOUR_OKX_API_SECRET",
  "passphrase": "YOUR_OKX_PASSPHRASE"
}
```

## 配置示例

### 示例1: Binance行情 + Binance交易 + LGBM

```bash
python main.py --config ../config/realtrade_example.json
```

### 示例2: Binance行情 + OKX交易 + LGBM

```bash
python main.py --config ../config/realtrade_okx_example.json
```

### 示例3: Binance行情 + Binance交易 + MLP

```bash
python main.py --config ../config/realtrade_mlp_example.json
```

## 扩展指南

### 新增交易所

1. 实现 `IMarketDataSource`:
```python
class NewExchangeMarketDataSource(IMarketDataSource):
    async def connect(self, symbols): ...
    async def subscribe_trades(self, symbol): ...
    ...
```

2. 实现 `IOrderExecutor`:
```python
class NewExchangeOrderExecutor(IOrderExecutor):
    async def place_order(self, order): ...
    ...
```

3. 在工厂类中注册:
```python
# factory.py
if source_type == "newexchange":
    return NewExchangeMarketDataSource()
```

### 新增模型

1. 实现 `IPredictor`:
```python
class NewModelPredictor(IPredictor):
    def load_model(self, model_path, config): ...
    def predict(self, normalized_factors, ...): ...
    ...
```

2. 在工厂类中注册:
```python
# factory.py
if model_type == "newmodel":
    return NewModelPredictor()
```

## 监控与日志

### 查看实时日志

```bash
tail -f logs/realtrade.log
```

### 日志级别

```bash
python main.py --log-level DEBUG
```

### 关键日志

- `📊 收集trades数据`: 数据采集
- `⚙️ 聚合字段`: 字段计算
- `🧮 计算因子`: 因子计算
- `📐 截面标准化`: 标准化
- `🤖 生成信号`: 模型预测
- `⏳ Warmup中`: 预热阶段
- `💰 执行调仓`: 订单执行
- `✅ 周期完成`: 完成一个周期

## 故障排查

### 问题1: WebSocket连接失败

**原因**: 网络问题或交易所限制

**解决**:
- 检查网络连接
- 确认API密钥有效
- 检查是否使用代理

### 问题2: 因子计算NaN过多

**原因**: 字段数据不完整或trades数据不足

**解决**:
- 增加`buffer_minutes`
- 检查trades数据质量
- 延长warmup时间

### 问题3: 订单被拒绝

**原因**: 余额不足、权限不足或参数错误

**解决**:
- 检查账户余额
- 确认API权限（需要交易权限）
- 检查订单参数（价格、数量等）

## 性能优化

### 内存使用

| 组件           | 内存占用                     |
| -------------- | ---------------------------- |
| Trades缓冲     | ~350MB (100 symbols × 35min) |
| 最新字段       | ~50KB                        |
| FactorTree状态 | ~50-100MB                    |
| 模型           | ~10-50MB                     |
| **总计**       | **~420-500MB**               |

### 优化建议

1. **减少symbols数量**: 只交易流动性好的标的
2. **减少factor数量**: 只保留重要因子
3. **调整buffer_minutes**: 根据实际需要调整
4. **使用GPU**: MLP模型可使用GPU加速

## 安全建议

1. **使用子账户**: 不要使用主账户进行实盘
2. **限制权限**: API只开启必要权限（读取、交易，不要开启提现）
3. **设置止损**: 在交易所层面设置最大亏损
4. **小资金测试**: 先用小资金测试系统稳定性
5. **备份状态**: 定期备份`cache/factor_tree_states`

## 常见问题

**Q: Warmup需要多长时间？**

A: 取决于因子的最大窗口。例如`ts_mean(@close, 120)`需要120个周期（30分钟×120=60小时）。

**Q: 可以同时连接多个交易所吗？**

A: 目前每次运行只支持一个行情源和一个执行器，但可以运行多个实例。

**Q: 如何更新模型？**

A: 停止系统，替换模型文件，重新启动即可。系统会加载新模型。

**Q: 数据断线怎么办？**

A: 系统会自动重连。如果长时间断线，建议重启系统。

## 许可证

MIT License

## 联系方式

问题反馈: [GitHub Issues](https://github.com/your-repo/issues)

