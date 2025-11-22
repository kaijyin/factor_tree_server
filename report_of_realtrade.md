# 加密货币实盘交易系统架构设计报告

## 1. 系统概述

### 1.1 业务需求
- **交易频率**: 每30分钟生成一次交易信号
- **交易市场**: Binance加密货币期货市场（24小时交易）
- **核心流程**: 实时数据接收 → 字段计算 → 因子计算 → 截面标准化 → 模型预测 → 仓位计算 → 订单执行
- **约束条件**:
  - 全程自动化，无需人工干预
  - 低内存占用（租用服务器资源有限）
  - 快速计算，尽快生成信号
  - 支持限价单以降低手续费成本

### 1.2 技术挑战
1. **实时性要求**: 30分钟内完成所有计算并下单
2. **内存优化**: 避免加载过多历史数据
3. **数据一致性**: 确保所有标的数据时间对齐
4. **容错机制**: 单个标的数据缺失不应影响整体系统
5. **订单管理**: 限价单的挂单、撤单、成交监控

---

## 2. 系统架构设计

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     实盘交易系统                              │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  数据采集层   │───▶│  数据处理层   │───▶│  信号生成层   │   │
│  │ Data Collector│    │ Data Processor│   │ Signal Engine│   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
│         │                    │                    │           │
│         │                    │                    │           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  订单执行层   │◀───│  仓位管理模块 │◀───│  模型预测层   │   │
│  │ Order Manager │    │ Position Mgr  │    │ Model Predict│   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
│                                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  监控告警层   │    │  日志记录层   │    │  状态管理层   │   │
│  │ Monitor      │    │ Logger       │    │ State Manager│   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 模块划分

#### 2.2.1 数据采集层 (Data Collector)
**职责**: 实时接收Binance市场数据

**实现方案**:
- 使用WebSocket订阅实时trades数据
- 维护一个滑动窗口缓存（最近N条trades，N根据因子最大窗口确定）
- 异步接收，非阻塞设计

**关键设计**:
```python
class DataCollector:
    def __init__(self, symbols: List[str], buffer_size: int = 10000):
        self.symbols = symbols
        self.buffer_size = buffer_size  # 每个标的保留最近N条trades
        self.trade_buffers = {symbol: deque(maxlen=buffer_size)
                             for symbol in symbols}

    async def subscribe_trades(self, symbol: str):
        """订阅单个标的的trades数据"""
        # WebSocket订阅逻辑

    def get_recent_trades(self, symbol: str, minutes: int = 30):
        """获取最近N分钟的数据，用于计算字段"""
        # 从buffer中提取，避免全量加载
```

**内存优化**:
- 使用`collections.deque`固定大小缓冲区，自动淘汰旧数据
- 只保留计算所需的时间窗口数据
- 估算：100个标的 × 10000条 × 100字节 ≈ 100MB（可接受）

#### 2.2.2 数据处理层 (Data Processor)
**职责**: 将trades数据聚合成30分钟K线字段数据

**实现方案**:
- 复用现有的`simple_trades_field_pl.py`中的Polars聚合逻辑
- **增量计算**: 只计算最新30分钟的数据，不重复计算历史
- 使用Polars而非Pandas，内存效率更高

**关键设计**:
```python
class DataProcessor:
    def __init__(self, frequency: str = "30m"):
        self.frequency = frequency
        self.last_processed_time = {}  # 记录每个标的最后处理时间

    def aggregate_latest_period(self, symbol: str, trades_df: pl.DataFrame) -> pl.DataFrame:
        """
        只聚合最新一个周期的数据（30分钟）
        避免重复计算历史数据
        """
        # 1. 过滤出最新30分钟的数据
        latest_trades = trades_df.filter(
            pl.col("timestamp") >= self.last_processed_time.get(symbol, datetime.min)
        )

        # 2. 使用Polars快速聚合
        field_df = aggregate_to_frequency_polars(latest_trades, self.frequency)

        # 3. 更新最后处理时间
        self.last_processed_time[symbol] = field_df["timestamp"].max()

        return field_df
```

**内存优化**:
- 只处理增量数据，不加载全量历史
- 使用Polars的流式处理能力
- 估算：100个标的 × 1个周期 × 62字段 × 8字节 ≈ 50KB（极低）

#### 2.2.3 因子计算层 (Factor Calculator)
**职责**: 计算所有标的的所有因子值

**实现方案**:
- 复用`FactorTree`进行因子计算
- **并行计算**: 使用ProcessPoolExecutor并行计算多个因子
- **内存共享**: 字段数据只加载一次，所有因子共享

**关键设计**:
```python
class FactorCalculator:
    def __init__(self, factor_expressions: List[str], symbols: List[str]):
        self.factor_expressions = factor_expressions
        self.symbols = symbols
        # 预编译所有因子树
        self.factor_trees = {
            expr: self._create_factor_tree(expr)
            for expr in factor_expressions
        }

    def compute_all_factors(self, field_data: Dict[str, pd.DataFrame]) -> np.ndarray:
        """
        计算所有因子，返回 (n_factors, n_symbols) 的数组

        优化：
        1. 并行计算多个因子
        2. 共享字段数据，避免重复加载
        """
        # 准备截面数据：所有标的在同一个时间点的数据
        cross_section_data = self._prepare_cross_section(field_data)

        # 并行计算所有因子
        with ProcessPoolExecutor(max_workers=min(8, len(self.factor_expressions))) as executor:
            futures = {
                executor.submit(self._compute_single_factor, expr, cross_section_data): expr
                for expr in self.factor_expressions
            }

            factor_matrix = np.zeros((len(self.factor_expressions), len(self.symbols)))
            for future in as_completed(futures):
                expr = futures[future]
                idx = self.factor_expressions.index(expr)
                factor_matrix[idx, :] = future.result()

        return factor_matrix
```

**内存优化**:
- 因子树对象可以复用，避免重复创建
- 并行计算时使用进程池，避免GIL限制
- 估算：100个标的 × 50个因子 × 8字节 ≈ 40KB（极低）

#### 2.2.4 截面标准化层 (Cross-Section Normalizer)
**职责**: 对因子进行截面rank标准化

**实现方案**:
- 使用NumPy向量化操作，快速计算rank
- 只对当前时间点的截面数据进行标准化

**关键设计**:
```python
class CrossSectionNormalizer:
    def normalize_factors(self, factor_matrix: np.ndarray) -> np.ndarray:
        """
        对因子矩阵进行截面rank标准化
        factor_matrix: (n_factors, n_symbols)
        返回: (n_factors, n_symbols)，值在[0, 1]之间
        """
        normalized = np.zeros_like(factor_matrix)

        for i in range(factor_matrix.shape[0]):
            factor_values = factor_matrix[i, :]
            # 计算rank，转换为[0, 1]
            ranks = np.argsort(np.argsort(factor_values))
            n_valid = np.sum(~np.isnan(factor_values))
            if n_valid > 1:
                normalized[i, :] = ranks / (n_valid - 1)
            else:
                normalized[i, :] = 0.0

        return normalized
```

**性能**: O(n_factors × n_symbols × log(n_symbols))，对于100个标的和50个因子，<1ms

#### 2.2.5 模型预测层 (Model Predictor)
**职责**: 使用训练好的LightGBM模型预测收益率

**实现方案**:
- 加载预训练模型（`.txt`文件）
- 批量预测所有标的

**关键设计**:
```python
class ModelPredictor:
    def __init__(self, model_path: str):
        self.model = lgb.Booster(model_file=model_path)
        self.n_factors = self.model.num_feature()

    def predict_returns(self, normalized_factors: np.ndarray) -> np.ndarray:
        """
        预测所有标的的收益率
        normalized_factors: (n_factors, n_symbols)
        返回: (n_symbols,)，每个标的的预测收益率
        """
        # 重塑为 (n_symbols, n_factors)
        X = normalized_factors.T

        # 批量预测
        predictions = self.model.predict(X, num_iteration=self.model.best_iteration)

        return predictions
```

**性能**: LightGBM预测极快，100个标的 × 50个因子，<10ms

#### 2.2.6 仓位管理模块 (Position Manager)
**职责**: 根据预测收益率计算目标仓位

**实现方案**:
- 支持多种仓位计算策略（等权重、风险平价、Kelly公式等）
- 考虑当前持仓，计算调仓需求

**关键设计**:
```python
class PositionManager:
    def __init__(self, strategy: str = "long_short",
                 max_position: float = 1.0,
                 min_position: float = 0.0):
        self.strategy = strategy
        self.max_position = max_position
        self.min_position = min_position

    def calculate_target_positions(self,
                                   predictions: np.ndarray,
                                   symbols: List[str],
                                   current_positions: Dict[str, float]) -> Dict[str, float]:
        """
        计算目标仓位

        策略示例：
        1. 等权重多空：预测收益率前20%做多，后20%做空
        2. 按预测收益率加权
        3. 风险平价
        """
        if self.strategy == "long_short":
            # 选择前20%做多，后20%做空
            n_long = max(1, int(len(predictions) * 0.2))
            n_short = max(1, int(len(predictions) * 0.2))

            long_indices = np.argsort(predictions)[-n_long:]
            short_indices = np.argsort(predictions)[:n_short]

            target_positions = {}
            for idx in long_indices:
                target_positions[symbols[idx]] = self.max_position / n_long
            for idx in short_indices:
                target_positions[symbols[idx]] = -self.max_position / n_short

            return target_positions
```

#### 2.2.7 订单执行层 (Order Manager)
**职责**: 执行交易订单，支持限价单

**实现方案**:
- 使用Binance API下单
- 限价单策略：挂单价格 = 当前价格 ± 滑点（如0.01%）
- 订单状态监控和重试机制

**关键设计**:
```python
class OrderManager:
    def __init__(self, api_key: str, api_secret: str,
                 slippage: float = 0.0001,  # 0.01%滑点
                 use_limit_order: bool = True):
        self.client = BinanceClient(api_key, api_secret)
        self.slippage = slippage
        self.use_limit_order = use_limit_order

    async def execute_rebalance(self,
                               target_positions: Dict[str, float],
                               current_positions: Dict[str, float]) -> List[Order]:
        """
        执行调仓

        策略：
        1. 计算需要调整的仓位
        2. 对于买入：挂限价买单（当前价格 * (1 + slippage)）
        3. 对于卖出：挂限价卖单（当前价格 * (1 - slippage)）
        4. 监控订单成交情况
        5. 如果30秒未成交，撤单并改用市价单
        """
        orders = []

        for symbol, target_pos in target_positions.items():
            current_pos = current_positions.get(symbol, 0.0)
            delta = target_pos - current_pos

            if abs(delta) < 0.001:  # 仓位变化太小，忽略
                continue

            # 获取当前价格
            current_price = await self.client.get_current_price(symbol)

            if delta > 0:  # 需要买入
                limit_price = current_price * (1 + self.slippage)
                order = await self.client.place_limit_order(
                    symbol=symbol,
                    side="BUY",
                    quantity=abs(delta),
                    price=limit_price
                )
            else:  # 需要卖出
                limit_price = current_price * (1 - self.slippage)
                order = await self.client.place_limit_order(
                    symbol=symbol,
                    side="SELL",
                    quantity=abs(delta),
                    price=limit_price
                )

            orders.append(order)

        # 异步监控订单状态
        asyncio.create_task(self._monitor_orders(orders))

        return orders

    async def _monitor_orders(self, orders: List[Order], timeout: int = 30):
        """监控订单，如果超时未成交则撤单改用市价单"""
        await asyncio.sleep(timeout)

        for order in orders:
            status = await self.client.get_order_status(order.order_id)
            if status != "FILLED":
                # 撤单
                await self.client.cancel_order(order.order_id)
                # 改用市价单
                await self.client.place_market_order(
                    symbol=order.symbol,
                    side=order.side,
                    quantity=order.quantity
                )
```

---

## 3. 核心流程设计

### 3.1 主循环流程

```python
class RealtimeTradingSystem:
    def __init__(self, config: dict):
        self.config = config
        self.data_collector = DataCollector(config['symbols'])
        self.data_processor = DataProcessor(config['frequency'])
        self.factor_calculator = FactorCalculator(
            config['factor_expressions'],
            config['symbols']
        )
        self.normalizer = CrossSectionNormalizer()
        self.model_predictor = ModelPredictor(config['model_path'])
        self.position_manager = PositionManager(config['position_strategy'])
        self.order_manager = OrderManager(
            config['api_key'],
            config['api_secret']
        )

    async def run(self):
        """主循环：每30分钟执行一次"""
        while True:
            try:
                # 1. 等待下一个30分钟整点
                await self._wait_for_next_cycle()

                # 2. 采集最新数据
                logger.info("开始采集数据...")
                trades_data = await self.data_collector.collect_latest_trades(
                    minutes=30
                )

                # 3. 聚合字段数据
                logger.info("聚合字段数据...")
                field_data = {}
                for symbol in self.config['symbols']:
                    field_data[symbol] = self.data_processor.aggregate_latest_period(
                        symbol, trades_data[symbol]
                    )

                # 4. 计算因子
                logger.info("计算因子...")
                factor_matrix = self.factor_calculator.compute_all_factors(field_data)

                # 5. 截面标准化
                logger.info("截面标准化...")
                normalized_factors = self.normalizer.normalize_factors(factor_matrix)

                # 6. 模型预测
                logger.info("模型预测...")
                predictions = self.model_predictor.predict_returns(normalized_factors)

                # 7. 计算目标仓位
                logger.info("计算目标仓位...")
                current_positions = await self.order_manager.get_current_positions()
                target_positions = self.position_manager.calculate_target_positions(
                    predictions,
                    self.config['symbols'],
                    current_positions
                )

                # 8. 执行调仓
                logger.info("执行调仓...")
                orders = await self.order_manager.execute_rebalance(
                    target_positions,
                    current_positions
                )

                logger.info(f"调仓完成，共 {len(orders)} 个订单")

            except Exception as e:
                logger.error(f"执行周期失败: {e}", exc_info=True)
                # 发送告警
                await self._send_alert(f"交易系统错误: {e}")

            # 短暂休息，避免CPU占用过高
            await asyncio.sleep(1)

    async def _wait_for_next_cycle(self):
        """等待下一个30分钟整点"""
        now = datetime.now()
        # 计算下一个30分钟整点
        next_minute = ((now.minute // 30) + 1) * 30
        if next_minute >= 60:
            next_hour = now.hour + 1
            next_minute = 0
        else:
            next_hour = now.hour

        next_time = now.replace(hour=next_hour, minute=next_minute, second=0, microsecond=0)
        wait_seconds = (next_time - now).total_seconds()

        logger.info(f"等待 {wait_seconds:.1f} 秒到下一个周期: {next_time}")
        await asyncio.sleep(wait_seconds)
```

### 3.2 时间线优化

**目标**: 在30分钟内完成所有计算并下单

**时间分配**:
- 数据采集: 0-5分钟（异步进行，不阻塞）
- 字段聚合: 5-10分钟（并行处理所有标的）
- 因子计算: 10-15分钟（并行计算所有因子）
- 标准化+预测: 15-16分钟（极快）
- 仓位计算: 16-17分钟（极快）
- 订单执行: 17-25分钟（限价单挂单）
- 订单监控: 25-30分钟（等待成交或撤单改市价）

**关键优化**:
1. **异步数据采集**: 在计算的同时，后台持续接收数据
2. **并行计算**: 字段聚合和因子计算都使用多进程
3. **增量计算**: 只计算最新周期，不重复计算历史
4. **批量操作**: 模型预测和订单执行都批量处理

---

## 4. 通信机制设计

### 4.1 模块间通信

**方案**: 使用消息队列（Redis/RabbitMQ）或直接函数调用

**推荐**: 直接函数调用 + 异步IO
- 简单高效，无需额外中间件
- 使用`asyncio`实现非阻塞
- 内存共享，避免序列化开销

**备选**: Redis Pub/Sub（如果需要分布式部署）
```python
# 如果未来需要多机器部署，可以使用Redis
import redis.asyncio as redis

class MessageBus:
    def __init__(self):
        self.redis = redis.Redis()
        self.pubsub = self.redis.pubsub()

    async def publish(self, channel: str, message: dict):
        await self.redis.publish(channel, json.dumps(message))

    async def subscribe(self, channel: str, callback):
        await self.pubsub.subscribe(channel)
        async for message in self.pubsub.listen():
            if message['type'] == 'message':
                data = json.loads(message['data'])
                await callback(data)
```

### 4.2 状态管理

**方案**: 使用SQLite或文件系统存储状态

```python
class StateManager:
    def __init__(self, state_file: str = "trading_state.db"):
        self.conn = sqlite3.connect(state_file)
        self._init_db()

    def _init_db(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                position REAL,
                last_update TIMESTAMP
            )
        """)

    def save_positions(self, positions: Dict[str, float]):
        """保存当前仓位"""
        for symbol, pos in positions.items():
            self.conn.execute(
                "INSERT OR REPLACE INTO positions VALUES (?, ?, ?)",
                (symbol, pos, datetime.now())
            )
        self.conn.commit()

    def load_positions(self) -> Dict[str, float]:
        """加载仓位"""
        cursor = self.conn.execute("SELECT symbol, position FROM positions")
        return {row[0]: row[1] for row in cursor.fetchall()}
```

---

## 5. 内存优化策略

### 5.1 数据缓存策略

**原则**: 只保留计算所需的最小数据

1. **Trades数据**: 使用`deque(maxlen=N)`固定大小缓冲区
2. **字段数据**: 只保留最新一个周期的数据
3. **因子数据**: 计算完立即释放，不缓存
4. **模型**: 只加载一次，常驻内存（LightGBM模型很小，<10MB）

### 5.2 内存估算

| 组件         | 数据量                           | 内存占用   |
| ------------ | -------------------------------- | ---------- |
| Trades缓冲区 | 100标的 × 10000条 × 100字节      | ~100MB     |
| 字段数据     | 100标的 × 1周期 × 62字段 × 8字节 | ~50KB      |
| 因子矩阵     | 50因子 × 100标的 × 8字节         | ~40KB      |
| 模型文件     | LightGBM模型                     | ~10MB      |
| **总计**     |                                  | **~110MB** |

**结论**: 对于租用服务器（通常2GB+内存），完全可接受

### 5.3 内存监控

```python
import psutil
import tracemalloc

class MemoryMonitor:
    def __init__(self):
        self.process = psutil.Process()
        tracemalloc.start()

    def get_memory_usage(self) -> dict:
        """获取内存使用情况"""
        mem_info = self.process.memory_info()
        current, peak = tracemalloc.get_traced_memory()

        return {
            "rss_mb": mem_info.rss / 1024 / 1024,  # 物理内存
            "vms_mb": mem_info.vms / 1024 / 1024,  # 虚拟内存
            "traced_current_mb": current / 1024 / 1024,
            "traced_peak_mb": peak / 1024 / 1024,
        }

    def log_memory(self, stage: str):
        """记录某个阶段的内存使用"""
        usage = self.get_memory_usage()
        logger.info(f"[{stage}] 内存使用: {usage['rss_mb']:.2f} MB")
```

---

## 6. 性能优化

### 6.1 计算优化

1. **并行计算**:
   - 字段聚合：多进程并行处理不同标的
   - 因子计算：多进程并行计算不同因子

2. **向量化操作**:
   - 使用NumPy/Polars的向量化函数
   - 避免Python循环

3. **增量计算**:
   - 字段数据只计算最新周期
   - 因子树状态可以保存，支持增量更新

### 6.2 I/O优化

1. **异步IO**: 使用`asyncio`实现非阻塞网络请求
2. **批量操作**: 订单批量提交
3. **连接池**: 复用数据库和API连接

### 6.3 预期性能

| 阶段     | 耗时（100标的，50因子） |
| -------- | ----------------------- |
| 数据采集 | 5分钟（异步，不阻塞）   |
| 字段聚合 | 3-5分钟（并行）         |
| 因子计算 | 5-8分钟（并行）         |
| 标准化   | <1秒                    |
| 模型预测 | <0.1秒                  |
| 仓位计算 | <0.1秒                  |
| 订单执行 | 2-5分钟（限价单挂单）   |
| **总计** | **15-23分钟**           |

**结论**: 在30分钟周期内完全可以完成

---

## 7. 容错与监控

### 7.1 容错机制

1. **数据缺失处理**:
   - 单个标的数据缺失：跳过该标的，不影响其他标的
   - 字段计算失败：使用上一周期的数据或默认值

2. **计算失败处理**:
   - 因子计算失败：记录日志，该因子值设为NaN
   - 模型预测失败：使用上一周期的预测结果

3. **订单失败处理**:
   - API调用失败：重试3次
   - 订单未成交：30秒后撤单，改用市价单

### 7.2 监控告警

```python
class Monitor:
    def __init__(self):
        self.alert_channels = []  # 告警渠道（邮件、微信、钉钉等）

    async def check_system_health(self):
        """检查系统健康状态"""
        checks = {
            "memory": self._check_memory(),
            "disk": self._check_disk(),
            "api_connection": await self._check_api(),
            "data_freshness": self._check_data_freshness(),
        }

        for check_name, result in checks.items():
            if not result["ok"]:
                await self._send_alert(f"{check_name} 检查失败: {result['message']}")

    def _check_memory(self) -> dict:
        """检查内存使用"""
        usage = psutil.virtual_memory()
        if usage.percent > 90:
            return {"ok": False, "message": f"内存使用率 {usage.percent}%"}
        return {"ok": True}

    def _check_data_freshness(self) -> dict:
        """检查数据新鲜度"""
        # 检查最新数据时间是否在5分钟内
        latest_time = self.data_collector.get_latest_timestamp()
        if (datetime.now() - latest_time).seconds > 300:
            return {"ok": False, "message": "数据超过5分钟未更新"}
        return {"ok": True}
```

### 7.3 日志记录

```python
# 使用结构化日志
import structlog

logger = structlog.get_logger()

logger.info(
    "cycle_completed",
    timestamp=datetime.now().isoformat(),
    symbols_processed=len(symbols),
    factors_calculated=len(factors),
    orders_placed=len(orders),
    execution_time_seconds=elapsed_time,
    memory_usage_mb=memory_usage,
)
```

---

## 8. 部署方案

### 8.1 单机部署（推荐初期）

**架构**:
```
┌─────────────────────────────────┐
│     租用服务器 (2GB+ RAM)        │
│                                 │
│  ┌───────────────────────────┐  │
│  │   实盘交易系统 (主进程)    │  │
│  │  - 数据采集                │  │
│  │  - 计算引擎                │  │
│  │  - 订单执行                │  │
│  └───────────────────────────┘  │
│                                 │
│  ┌───────────────────────────┐  │
│  │   监控进程 (独立)          │  │
│  │  - 健康检查                │  │
│  │  - 告警通知                │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
```

**启动脚本**:
```bash
#!/bin/bash
# start_trading_system.sh

# 激活虚拟环境
source venv/bin/activate

# 启动主进程（后台运行）
nohup python -m realtrade.main > logs/main.log 2>&1 &

# 启动监控进程（后台运行）
nohup python -m realtrade.monitor > logs/monitor.log 2>&1 &

echo "交易系统已启动"
echo "主进程 PID: $(pgrep -f 'realtrade.main')"
echo "监控进程 PID: $(pgrep -f 'realtrade.monitor')"
```

### 8.2 进程管理（使用systemd）

```ini
# /etc/systemd/system/realtrade.service
[Unit]
Description=Real-time Trading System
After=network.target

[Service]
Type=simple
User=trader
WorkingDirectory=/home/trader/realtrade
ExecStart=/home/trader/realtrade/venv/bin/python -m realtrade.main
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### 8.3 容器化部署（可选）

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制代码
COPY . .

# 启动命令
CMD ["python", "-m", "realtrade.main"]
```

---

## 9. 实施步骤

### 阶段1: 核心功能开发（2-3周）

1. **Week 1**:
   - 数据采集模块（WebSocket订阅）
   - 数据处理模块（字段聚合）

2. **Week 2**:
   - 因子计算模块
   - 模型预测模块

3. **Week 3**:
   - 仓位管理模块
   - 订单执行模块

### 阶段2: 测试与优化（1-2周）

1. **模拟交易测试**:
   - 使用历史数据回放
   - 验证计算正确性
   - 性能测试

2. **优化**:
   - 内存优化
   - 计算速度优化
   - 容错机制完善

### 阶段3: 小资金实盘（1周）

1. **小资金测试**:
   - 使用最小仓位（如100 USDT）
   - 监控系统稳定性
   - 收集实盘数据

2. **问题修复**:
   - 根据实盘反馈修复bug
   - 优化订单执行策略

### 阶段4: 正式上线（持续）

1. **逐步增加资金**
2. **持续监控和优化**

---

## 10. 风险控制

### 10.1 技术风险

1. **API限流**:
   - 实现请求频率控制
   - 使用指数退避重试

2. **网络中断**:
   - 自动重连机制
   - 本地缓存数据

3. **计算错误**:
   - 数据校验
   - 异常捕获和日志记录

### 10.2 交易风险

1. **仓位限制**:
   - 单标的最大仓位
   - 总仓位上限
   - 杠杆控制

2. **止损机制**:
   - 单笔交易最大亏损
   - 日累计亏损上限

3. **紧急停止**:
   - 手动停止开关
   - 异常情况自动平仓

---

## 11. 代码结构建议

```
realtrade/
├── __init__.py
├── main.py                 # 主入口
├── config.py               # 配置文件
├── collector/              # 数据采集
│   ├── __init__.py
│   ├── binance_collector.py
│   └── data_buffer.py
├── processor/              # 数据处理
│   ├── __init__.py
│   ├── field_aggregator.py
│   └── polars_utils.py
├── calculator/              # 因子计算
│   ├── __init__.py
│   ├── factor_calculator.py
│   └── cross_section.py
├── predictor/              # 模型预测
│   ├── __init__.py
│   └── model_predictor.py
├── position/               # 仓位管理
│   ├── __init__.py
│   └── position_manager.py
├── order/                  # 订单执行
│   ├── __init__.py
│   ├── order_manager.py
│   └── binance_client.py
├── monitor/                 # 监控告警
│   ├── __init__.py
│   ├── health_checker.py
│   └── alert_sender.py
└── utils/                  # 工具函数
    ├── __init__.py
    ├── logger.py
    └── state_manager.py
```

---

## 12. 总结

### 12.1 核心优势

1. **模块化设计**: 易于维护和扩展
2. **内存高效**: 只保留必要数据，总内存占用<200MB
3. **计算快速**: 并行计算 + 增量处理，15-23分钟完成
4. **容错完善**: 多层异常处理，单个失败不影响整体
5. **易于部署**: 单机即可运行，无需复杂架构

### 12.2 关键建议

1. **先做模拟交易**: 充分测试后再上实盘
2. **小资金起步**: 先用最小资金验证系统稳定性
3. **持续监控**: 7×24小时监控系统状态
4. **逐步优化**: 根据实盘反馈持续优化策略

### 12.3 后续扩展

1. **多策略支持**: 支持多个模型同时运行
2. **风险控制模块**: 更完善的风险管理
3. **回测对比**: 实时对比实盘和回测结果
4. **分布式部署**: 如果需要更大规模，可以拆分为多个服务

---

**报告完成时间**: 2025-11-20
**版本**: v1.0

