# 加密货币实盘交易系统架构设计报告（最终版 v3.0）

## 目录
- [1. 系统概述](#1-系统概述)
- [2. 核心设计原则](#2-核心设计原则)
- [3. 架构设计](#3-架构设计)
- [4. 接口抽象设计](#4-接口抽象设计)
- [5. 核心模块实现](#5-核心模块实现)
- [6. 配置与部署](#6-配置与部署)
- [7. 实施步骤](#7-实施步骤)

---

## 1. 系统概述

### 1.1 业务需求

- **交易频率**: 每30分钟生成一次交易信号
- **交易市场**: 加密货币永续期货市场（24小时交易）
- **支持的交易所**: Binance、OKX（可扩展）
- **核心流程**: 实时数据接收 → 字段计算 → 因子计算 → 截面标准化 → 模型预测 → 仓位计算 → 订单执行
- **策略类型**: 截面多空策略（根据预测排名选择top/bottom组）

### 1.2 关键特性

1. **解耦合设计**: 行情系统、交易系统、预测模型完全解耦
2. **高可扩展性**: 支持多交易所、多模型
3. **灵活配置**: 行情和交易可来自不同交易所
4. **状态管理**: FactorTree内部维护历史，其他状态在内存
5. **Warmup机制**: 因子预热后才开始交易

### 1.3 技术挑战

1. **抽象接口设计**: 定义清晰的抽象层，支持多种实现
2. **数据格式统一**: 不同交易所的数据格式需要统一
3. **状态一致性**: 确保数据时间对齐和模型输入一致性
4. **性能优化**: 30分钟内完成所有计算并下单
5. **容错机制**: 单个模块失败不影响整体系统

---

## 2. 核心设计原则

### 2.1 SOLID原则

1. **单一职责原则** (SRP)
   - 每个类只负责一个功能
   - 行情采集、字段聚合、因子计算、模型预测、订单执行各自独立

2. **开闭原则** (OCP)
   - 对扩展开放，对修改关闭
   - 新增交易所或模型不需要修改核心代码

3. **里氏替换原则** (LSP)
   - 所有实现都可以替换抽象接口
   - Binance和OKX可以无缝切换

4. **接口隔离原则** (ISP)
   - 接口职责单一
   - 行情接口、交易接口、模型接口分离

5. **依赖倒置原则** (DIP)
   - 依赖抽象而非具体实现
   - 核心逻辑依赖接口，不依赖具体交易所

### 2.2 设计模式

1. **工厂模式**: 创建不同交易所和模型的实例
2. **策略模式**: 不同的仓位计算策略
3. **模板方法模式**: 统一的交易流程模板
4. **适配器模式**: 统一不同交易所的数据格式

---

## 3. 架构设计

### 3.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        实盘交易系统                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌────────────────────  抽象层  ─────────────────────┐           │
│  │                                                    │           │
│  │  IMarketDataSource    IOrderExecutor   IPredictor │           │
│  │  (行情数据源接口)     (订单执行接口)   (预测模型) │           │
│  │                                                    │           │
│  └────────────────────────────────────────────────────┘           │
│           ▲                    ▲              ▲                   │
│           │                    │              │                   │
│  ┌────────┴────────┐  ┌────────┴──────┐  ┌───┴────────────┐     │
│  │  Binance  OKX   │  │ Binance  OKX  │  │  LGBM   MLP    │     │
│  │  实现     实现   │  │ 实现     实现  │  │  实现   实现   │     │
│  └─────────────────┘  └───────────────┘  └────────────────┘     │
│                                                                   │
│  ┌────────────────────  核心业务层  ────────────────────┐        │
│  │                                                       │        │
│  │  DataCollector → FieldAggregator → FactorTreeManager │        │
│  │       ↓                                               │        │
│  │  SignalGenerator → PositionManager → OrderManager    │        │
│  │                                                       │        │
│  └───────────────────────────────────────────────────────┘        │
│                                                                   │
│  ┌────────────────────  支撑层  ────────────────────────┐        │
│  │                                                       │        │
│  │  TimeAligner  │  BucketThresholdLoader  │  Warmup   │        │
│  │  Normalizer   │  StateManager           │  Monitor   │        │
│  │                                                       │        │
│  └───────────────────────────────────────────────────────┘        │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 数据流

```
行情数据源 (Binance/OKX)
    │
    ├─> WebSocket Trades
    │
    ▼
DataCollector (35分钟trades缓冲)
    │
    ▼
FieldAggregator (计算62个字段)
    │
    ▼
FactorTreeManager (计算因子，内部维护历史状态)
    │
    ▼
Normalizer (截面rank标准化)
    │
    ▼
SignalGenerator (使用IPredictor预测)
    │
    ▼
PositionManager (计算目标仓位)
    │
    ▼
OrderManager (使用IOrderExecutor下单)
    │
    ▼
交易执行 (Binance/OKX)
```

---

## 4. 接口抽象设计

### 4.1 行情数据源接口

```python
from abc import ABC, abstractmethod
from typing import Dict, List
from datetime import datetime
import asyncio

class Trade:
    """统一的Trade数据结构"""
    def __init__(self,
                 timestamp: datetime,
                 price: float,
                 qty: float,
                 amount: float,
                 is_buyer_maker: bool):
        self.timestamp = timestamp
        self.price = price
        self.qty = qty
        self.amount = amount
        self.is_buyer_maker = is_buyer_maker

class IMarketDataSource(ABC):
    """行情数据源抽象接口"""

    @abstractmethod
    async def connect(self, symbols: List[str]):
        """
        建立WebSocket连接

        Args:
            symbols: 交易对列表
        """
        pass

    @abstractmethod
    async def subscribe_trades(self, symbol: str) -> asyncio.Queue:
        """
        订阅trades数据

        Args:
            symbol: 交易对

        Returns:
            异步队列，接收Trade对象
        """
        pass

    @abstractmethod
    async def disconnect(self):
        """断开连接"""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """检查连接状态"""
        pass
```

#### 4.1.1 Binance实现

```python
import websockets
import json
import pytz
from datetime import datetime

class BinanceMarketDataSource(IMarketDataSource):
    """Binance行情数据源"""

    def __init__(self):
        self.ws_url = "wss://fstream.binance.com/ws"
        self.connections = {}
        self.queues = {}
        self._connected = False

    async def connect(self, symbols: List[str]):
        """建立连接"""
        self._connected = True
        logger.info(f"Binance行情数据源已连接: {len(symbols)} 个symbol")

    async def subscribe_trades(self, symbol: str) -> asyncio.Queue:
        """订阅trades"""
        queue = asyncio.Queue(maxsize=10000)
        self.queues[symbol] = queue

        # 启动WebSocket订阅任务
        asyncio.create_task(self._ws_listen(symbol, queue))

        return queue

    async def _ws_listen(self, symbol: str, queue: asyncio.Queue):
        """WebSocket监听任务"""
        stream = f"{symbol.lower()}@trade"
        url = f"{self.ws_url}/{stream}"

        while self._connected:
            try:
                async with websockets.connect(url) as ws:
                    logger.info(f"Binance WebSocket已连接: {symbol}")

                    async for message in ws:
                        if not self._connected:
                            break

                        data = json.loads(message)
                        trade = self._parse_trade(data)

                        # 如果队列满了，移除旧数据
                        if queue.full():
                            try:
                                queue.get_nowait()
                            except:
                                pass

                        await queue.put(trade)

            except Exception as e:
                logger.error(f"Binance WebSocket错误 {symbol}: {e}")
                await asyncio.sleep(5)  # 重连延迟

    def _parse_trade(self, data: dict) -> Trade:
        """解析Binance trade消息"""
        return Trade(
            timestamp=datetime.fromtimestamp(data['T'] / 1000, tz=pytz.UTC),
            price=float(data['p']),
            qty=float(data['q']),
            amount=float(data['p']) * float(data['q']),
            is_buyer_maker=data['m']
        )

    async def disconnect(self):
        """断开连接"""
        self._connected = False
        logger.info("Binance行情数据源已断开")

    def is_connected(self) -> bool:
        return self._connected
```

#### 4.1.2 OKX实现

```python
class OKXMarketDataSource(IMarketDataSource):
    """OKX行情数据源"""

    def __init__(self):
        self.ws_url = "wss://ws.okx.com:8443/ws/v5/public"
        self.connections = {}
        self.queues = {}
        self._connected = False

    async def connect(self, symbols: List[str]):
        """建立连接"""
        self._connected = True
        logger.info(f"OKX行情数据源已连接: {len(symbols)} 个symbol")

    async def subscribe_trades(self, symbol: str) -> asyncio.Queue:
        """订阅trades"""
        queue = asyncio.Queue(maxsize=10000)
        self.queues[symbol] = queue

        # 启动WebSocket订阅任务
        asyncio.create_task(self._ws_listen(symbol, queue))

        return queue

    async def _ws_listen(self, symbol: str, queue: asyncio.Queue):
        """WebSocket监听任务"""
        # OKX的symbol格式转换: BTCUSDT -> BTC-USDT-SWAP
        inst_id = self._convert_symbol(symbol)

        while self._connected:
            try:
                async with websockets.connect(self.ws_url) as ws:
                    # 订阅trades
                    subscribe_msg = {
                        "op": "subscribe",
                        "args": [{
                            "channel": "trades",
                            "instId": inst_id
                        }]
                    }
                    await ws.send(json.dumps(subscribe_msg))
                    logger.info(f"OKX WebSocket已连接: {symbol}")

                    async for message in ws:
                        if not self._connected:
                            break

                        data = json.loads(message)

                        # 跳过订阅确认消息
                        if 'event' in data:
                            continue

                        # 解析trades数据
                        if 'data' in data:
                            for trade_data in data['data']:
                                trade = self._parse_trade(trade_data)

                                if queue.full():
                                    try:
                                        queue.get_nowait()
                                    except:
                                        pass

                                await queue.put(trade)

            except Exception as e:
                logger.error(f"OKX WebSocket错误 {symbol}: {e}")
                await asyncio.sleep(5)

    def _convert_symbol(self, symbol: str) -> str:
        """转换symbol格式: BTCUSDT -> BTC-USDT-SWAP"""
        # 简化处理，实际需要更复杂的逻辑
        if symbol.endswith("USDT"):
            base = symbol[:-4]
            return f"{base}-USDT-SWAP"
        return symbol

    def _parse_trade(self, data: dict) -> Trade:
        """解析OKX trade消息"""
        return Trade(
            timestamp=datetime.fromtimestamp(int(data['ts']) / 1000, tz=pytz.UTC),
            price=float(data['px']),
            qty=float(data['sz']),
            amount=float(data['px']) * float(data['sz']),
            is_buyer_maker=(data['side'] == 'sell')
        )

    async def disconnect(self):
        self._connected = False
        logger.info("OKX行情数据源已断开")

    def is_connected(self) -> bool:
        return self._connected
```

### 4.2 订单执行接口

```python
from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass

class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"

class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"

class OrderStatus(Enum):
    NEW = "NEW"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"

@dataclass
class Order:
    """统一的订单结构"""
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: float = None  # 限价单需要
    order_id: str = None
    status: OrderStatus = OrderStatus.NEW
    filled_qty: float = 0.0
    avg_price: float = 0.0

class IOrderExecutor(ABC):
    """订单执行抽象接口"""

    @abstractmethod
    async def initialize(self, api_key: str, api_secret: str):
        """
        初始化API连接

        Args:
            api_key: API密钥
            api_secret: API密钥
        """
        pass

    @abstractmethod
    async def place_order(self, order: Order) -> Order:
        """
        下单

        Args:
            order: 订单对象

        Returns:
            更新后的订单对象（包含order_id）
        """
        pass

    @abstractmethod
    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """
        取消订单

        Args:
            symbol: 交易对
            order_id: 订单ID

        Returns:
            是否成功
        """
        pass

    @abstractmethod
    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """
        查询订单状态

        Args:
            symbol: 交易对
            order_id: 订单ID

        Returns:
            订单状态
        """
        pass

    @abstractmethod
    async def get_positions(self) -> Dict[str, float]:
        """
        获取当前持仓

        Returns:
            {symbol: position} 字典
        """
        pass

    @abstractmethod
    async def get_current_price(self, symbol: str) -> float:
        """
        获取当前价格

        Args:
            symbol: 交易对

        Returns:
            当前价格
        """
        pass
```

#### 4.2.1 Binance实现

```python
from binance.um_futures import UMFutures

class BinanceOrderExecutor(IOrderExecutor):
    """Binance订单执行"""

    def __init__(self):
        self.client = None

    async def initialize(self, api_key: str, api_secret: str):
        """初始化"""
        self.client = UMFutures(key=api_key, secret=api_secret)
        logger.info("Binance交易执行器已初始化")

    async def place_order(self, order: Order) -> Order:
        """下单"""
        try:
            params = {
                "symbol": order.symbol,
                "side": order.side.value,
                "type": order.order_type.value,
                "quantity": order.quantity,
            }

            if order.order_type == OrderType.LIMIT:
                params["price"] = order.price
                params["timeInForce"] = "GTC"

            response = self.client.new_order(**params)

            order.order_id = str(response['orderId'])
            order.status = OrderStatus[response['status']]

            logger.info(f"Binance下单成功: {order.symbol} {order.side.value} {order.quantity}")

            return order

        except Exception as e:
            logger.error(f"Binance下单失败: {e}")
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """取消订单"""
        try:
            self.client.cancel_order(symbol=symbol, orderId=order_id)
            logger.info(f"Binance取消订单: {symbol} {order_id}")
            return True
        except Exception as e:
            logger.error(f"Binance取消订单失败: {e}")
            return False

    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """查询订单状态"""
        try:
            response = self.client.query_order(symbol=symbol, orderId=order_id)
            return OrderStatus[response['status']]
        except Exception as e:
            logger.error(f"Binance查询订单失败: {e}")
            return OrderStatus.REJECTED

    async def get_positions(self) -> Dict[str, float]:
        """获取持仓"""
        try:
            positions = self.client.get_position_risk()
            result = {}
            for pos in positions:
                qty = float(pos['positionAmt'])
                if abs(qty) > 1e-8:  # 过滤零仓位
                    result[pos['symbol']] = qty
            return result
        except Exception as e:
            logger.error(f"Binance获取持仓失败: {e}")
            return {}

    async def get_current_price(self, symbol: str) -> float:
        """获取当前价格"""
        try:
            ticker = self.client.ticker_price(symbol=symbol)
            return float(ticker['price'])
        except Exception as e:
            logger.error(f"Binance获取价格失败: {e}")
            return 0.0
```

#### 4.2.2 OKX实现

```python
import okx.Account as Account
import okx.Trade as Trade

class OKXOrderExecutor(IOrderExecutor):
    """OKX订单执行"""

    def __init__(self):
        self.trade_api = None
        self.account_api = None

    async def initialize(self, api_key: str, api_secret: str, passphrase: str = None):
        """初始化（OKX需要额外的passphrase）"""
        self.trade_api = Trade.TradeAPI(api_key, api_secret, passphrase, False, '0')
        self.account_api = Account.AccountAPI(api_key, api_secret, passphrase, False, '0')
        logger.info("OKX交易执行器已初始化")

    async def place_order(self, order: Order) -> Order:
        """下单"""
        try:
            # 转换symbol格式
            inst_id = self._convert_symbol(order.symbol)

            params = {
                "instId": inst_id,
                "tdMode": "cross",  # 全仓模式
                "side": "buy" if order.side == OrderSide.BUY else "sell",
                "ordType": "market" if order.order_type == OrderType.MARKET else "limit",
                "sz": str(order.quantity),
            }

            if order.order_type == OrderType.LIMIT:
                params["px"] = str(order.price)

            response = self.trade_api.place_order(**params)

            if response['code'] == '0':
                order.order_id = response['data'][0]['ordId']
                order.status = OrderStatus.NEW
                logger.info(f"OKX下单成功: {order.symbol} {order.side.value} {order.quantity}")
            else:
                logger.error(f"OKX下单失败: {response['msg']}")
                order.status = OrderStatus.REJECTED

            return order

        except Exception as e:
            logger.error(f"OKX下单失败: {e}")
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """取消订单"""
        try:
            inst_id = self._convert_symbol(symbol)
            response = self.trade_api.cancel_order(instId=inst_id, ordId=order_id)
            return response['code'] == '0'
        except Exception as e:
            logger.error(f"OKX取消订单失败: {e}")
            return False

    async def get_order_status(self, symbol: str, order_id: str) -> OrderStatus:
        """查询订单状态"""
        try:
            inst_id = self._convert_symbol(symbol)
            response = self.trade_api.get_order(instId=inst_id, ordId=order_id)

            if response['code'] == '0':
                status_map = {
                    'live': OrderStatus.NEW,
                    'partially_filled': OrderStatus.PARTIALLY_FILLED,
                    'filled': OrderStatus.FILLED,
                    'canceled': OrderStatus.CANCELED,
                }
                return status_map.get(response['data'][0]['state'], OrderStatus.REJECTED)

            return OrderStatus.REJECTED
        except Exception as e:
            logger.error(f"OKX查询订单失败: {e}")
            return OrderStatus.REJECTED

    async def get_positions(self) -> Dict[str, float]:
        """获取持仓"""
        try:
            response = self.account_api.get_positions()
            result = {}
            if response['code'] == '0':
                for pos in response['data']:
                    qty = float(pos['pos'])
                    if abs(qty) > 1e-8:
                        # 转换回标准symbol格式
                        symbol = self._convert_symbol_back(pos['instId'])
                        result[symbol] = qty
            return result
        except Exception as e:
            logger.error(f"OKX获取持仓失败: {e}")
            return {}

    async def get_current_price(self, symbol: str) -> float:
        """获取当前价格"""
        try:
            inst_id = self._convert_symbol(symbol)
            response = self.trade_api.get_ticker(instId=inst_id)
            if response['code'] == '0':
                return float(response['data'][0]['last'])
            return 0.0
        except Exception as e:
            logger.error(f"OKX获取价格失败: {e}")
            return 0.0

    def _convert_symbol(self, symbol: str) -> str:
        """BTCUSDT -> BTC-USDT-SWAP"""
        if symbol.endswith("USDT"):
            base = symbol[:-4]
            return f"{base}-USDT-SWAP"
        return symbol

    def _convert_symbol_back(self, inst_id: str) -> str:
        """BTC-USDT-SWAP -> BTCUSDT"""
        parts = inst_id.split('-')
        if len(parts) >= 2:
            return f"{parts[0]}{parts[1]}"
        return inst_id
```

### 4.3 预测模型接口

```python
from abc import ABC, abstractmethod
import numpy as np

class IPredictor(ABC):
    """预测模型抽象接口"""

    @abstractmethod
    def load_model(self, model_path: str, config: dict = None):
        """
        加载模型

        Args:
            model_path: 模型路径（文件或目录）
            config: 额外配置
        """
        pass

    @abstractmethod
    def predict(self,
                normalized_factors: np.ndarray,
                factor_expressions: List[str],
                symbols: List[str]) -> np.ndarray:
        """
        预测收益率

        Args:
            normalized_factors: 标准化后的因子值，shape (n_factors, n_symbols)
            factor_expressions: 因子表达式列表（用于验证顺序）
            symbols: symbol列表（用于处理顺序差异）

        Returns:
            predictions: shape (n_symbols,)
        """
        pass

    @abstractmethod
    def get_model_info(self) -> dict:
        """
        获取模型信息

        Returns:
            包含模型类型、参数等信息的字典
        """
        pass
```

#### 4.3.1 LGBM实现

```python
import lightgbm as lgb
import json

class LGBMPredictor(IPredictor):
    """LightGBM预测器"""

    def __init__(self):
        self.model = None
        self.factor_idx_dict = None
        self.train_symbol_idx_dict = None
        self.n_factors = 0

    def load_model(self, model_path: str, config: dict = None):
        """
        加载LGBM模型

        Args:
            model_path: 模型目录路径（包含model.txt, factor_idx_dict.json, symbol_idx_dict.json）
            config: 额外配置（未使用）
        """
        # 加载模型
        model_file = os.path.join(model_path, "model.txt")
        self.model = lgb.Booster(model_file=model_file)
        self.n_factors = self.model.num_feature()

        # 加载因子索引字典
        with open(os.path.join(model_path, "factor_idx_dict.json"), 'r') as f:
            self.factor_idx_dict = json.load(f)

        # 加载symbol索引字典
        with open(os.path.join(model_path, "symbol_idx_dict.json"), 'r') as f:
            self.train_symbol_idx_dict = json.load(f)

        logger.info(f"LGBM模型加载成功: {self.n_factors} 个因子, {len(self.train_symbol_idx_dict)} 个训练symbol")

    def predict(self,
                normalized_factors: np.ndarray,
                factor_expressions: List[str],
                symbols: List[str]) -> np.ndarray:
        """预测"""
        # 验证因子顺序
        for i, expr in enumerate(factor_expressions):
            if self.factor_idx_dict.get(expr) != i:
                raise ValueError(f"因子顺序不匹配: {expr}")

        # 处理symbol顺序差异
        n_symbols = len(symbols)
        train_n_symbols = len(self.train_symbol_idx_dict)

        # 构建训练时symbol顺序的因子矩阵
        factor_matrix_train_order = np.full((self.n_factors, train_n_symbols), np.nan)

        for j, symbol in enumerate(symbols):
            if symbol in self.train_symbol_idx_dict:
                train_idx = self.train_symbol_idx_dict[symbol]
                factor_matrix_train_order[:, train_idx] = normalized_factors[:, j]

        # 重塑并预测
        X = factor_matrix_train_order.T  # (n_symbols_train, n_factors)
        predictions_train = self.model.predict(X, num_iteration=self.model.best_iteration)

        # 映射回实盘symbol顺序
        predictions_real = np.full(n_symbols, np.nan)
        for j, symbol in enumerate(symbols):
            if symbol in self.train_symbol_idx_dict:
                train_idx = self.train_symbol_idx_dict[symbol]
                predictions_real[j] = predictions_train[train_idx]

        return predictions_real

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return {
            "model_type": "LightGBM",
            "n_factors": self.n_factors,
            "n_train_symbols": len(self.train_symbol_idx_dict),
            "best_iteration": self.model.best_iteration if self.model else None,
        }
```

#### 4.3.2 MLP实现

```python
import torch
import torch.nn as nn

class MLPPredictor(IPredictor):
    """MLP神经网络预测器"""

    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.factor_idx_dict = None
        self.train_symbol_idx_dict = None
        self.n_factors = 0

    def load_model(self, model_path: str, config: dict = None):
        """
        加载MLP模型

        Args:
            model_path: 模型目录路径（包含model.pth, factor_idx_dict.json, symbol_idx_dict.json）
            config: 模型配置（hidden_dim, n_layers等）
        """
        # 加载配置
        config = config or {}
        hidden_dim = config.get('hidden_dim', None)
        n_layers = config.get('n_layers', 1)
        dropout = config.get('dropout', 0.0)

        # 加载因子和symbol字典
        with open(os.path.join(model_path, "factor_idx_dict.json"), 'r') as f:
            self.factor_idx_dict = json.load(f)

        with open(os.path.join(model_path, "symbol_idx_dict.json"), 'r') as f:
            self.train_symbol_idx_dict = json.load(f)

        self.n_factors = len(self.factor_idx_dict)

        # 创建模型结构（需要与训练时一致）
        from model.mlp_cs import SimpleMLP
        self.model = SimpleMLP(
            n_factors=self.n_factors,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout
        )

        # 加载权重
        model_file = os.path.join(model_path, "model.pth")
        self.model.load_state_dict(torch.load(model_file, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"MLP模型加载成功: {self.n_factors} 个因子, {len(self.train_symbol_idx_dict)} 个训练symbol")

    def predict(self,
                normalized_factors: np.ndarray,
                factor_expressions: List[str],
                symbols: List[str]) -> np.ndarray:
        """预测"""
        # 验证因子顺序
        for i, expr in enumerate(factor_expressions):
            if self.factor_idx_dict.get(expr) != i:
                raise ValueError(f"因子顺序不匹配: {expr}")

        # 处理symbol顺序差异
        n_symbols = len(symbols)
        train_n_symbols = len(self.train_symbol_idx_dict)

        # 构建训练时symbol顺序的因子矩阵
        factor_matrix_train_order = np.full((self.n_factors, train_n_symbols), np.nan)

        for j, symbol in enumerate(symbols):
            if symbol in self.train_symbol_idx_dict:
                train_idx = self.train_symbol_idx_dict[symbol]
                factor_matrix_train_order[:, train_idx] = normalized_factors[:, j]

        # 转换为torch tensor
        # MLP输入: (1, n_factors, n_symbols_train)
        X = torch.FloatTensor(factor_matrix_train_order).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            predictions_train = self.model(X).cpu().numpy()[0]  # (n_symbols_train,)

        # 映射回实盘symbol顺序
        predictions_real = np.full(n_symbols, np.nan)
        for j, symbol in enumerate(symbols):
            if symbol in self.train_symbol_idx_dict:
                train_idx = self.train_symbol_idx_dict[symbol]
                predictions_real[j] = predictions_train[train_idx]

        return predictions_real

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return {
            "model_type": "MLP",
            "n_factors": self.n_factors,
            "n_train_symbols": len(self.train_symbol_idx_dict),
            "device": self.device,
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }
```

### 4.4 工厂类

```python
class MarketDataSourceFactory:
    """行情数据源工厂"""

    @staticmethod
    def create(source_type: str) -> IMarketDataSource:
        """
        创建行情数据源

        Args:
            source_type: 数据源类型（"binance"或"okx"）

        Returns:
            IMarketDataSource实例
        """
        if source_type.lower() == "binance":
            return BinanceMarketDataSource()
        elif source_type.lower() == "okx":
            return OKXMarketDataSource()
        else:
            raise ValueError(f"不支持的行情数据源: {source_type}")

class OrderExecutorFactory:
    """订单执行器工厂"""

    @staticmethod
    def create(executor_type: str) -> IOrderExecutor:
        """
        创建订单执行器

        Args:
            executor_type: 执行器类型（"binance"或"okx"）

        Returns:
            IOrderExecutor实例
        """
        if executor_type.lower() == "binance":
            return BinanceOrderExecutor()
        elif executor_type.lower() == "okx":
            return OKXOrderExecutor()
        else:
            raise ValueError(f"不支持的订单执行器: {executor_type}")

class PredictorFactory:
    """预测器工厂"""

    @staticmethod
    def create(model_type: str) -> IPredictor:
        """
        创建预测器

        Args:
            model_type: 模型类型（"lgbm"或"mlp"）

        Returns:
            IPredictor实例
        """
        if model_type.lower() == "lgbm":
            return LGBMPredictor()
        elif model_type.lower() == "mlp":
            return MLPPredictor()
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
```

---

## 5. 核心模块实现

### 5.1 时间对齐工具

```python
from datetime import datetime, timedelta

class TimeAligner:
    """时间对齐工具"""

    @staticmethod
    def get_current_period_timestamp(dt: datetime) -> datetime:
        """获取当前时间所属的30分钟周期开始时间"""
        dt = dt.replace(second=0, microsecond=0)
        minute = (dt.minute // 30) * 30
        return dt.replace(minute=minute)

    @staticmethod
    def get_next_period_timestamp(dt: datetime) -> datetime:
        """获取下一个30分钟周期开始时间"""
        current = TimeAligner.get_current_period_timestamp(dt)
        return current + timedelta(minutes=30)
```

### 5.2 数据采集器（使用接口）

```python
from collections import deque
from datetime import datetime, timedelta

class DataCollector:
    """数据采集器（解耦合版本）"""

    def __init__(self,
                 symbols: List[str],
                 market_data_source: IMarketDataSource,
                 buffer_minutes: int = 35):
        """
        Args:
            symbols: 交易对列表
            market_data_source: 行情数据源（接口）
            buffer_minutes: 缓冲时间（分钟）
        """
        self.symbols = symbols
        self.market_data_source = market_data_source
        self.buffer_minutes = buffer_minutes

        # 交易数据缓冲区
        self.trade_buffers = {symbol: deque() for symbol in symbols}
        self.running = False

    async def start(self):
        """启动数据采集"""
        self.running = True

        # 连接行情数据源
        await self.market_data_source.connect(self.symbols)

        # 订阅所有symbol的trades
        for symbol in self.symbols:
            queue = await self.market_data_source.subscribe_trades(symbol)
            asyncio.create_task(self._consume_trades(symbol, queue))

        # 启动清理任务
        asyncio.create_task(self._periodic_cleanup())

        logger.info(f"数据采集器已启动: {len(self.symbols)} 个symbol")

    async def _consume_trades(self, symbol: str, queue: asyncio.Queue):
        """消费trades数据"""
        while self.running:
            try:
                trade = await queue.get()
                self.trade_buffers[symbol].append(trade)
            except Exception as e:
                logger.error(f"消费trades失败 {symbol}: {e}")

    async def _periodic_cleanup(self):
        """定期清理过期数据"""
        while self.running:
            await asyncio.sleep(300)  # 每5分钟清理一次

            cutoff_time = datetime.now() - timedelta(minutes=self.buffer_minutes)

            for symbol in self.symbols:
                buffer = self.trade_buffers[symbol]
                while buffer and buffer[0].timestamp < cutoff_time:
                    buffer.popleft()

            logger.debug(f"清理完成，保留最近 {self.buffer_minutes} 分钟数据")

    def get_trades_for_period(self,
                              symbol: str,
                              period_start: datetime,
                              period_end: datetime) -> List[Trade]:
        """
        获取指定周期的trades

        Args:
            symbol: 交易对
            period_start: 周期开始时间
            period_end: 周期结束时间

        Returns:
            Trade对象列表
        """
        trades = list(self.trade_buffers[symbol])
        return [
            t for t in trades
            if period_start <= t.timestamp < period_end
        ]

    async def stop(self):
        """停止数据采集"""
        self.running = False
        await self.market_data_source.disconnect()
        logger.info("数据采集器已停止")
```

### 5.3 分桶阈值加载器

```python
import json

class BucketThresholdLoader:
    """分桶阈值加载器"""

    def __init__(self, threshold_file: str = "config/bucket_thresholds.json"):
        self.threshold_file = threshold_file

        if not os.path.exists(threshold_file):
            raise FileNotFoundError(
                f"分桶阈值文件不存在: {threshold_file}\n"
                f"请先运行预计算脚本生成该文件"
            )

        with open(threshold_file, 'r') as f:
            self.thresholds = json.load(f)

        logger.info(f"加载分桶阈值: {len(self.thresholds)} 个symbol")

    def get_thresholds(self, symbol: str) -> Tuple[float, ...]:
        """获取指定symbol的分桶阈值"""
        if symbol not in self.thresholds:
            logger.warning(f"{symbol} 没有预计算的阈值，使用默认值")
            return (100.0, 500.0, 5000.0, 50000.0)

        return tuple(self.thresholds[symbol])
```

### 5.4 字段聚合器

```python
import polars as pl

class FieldAggregator:
    """字段聚合器"""

    def __init__(self,
                 threshold_loader: BucketThresholdLoader,
                 frequency: str = "30m"):
        self.threshold_loader = threshold_loader
        self.frequency = frequency

    def aggregate_period(self,
                        symbol: str,
                        trades: List[Trade],
                        period_start: datetime) -> pl.DataFrame:
        """
        聚合单个周期的字段数据

        Args:
            symbol: 交易对
            trades: Trade对象列表
            period_start: 周期开始时间

        Returns:
            字段DataFrame（只包含一行）
        """
        if len(trades) == 0:
            logger.warning(f"{symbol} 该周期没有trades数据")
            return None

        # 转换为Polars DataFrame
        df = pl.DataFrame([
            {
                'timestamp': t.timestamp,
                'price': t.price,
                'qty': t.qty,
                'amount': t.amount,
                'is_buyer_maker': t.is_buyer_maker
            }
            for t in trades
        ])

        # 获取分桶阈值
        thresholds = self.threshold_loader.get_thresholds(symbol)

        # 添加分桶标签
        df = self._add_bucket_labels(df, thresholds)

        # 聚合字段（复用existing逻辑）
        field_df = self._aggregate_fields(df, period_start)

        return field_df

    def _add_bucket_labels(self, df: pl.DataFrame, thresholds: Tuple[float, ...]) -> pl.DataFrame:
        """添加分桶标签"""
        q10, q30, q80, q95 = thresholds

        df = df.with_columns([
            pl.when(pl.col("amount") < q10).then(pl.lit("tiny"))
            .when(pl.col("amount") < q30).then(pl.lit("small"))
            .when(pl.col("amount") < q80).then(pl.lit("mid"))
            .when(pl.col("amount") < q95).then(pl.lit("large"))
            .otherwise(pl.lit("huge"))
            .alias("bucket")
        ])

        return df

    def _aggregate_fields(self, df: pl.DataFrame, period_start: datetime) -> pl.DataFrame:
        """聚合字段（复用现有逻辑）"""
        # 这里复用simple_trades_field_pl.py中的逻辑
        # 返回一行数据：当前周期的62个字段
        pass
```

### 5.5 因子树管理器

```python
import factor_tree as ft

class FactorTreeManager:
    """因子树管理器"""

    def __init__(self,
                 factor_expressions: List[str],
                 symbols: List[str],
                 state_dir: str = "cache/factor_tree_states"):
        self.factor_expressions = factor_expressions
        self.symbols = symbols
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)

        # 创建因子树
        self.factor_trees = {}
        for expr in factor_expressions:
            tree = ft.FactorTree(len(symbols))
            tree.create_tree(expr)
            self.factor_trees[expr] = tree

        # 加载历史状态
        self._load_states()

        logger.info(f"因子树管理器初始化: {len(factor_expressions)} 个因子")

    def _load_states(self):
        """加载历史状态"""
        for expr in self.factor_expressions:
            state_file = os.path.join(
                self.state_dir,
                f"factor_{hash(expr) & 0x7FFFFFFF}.state"
            )
            if os.path.exists(state_file):
                try:
                    self.factor_trees[expr].load_checkpoint(state_file)
                    logger.info(f"加载因子树状态: {expr[:50]}...")
                except Exception as e:
                    logger.warning(f"加载状态失败 {expr[:50]}: {e}")

    def save_states(self):
        """保存状态"""
        for expr, tree in self.factor_trees.items():
            state_file = os.path.join(
                self.state_dir,
                f"factor_{hash(expr) & 0x7FFFFFFF}.state"
            )
            try:
                tree.save_checkpoint(state_file)
            except Exception as e:
                logger.error(f"保存状态失败 {expr[:50]}: {e}")

    def compute_all_factors(self, field_data_dict: Dict[str, pl.DataFrame]) -> np.ndarray:
        """
        计算所有因子

        Args:
            field_data_dict: {symbol: field_df} 最新字段数据

        Returns:
            factor_matrix: shape (n_factors, n_symbols)
        """
        n_factors = len(self.factor_expressions)
        n_symbols = len(self.symbols)
        factor_matrix = np.full((n_factors, n_symbols), np.nan)

        # 提取输入字段
        input_fields = self._extract_input_fields()

        # 构建截面数据
        cross_section_data = {}
        for field in input_fields:
            field_values = []
            for symbol in self.symbols:
                if symbol in field_data_dict and field_data_dict[symbol] is not None:
                    value = field_data_dict[symbol][field][0]
                    field_values.append(value if not np.isnan(value) else np.nan)
                else:
                    field_values.append(np.nan)

            cross_section_data[field] = np.array(field_values, dtype=np.float64)

        # 计算因子
        for i, expr in enumerate(self.factor_expressions):
            try:
                tree = self.factor_trees[expr]
                factor_values = tree.update(cross_section_data)
                factor_matrix[i, :] = factor_values
            except Exception as e:
                logger.error(f"计算因子失败 {expr[:50]}: {e}")
                factor_matrix[i, :] = np.nan

        return factor_matrix

    def _extract_input_fields(self) -> List[str]:
        """提取所需的输入字段"""
        input_fields = set()
        for expr in self.factor_expressions:
            fields = ft.FactorTree.GetInputNames(expr)
            input_fields.update(fields)
        return list(input_fields)
```

### 5.6 信号生成器（使用接口）

```python
class SignalGenerator:
    """信号生成器（使用预测器接口）"""

    def __init__(self,
                 predictor: IPredictor,
                 factor_expressions: List[str],
                 symbols: List[str]):
        """
        Args:
            predictor: 预测器接口
            factor_expressions: 因子表达式列表
            symbols: symbol列表
        """
        self.predictor = predictor
        self.factor_expressions = factor_expressions
        self.symbols = symbols

        # 获取模型信息
        model_info = predictor.get_model_info()
        logger.info(f"信号生成器初始化: {model_info}")

    def generate_signals(self, normalized_factors: np.ndarray) -> np.ndarray:
        """
        生成信号（预测收益率）

        Args:
            normalized_factors: 标准化后的因子，shape (n_factors, n_symbols)

        Returns:
            predictions: 预测收益率，shape (n_symbols,)
        """
        try:
            predictions = self.predictor.predict(
                normalized_factors,
                self.factor_expressions,
                self.symbols
            )
            return predictions
        except Exception as e:
            logger.error(f"信号生成失败: {e}")
            return np.full(len(self.symbols), np.nan)
```

### 5.7 仓位管理器

```python
class PositionManager:
    """仓位管理器"""

    def __init__(self,
                 seg_num: int = 20,
                 long_segments: List[int] = None,
                 short_segments: List[int] = None,
                 max_position_per_symbol: float = 0.1):
        self.seg_num = seg_num
        self.long_segments = long_segments or [seg_num - 1]
        self.short_segments = short_segments or [0]
        self.max_position_per_symbol = max_position_per_symbol

    def calculate_target_positions(self,
                                  predictions: np.ndarray,
                                  symbols: List[str]) -> Dict[str, float]:
        """
        计算目标仓位

        Args:
            predictions: 预测收益率，shape (n_symbols,)
            symbols: symbol列表

        Returns:
            target_positions: {symbol: position}
        """
        n_symbols = len(predictions)
        valid_mask = ~np.isnan(predictions)

        if valid_mask.sum() < self.seg_num:
            logger.warning(f"有效预测值太少: {valid_mask.sum()}")
            return {}

        # 排序分组
        sorted_indices = np.argsort(predictions)
        seg_size = max(1, n_symbols // self.seg_num)

        symbol_to_segment = {}
        for seg_id in range(self.seg_num):
            start_idx = seg_id * seg_size
            end_idx = start_idx + seg_size if seg_id < self.seg_num - 1 else n_symbols

            for idx in sorted_indices[start_idx:end_idx]:
                symbol_to_segment[symbols[idx]] = seg_id

        # 计算仓位
        target_positions = {}

        long_symbols = [
            symbols[idx] for idx in sorted_indices
            if symbol_to_segment.get(symbols[idx]) in self.long_segments
        ]

        short_symbols = [
            symbols[idx] for idx in sorted_indices
            if symbol_to_segment.get(symbols[idx]) in self.short_segments
        ]

        if long_symbols:
            pos_per_long = min(self.max_position_per_symbol, 1.0 / len(long_symbols))
            for symbol in long_symbols:
                target_positions[symbol] = pos_per_long

        if short_symbols:
            pos_per_short = min(self.max_position_per_symbol, 1.0 / len(short_symbols))
            for symbol in short_symbols:
                target_positions[symbol] = -pos_per_short

        logger.info(f"仓位计算: 做多{len(long_symbols)}个, 做空{len(short_symbols)}个")

        return target_positions
```

### 5.8 订单管理器（使用接口）

```python
class OrderManager:
    """订单管理器（使用订单执行器接口）"""

    def __init__(self,
                 order_executor: IOrderExecutor,
                 slippage: float = 0.0001,
                 use_limit_order: bool = True,
                 limit_order_timeout: int = 30):
        """
        Args:
            order_executor: 订单执行器接口
            slippage: 滑点（默认0.01%）
            use_limit_order: 是否使用限价单
            limit_order_timeout: 限价单超时时间（秒）
        """
        self.order_executor = order_executor
        self.slippage = slippage
        self.use_limit_order = use_limit_order
        self.limit_order_timeout = limit_order_timeout

    async def execute_rebalance(self,
                               target_positions: Dict[str, float],
                               current_positions: Dict[str, float]) -> List[Order]:
        """
        执行调仓

        Args:
            target_positions: 目标仓位
            current_positions: 当前仓位

        Returns:
            订单列表
        """
        orders = []

        # 计算需要调整的仓位
        for symbol, target_pos in target_positions.items():
            current_pos = current_positions.get(symbol, 0.0)
            delta = target_pos - current_pos

            if abs(delta) < 0.001:  # 变化太小，忽略
                continue

            # 获取当前价格
            current_price = await self.order_executor.get_current_price(symbol)

            if current_price == 0:
                logger.error(f"无法获取价格: {symbol}")
                continue

            # 创建订单
            if self.use_limit_order:
                # 限价单
                if delta > 0:  # 买入
                    limit_price = current_price * (1 + self.slippage)
                    order = Order(
                        symbol=symbol,
                        side=OrderSide.BUY,
                        order_type=OrderType.LIMIT,
                        quantity=abs(delta),
                        price=limit_price
                    )
                else:  # 卖出
                    limit_price = current_price * (1 - self.slippage)
                    order = Order(
                        symbol=symbol,
                        side=OrderSide.SELL,
                        order_type=OrderType.LIMIT,
                        quantity=abs(delta),
                        price=limit_price
                    )
            else:
                # 市价单
                order = Order(
                    symbol=symbol,
                    side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=abs(delta)
                )

            # 下单
            order = await self.order_executor.place_order(order)
            orders.append(order)

        # 如果使用限价单，监控订单状态
        if self.use_limit_order:
            asyncio.create_task(self._monitor_limit_orders(orders))

        return orders

    async def _monitor_limit_orders(self, orders: List[Order]):
        """监控限价单，超时改为市价单"""
        await asyncio.sleep(self.limit_order_timeout)

        for order in orders:
            if order.status == OrderStatus.NEW:
                # 查询状态
                status = await self.order_executor.get_order_status(
                    order.symbol, order.order_id
                )

                if status != OrderStatus.FILLED:
                    # 未成交，取消并改为市价单
                    await self.order_executor.cancel_order(order.symbol, order.order_id)

                    market_order = Order(
                        symbol=order.symbol,
                        side=order.side,
                        order_type=OrderType.MARKET,
                        quantity=order.quantity
                    )
                    await self.order_executor.place_order(market_order)

                    logger.info(f"限价单超时，改为市价单: {order.symbol}")
```

### 5.9 Warmup管理器

```python
import re

def analyze_warmup_requirements(factor_expressions: List[str]) -> int:
    """分析warmup所需的周期数"""
    max_window = 0

    for expr in factor_expressions:
        pattern = r'ts_\w+\([^,]+,\s*(\d+)\)'
        matches = re.findall(pattern, expr)

        for window_str in matches:
            window = int(window_str)
            max_window = max(max_window, window)

    logger.info(f"因子所需的最大窗口: {max_window} 个周期")
    return max_window

class WarmupManager:
    """Warmup管理器"""

    def __init__(self, warmup_periods: int):
        self.warmup_periods = warmup_periods
        self.periods_completed = 0
        self.is_warmed_up = False

    def on_period_completed(self):
        """每完成一个周期调用"""
        if not self.is_warmed_up:
            self.periods_completed += 1

            if self.periods_completed >= self.warmup_periods:
                self.is_warmed_up = True
                logger.info(f"✅ Warmup完成! 已完成 {self.periods_completed} 个周期")
            else:
                remaining = self.warmup_periods - self.periods_completed
                logger.info(
                    f"⏳ Warmup中... 进度: {self.periods_completed}/{self.warmup_periods}, "
                    f"剩余 {remaining} 个周期"
                )

    def can_trade(self) -> bool:
        """是否可以开始交易"""
        return self.is_warmed_up
```

### 5.10 主系统

```python
class RealtimeTradingSystem:
    """实盘交易系统（解耦合版本）"""

    def __init__(self, config: dict):
        self.config = config
        self.symbols = config['symbols']
        self.factor_expressions = config['factor_expressions']

        # 创建行情数据源（通过工厂）
        market_source_type = config.get('market_data_source', 'binance')
        self.market_data_source = MarketDataSourceFactory.create(market_source_type)

        # 创建订单执行器（通过工厂）
        order_executor_type = config.get('order_executor', 'binance')
        self.order_executor = OrderExecutorFactory.create(order_executor_type)

        # 创建预测器（通过工厂）
        model_type = config.get('model_type', 'lgbm')
        self.predictor = PredictorFactory.create(model_type)

        # 加载模型
        self.predictor.load_model(
            config['model_path'],
            config.get('model_config', {})
        )

        # 初始化核心模块
        self.data_collector = DataCollector(
            self.symbols,
            self.market_data_source,
            buffer_minutes=35
        )

        self.threshold_loader = BucketThresholdLoader(config['bucket_threshold_file'])
        self.field_aggregator = FieldAggregator(self.threshold_loader)

        self.factor_tree_manager = FactorTreeManager(
            self.factor_expressions,
            self.symbols
        )

        self.normalizer = CrossSectionNormalizer()

        self.signal_generator = SignalGenerator(
            self.predictor,
            self.factor_expressions,
            self.symbols
        )

        self.position_manager = PositionManager(
            seg_num=config.get('seg_num', 20),
            long_segments=config.get('long_segments'),
            short_segments=config.get('short_segments')
        )

        self.order_manager = OrderManager(
            self.order_executor,
            slippage=config.get('slippage', 0.0001),
            use_limit_order=config.get('use_limit_order', True)
        )

        # Warmup管理器
        warmup_periods = analyze_warmup_requirements(self.factor_expressions)
        self.warmup_manager = WarmupManager(warmup_periods)

        # 内存状态
        self.current_positions = {}

        logger.info(f"实盘交易系统初始化完成")
        logger.info(f"行情数据源: {market_source_type}")
        logger.info(f"订单执行器: {order_executor_type}")
        logger.info(f"预测模型: {model_type}")

    async def run(self):
        """主循环"""
        # 初始化订单执行器
        await self.order_executor.initialize(
            self.config['api_key'],
            self.config['api_secret']
        )

        # 启动数据采集
        await self.data_collector.start()

        # 等待数据稳定
        logger.info("等待数据采集稳定（5分钟）...")
        await asyncio.sleep(300)

        logger.info("开始主循环")

        while True:
            try:
                cycle_start = datetime.now()

                # 等待下一个30分钟整点
                await self._wait_for_next_cycle()

                period_start = TimeAligner.get_current_period_timestamp(datetime.now())
                period_end = period_start + timedelta(minutes=30)

                logger.info(f"\n{'='*80}")
                logger.info(f"开始处理周期: {period_start}")
                logger.info(f"{'='*80}")

                # 1. 收集trades
                logger.info("📊 收集trades数据...")
                period_trades = {}
                for symbol in self.symbols:
                    trades = self.data_collector.get_trades_for_period(
                        symbol, period_start, period_end
                    )
                    if trades:
                        period_trades[symbol] = trades

                # 2. 聚合字段
                logger.info("⚙️  聚合字段...")
                latest_fields = {}
                for symbol, trades in period_trades.items():
                    field_df = self.field_aggregator.aggregate_period(
                        symbol, trades, period_start
                    )
                    if field_df is not None:
                        latest_fields[symbol] = field_df

                # 3. 计算因子
                logger.info("🧮 计算因子...")
                factor_matrix = self.factor_tree_manager.compute_all_factors(latest_fields)

                # 定期保存状态
                if period_start.hour % 1 == 0 and period_start.minute == 0:
                    logger.info("💾 保存FactorTree状态...")
                    self.factor_tree_manager.save_states()

                # 4. 截面标准化
                logger.info("📐 截面标准化...")
                normalized_factors = self.normalizer.normalize_factors(factor_matrix)

                # 5. 生成信号
                logger.info("🤖 生成信号...")
                predictions = self.signal_generator.generate_signals(normalized_factors)

                # 6. Warmup检查
                self.warmup_manager.on_period_completed()

                if not self.warmup_manager.can_trade():
                    logger.info("⏳ Warmup中，本周期不交易")
                    continue

                # 7. 计算目标仓位
                logger.info("📊 计算目标仓位...")
                target_positions = self.position_manager.calculate_target_positions(
                    predictions, self.symbols
                )

                # 8. 执行调仓
                logger.info("💰 执行调仓...")
                orders = await self.order_manager.execute_rebalance(
                    target_positions,
                    self.current_positions
                )

                # 更新当前持仓
                self.current_positions = target_positions

                elapsed = (datetime.now() - cycle_start).total_seconds()
                logger.info(f"✅ 周期完成: {len(orders)} 个订单, 耗时 {elapsed:.1f}秒")

            except Exception as e:
                logger.error(f"❌ 执行失败: {e}", exc_info=True)

            await asyncio.sleep(1)

    async def _wait_for_next_cycle(self):
        """等待下一个30分钟整点"""
        now = datetime.now()
        next_period = TimeAligner.get_next_period_timestamp(now)
        wait_seconds = (next_period - now).total_seconds()

        if wait_seconds < 0:
            wait_seconds += 1800

        logger.info(f"⏰ 等待 {wait_seconds:.0f}秒 到 {next_period}")
        await asyncio.sleep(max(0, wait_seconds))
```

---

## 6. 配置与部署

### 6.1 配置文件示例

```json
{
  "symbols": ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
  "factor_expressions": [
    "ts_mean(@close, 30)",
    "ts_std(@close, 30)",
    "divide(subtract(@high,@close),subtract(@high,@low))"
  ],

  "market_data_source": "binance",
  "order_executor": "binance",

  "model_type": "lgbm",
  "model_path": "output/model/lgbm_cs/baseline_30m",
  "model_config": {},

  "bucket_threshold_file": "config/bucket_thresholds.json",

  "seg_num": 20,
  "long_segments": [19],
  "short_segments": [0],
  "max_position_per_symbol": 0.1,

  "slippage": 0.0001,
  "use_limit_order": true,

  "api_key": "YOUR_API_KEY",
  "api_secret": "YOUR_API_SECRET"
}
```

### 6.2 多配置示例

**配置1: Binance行情 + Binance交易 + LGBM模型**

```json
{
  "market_data_source": "binance",
  "order_executor": "binance",
  "model_type": "lgbm",
  "model_path": "output/model/lgbm_cs/baseline_30m"
}
```

**配置2: Binance行情 + OKX交易 + MLP模型**

```json
{
  "market_data_source": "binance",
  "order_executor": "okx",
  "model_type": "mlp",
  "model_path": "output/model/mlp_cs/deep_mlp",
  "model_config": {
    "hidden_dim": 64,
    "n_layers": 4,
    "dropout": 0.1
  }
}
```

**配置3: OKX行情 + OKX交易 + LGBM模型**

```json
{
  "market_data_source": "okx",
  "order_executor": "okx",
  "model_type": "lgbm",
  "model_path": "output/model/lgbm_cs/baseline_30m"
}
```

### 6.3 启动脚本

```python
# main.py
import asyncio
import json
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

async def main():
    # 加载配置
    with open('config/realtrade.json', 'r') as f:
        config = json.load(f)

    # 创建系统
    system = RealtimeTradingSystem(config)

    # 运行
    await system.run()

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 7. 实施步骤

### 7.1 预备工作

1. **预计算分桶阈值**:
   ```bash
   python scripts/precompute_bucket_thresholds.py \
     --symbols config/symbols.txt \
     --month 202411 \
     --output config/bucket_thresholds.json
   ```

2. **验证模型文件**:
   - `model.txt` 或 `model.pth`
   - `factor_idx_dict.json`
   - `symbol_idx_dict.json`

3. **配置API密钥**:
   - Binance API Key/Secret
   - OKX API Key/Secret/Passphrase

### 7.2 启动流程

```bash
# 1. 激活环境
source venv/bin/activate

# 2. 启动系统
python main.py --config config/realtrade.json

# 3. 监控日志
tail -f logs/realtrade.log
```

### 7.3 测试建议

1. **单元测试**: 测试每个接口的实现
2. **集成测试**: 测试端到端流程
3. **模拟交易**: 使用历史数据验证
4. **小资金实盘**: 最小仓位验证系统稳定性

---

## 8. 总结

### 8.1 核心优势

1. **高度解耦**: 行情、交易、模型完全分离
2. **易于扩展**: 新增交易所或模型只需实现接口
3. **灵活配置**: 行情和交易可来自不同交易所
4. **状态高效**: FactorTree内部维护，其他状态在内存
5. **设计优雅**: 遵循SOLID原则和设计模式

### 8.2 扩展性

**新增交易所**:
1. 实现 `IMarketDataSource`
2. 实现 `IOrderExecutor`
3. 在工厂类中注册
4. 修改配置文件

**新增模型**:
1. 实现 `IPredictor`
2. 在工厂类中注册
3. 修改配置文件

### 8.3 内存使用

| 组件           | 内存占用       |
| -------------- | -------------- |
| Trades缓冲     | ~350MB         |
| 最新字段       | ~50KB          |
| FactorTree状态 | ~50-100MB      |
| 模型           | ~10-50MB       |
| **总计**       | **~420-500MB** |

---

**报告完成时间**: 2025-01-20
**版本**: v3.0（最终版 - 解耦合架构）
**作者**: AI Assistant

