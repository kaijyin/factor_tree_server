#!/usr/bin/env python3
"""
Polymarket WebSocket监听和无风险套利框架
实现两种套利策略：
1. 单个二元预测的yes/no概率套利
2. 多选项预测的概率总和套利
"""

import asyncio
import json
import logging
import websockets
import aiohttp
from typing import Dict, List, Optional, Set
from dataclasses import dataclass
from datetime import datetime
import traceback

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class MarketData:
    """市场数据结构"""
    market_id: str
    condition_id: str
    outcome_token: str
    price: float
    timestamp: datetime
    volume: float = 0.0
    
@dataclass
class ArbitrageOpportunity:
    """套利机会结构"""
    strategy_type: str  # "binary" 或 "multi_option"
    market_id: str
    condition_id: str
    action: str  # "buy_all" 或 "sell_all"
    expected_profit: float
    confidence: float
    tokens: List[str]
    prices: List[float]
    
class PolymarketWebSocket:
    """Polymarket WebSocket连接管理器"""
    
    def __init__(self, ws_url: str = "wss://ws-subscriptions-clob.polymarket.com"):
        self.ws_url = ws_url
        self.websocket = None
        self.subscriptions = set()
        self.market_data = {}
        self.callbacks = []
        
    async def connect(self):
        """建立WebSocket连接"""
        try:
            self.websocket = await websockets.connect(self.ws_url)
            logger.info(f"已连接到Polymarket WebSocket: {self.ws_url}")
            return True
        except Exception as e:
            logger.error(f"WebSocket连接失败: {e}")
            return False
            
    async def subscribe_market(self, market_id: str):
        """订阅特定市场"""
        if not self.websocket:
            logger.error("WebSocket未连接")
            return False
            
        subscription_msg = {
            "type": "subscribe",
            "channel": "market",
            "market_id": market_id
        }
        
        try:
            await self.websocket.send(json.dumps(subscription_msg))
            self.subscriptions.add(market_id)
            logger.info(f"已订阅市场: {market_id}")
            return True
        except Exception as e:
            logger.error(f"订阅市场失败: {e}")
            return False
            
    async def listen(self):
        """监听WebSocket消息"""
        if not self.websocket:
            logger.error("WebSocket未连接")
            return
            
        try:
            async for message in self.websocket:
                await self._handle_message(message)
        except websockets.exceptions.ConnectionClosed:
            logger.warning("WebSocket连接已关闭")
        except Exception as e:
            logger.error(f"监听消息时出错: {e}")
            
    async def _handle_message(self, message: str):
        """处理接收到的消息"""
        try:
            data = json.loads(message)
            
            # 解析市场数据
            if data.get("type") == "market_update":
                market_data = self._parse_market_data(data)
                if market_data:
                    self.market_data[market_data.outcome_token] = market_data
                    
                    # 通知所有回调函数
                    for callback in self.callbacks:
                        await callback(market_data)
                        
        except json.JSONDecodeError:
            logger.error(f"无法解析消息: {message}")
        except Exception as e:
            logger.error(f"处理消息时出错: {e}")
            
    def _parse_market_data(self, data: Dict) -> Optional[MarketData]:
        """解析市场数据"""
        try:
            return MarketData(
                market_id=data.get("market_id", ""),
                condition_id=data.get("condition_id", ""),
                outcome_token=data.get("outcome_token", ""),
                price=float(data.get("price", 0)),
                timestamp=datetime.now(),
                volume=float(data.get("volume", 0))
            )
        except Exception as e:
            logger.error(f"解析市场数据失败: {e}")
            return None
            
    def add_callback(self, callback):
        """添加数据回调函数"""
        self.callbacks.append(callback)
        
    async def close(self):
        """关闭WebSocket连接"""
        if self.websocket:
            await self.websocket.close()
            logger.info("WebSocket连接已关闭")

class ArbitrageEngine:
    """套利引擎"""
    
    def __init__(self, min_profit_threshold: float = 0.01):
        self.min_profit_threshold = min_profit_threshold
        self.market_data_cache = {}
        self.arbitrage_opportunities = []
        
    async def analyze_market_data(self, market_data: MarketData):
        """分析市场数据寻找套利机会"""
        # 更新缓存
        key = f"{market_data.market_id}_{market_data.condition_id}_{market_data.outcome_token}"
        self.market_data_cache[key] = market_data
        
        # 检查二元预测套利机会
        binary_opportunity = await self._check_binary_arbitrage(market_data)
        if binary_opportunity:
            self.arbitrage_opportunities.append(binary_opportunity)
            await self._execute_arbitrage(binary_opportunity)
            
        # 检查多选项套利机会
        multi_opportunity = await self._check_multi_option_arbitrage(market_data)
        if multi_opportunity:
            self.arbitrage_opportunities.append(multi_opportunity)
            await self._execute_arbitrage(multi_opportunity)
            
    async def _check_binary_arbitrage(self, market_data: MarketData) -> Optional[ArbitrageOpportunity]:
        """检查二元预测套利机会"""
        try:
            # 查找同一条件下的yes和no选项
            condition_data = [
                data for key, data in self.market_data_cache.items()
                if data.condition_id == market_data.condition_id and 
                data.market_id == market_data.market_id
            ]
            
            if len(condition_data) < 2:
                return None
                
            # 计算总概率
            total_probability = sum(data.price for data in condition_data)
            
            if total_probability < 1.0 - self.min_profit_threshold:
                # 总概率低于1，买入所有选项
                expected_profit = 1.0 - total_probability
                return ArbitrageOpportunity(
                    strategy_type="binary",
                    market_id=market_data.market_id,
                    condition_id=market_data.condition_id,
                    action="buy_all",
                    expected_profit=expected_profit,
                    confidence=0.95,
                    tokens=[data.outcome_token for data in condition_data],
                    prices=[data.price for data in condition_data]
                )
                
            elif total_probability > 1.0 + self.min_profit_threshold:
                # 总概率高于1，卖出所有选项
                expected_profit = total_probability - 1.0
                return ArbitrageOpportunity(
                    strategy_type="binary",
                    market_id=market_data.market_id,
                    condition_id=market_data.condition_id,
                    action="sell_all",
                    expected_profit=expected_profit,
                    confidence=0.95,
                    tokens=[data.outcome_token for data in condition_data],
                    prices=[data.price for data in condition_data]
                )
                
        except Exception as e:
            logger.error(f"检查二元套利时出错: {e}")
            
        return None
        
    async def _check_multi_option_arbitrage(self, market_data: MarketData) -> Optional[ArbitrageOpportunity]:
        """检查多选项预测套利机会"""
        try:
            # 查找同一市场下的所有yes选项
            market_data_list = [
                data for key, data in self.market_data_cache.items()
                if data.market_id == market_data.market_id and 
                "yes" in data.outcome_token.lower()
            ]
            
            if len(market_data_list) < 2:
                return None
                
            # 计算所有yes选项的概率总和
            total_yes_probability = sum(data.price for data in market_data_list)
            
            if total_yes_probability < 1.0 - self.min_profit_threshold:
                # 总概率小于1，做多所有选项
                expected_profit = 1.0 - total_yes_probability
                return ArbitrageOpportunity(
                    strategy_type="multi_option",
                    market_id=market_data.market_id,
                    condition_id="",
                    action="buy_all",
                    expected_profit=expected_profit,
                    confidence=0.90,
                    tokens=[data.outcome_token for data in market_data_list],
                    prices=[data.price for data in market_data_list]
                )
                
            elif total_yes_probability > 1.0 + self.min_profit_threshold:
                # 总概率大于1，做空所有选项
                expected_profit = total_yes_probability - 1.0
                return ArbitrageOpportunity(
                    strategy_type="multi_option",
                    market_id=market_data.market_id,
                    condition_id="",
                    action="sell_all",
                    expected_profit=expected_profit,
                    confidence=0.90,
                    tokens=[data.outcome_token for data in market_data_list],
                    prices=[data.price for data in market_data_list]
                )
                
        except Exception as e:
            logger.error(f"检查多选项套利时出错: {e}")
            
        return None
        
    async def _execute_arbitrage(self, opportunity: ArbitrageOpportunity):
        """执行套利交易"""
        logger.info(f"发现套利机会: {opportunity}")
        
        # 这里实现实际的交易执行逻辑
        # 注意：需要Polymarket的交易API密钥和实际交易功能
        
        if opportunity.action == "buy_all":
            await self._execute_buy_orders(opportunity)
        elif opportunity.action == "sell_all":
            await self._execute_sell_orders(opportunity)
            
    async def _execute_buy_orders(self, opportunity: ArbitrageOpportunity):
        """执行买入订单"""
        logger.info(f"执行买入套利: 市场={opportunity.market_id}, 预期利润={opportunity.expected_profit:.4f}")
        
        for token, price in zip(opportunity.tokens, opportunity.prices):
            # 模拟交易执行
            logger.info(f"买入 {token} @ {price}")
            # 实际实现需要调用Polymarket API
            
    async def _execute_sell_orders(self, opportunity: ArbitrageOpportunity):
        """执行卖出订单"""
        logger.info(f"执行卖出套利: 市场={opportunity.market_id}, 预期利润={opportunity.expected_profit:.4f}")
        
        for token, price in zip(opportunity.tokens, opportunity.prices):
            # 模拟交易执行
            logger.info(f"卖出 {token} @ {price}")
            # 实际实现需要调用Polymarket API

class RiskManager:
    """风险管理器"""
    
    def __init__(self, max_position_size: float = 1000, max_daily_trades: int = 100):
        self.max_position_size = max_position_size
        self.max_daily_trades = max_daily_trades
        self.daily_trade_count = 0
        self.current_positions = {}
        
    def check_risk_limits(self, opportunity: ArbitrageOpportunity) -> bool:
        """检查风险限制"""
        if self.daily_trade_count >= self.max_daily_trades:
            logger.warning("已达到每日交易次数限制")
            return False
            
        # 检查仓位大小限制
        total_position = sum(abs(pos) for pos in self.current_positions.values())
        if total_position >= self.max_position_size:
            logger.warning("已达到最大仓位限制")
            return False
            
        return True
        
    def update_positions(self, token: str, quantity: float):
        """更新仓位"""
        if token not in self.current_positions:
            self.current_positions[token] = 0
        self.current_positions[token] += quantity
        self.daily_trade_count += 1

class PolymarketArbitrageBot:
    """Polymarket套利机器人主类"""
    
    def __init__(self, markets_to_monitor: List[str]):
        self.markets_to_monitor = markets_to_monitor
        self.websocket = PolymarketWebSocket()
        self.arbitrage_engine = ArbitrageEngine()
        self.risk_manager = RiskManager()
        self.running = False
        
    async def start(self):
        """启动套利机器人"""
        logger.info("启动Polymarket套利机器人...")
        
        # 连接WebSocket
        if not await self.websocket.connect():
            logger.error("无法连接到WebSocket，退出")
            return
            
        # 注册数据回调
        self.websocket.add_callback(self.arbitrage_engine.analyze_market_data)
        
        # 订阅市场
        for market_id in self.markets_to_monitor:
            await self.websocket.subscribe_market(market_id)
            
        self.running = True
        
        try:
            # 开始监听
            await self.websocket.listen()
        except KeyboardInterrupt:
            logger.info("收到中断信号，正在停止...")
        except Exception as e:
            logger.error(f"运行时出错: {e}")
            traceback.print_exc()
        finally:
            await self.stop()
            
    async def stop(self):
        """停止套利机器人"""
        logger.info("停止套利机器人...")
        self.running = False
        await self.websocket.close()
        
    def add_market(self, market_id: str):
        """添加要监控的市场"""
        if market_id not in self.markets_to_monitor:
            self.markets_to_monitor.append(market_id)
            if self.running:
                asyncio.create_task(self.websocket.subscribe_market(market_id))

async def main():
    """主函数"""
    # 要监控的市场列表（需要替换为实际的市场ID）
    markets_to_monitor = [
        "market_id_1",  # 替换为实际的市场ID
        "market_id_2",
        "market_id_3"
    ]
    
    # 创建并启动套利机器人
    bot = PolymarketArbitrageBot(markets_to_monitor)
    await bot.start()

if __name__ == "__main__":
    asyncio.run(main())
