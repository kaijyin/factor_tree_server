#!/usr/bin/env python3
"""
Polymarket套利机器人测试文件
测试套利检测和风险管理功能
"""

import unittest
import asyncio
from datetime import datetime
from polymarket_arbitrage import (
    ArbitrageEngine, 
    MarketData, 
    ArbitrageOpportunity,
    RiskManager
)

class TestArbitrageEngine(unittest.TestCase):
    """测试套利引擎"""
    
    def setUp(self):
        self.engine = ArbitrageEngine(min_profit_threshold=0.01)
        
    async def test_binary_arbitrage_buy_opportunity(self):
        """测试二元预测买入套利机会"""
        # 创建总概率 < 1的市场数据
        yes_data = MarketData(
            market_id="test_market",
            condition_id="test_condition", 
            outcome_token="yes_token",
            price=0.40,
            timestamp=datetime.now()
        )
        
        no_data = MarketData(
            market_id="test_market",
            condition_id="test_condition",
            outcome_token="no_token", 
            price=0.50,
            timestamp=datetime.now()
        )
        
        # 分析市场数据
        await self.engine.analyze_market_data(yes_data)
        await self.engine.analyze_market_data(no_data)
        
        # 检查是否发现套利机会
        self.assertEqual(len(self.engine.arbitrage_opportunities), 1)
        
        opportunity = self.engine.arbitrage_opportunities[0]
        self.assertEqual(opportunity.strategy_type, "binary")
        self.assertEqual(opportunity.action, "buy_all")
        self.assertAlmostEqual(opportunity.expected_profit, 0.10, places=2)
        
    async def test_binary_arbitrage_sell_opportunity(self):
        """测试二元预测卖出套利机会"""
        # 创建总概率 > 1的市场数据
        yes_data = MarketData(
            market_id="test_market2",
            condition_id="test_condition2",
            outcome_token="yes_token2", 
            price=0.60,
            timestamp=datetime.now()
        )
        
        no_data = MarketData(
            market_id="test_market2",
            condition_id="test_condition2",
            outcome_token="no_token2",
            price=0.50,
            timestamp=datetime.now()
        )
        
        # 分析市场数据
        await self.engine.analyze_market_data(yes_data)
        await self.engine.analyze_market_data(no_data)
        
        # 检查是否发现套利机会
        opportunities = [opp for opp in self.engine.arbitrage_opportunities 
                        if opp.market_id == "test_market2"]
        self.assertEqual(len(opportunities), 1)
        
        opportunity = opportunities[0]
        self.assertEqual(opportunity.strategy_type, "binary")
        self.assertEqual(opportunity.action, "sell_all")
        self.assertAlmostEqual(opportunity.expected_profit, 0.10, places=2)
        
    async def test_multi_option_arbitrage(self):
        """测试多选项套利机会"""
        # 创建总概率 > 1的多选项市场数据
        option_a = MarketData(
            market_id="multi_market",
            condition_id="condition_a",
            outcome_token="option_a_yes",
            price=0.40,
            timestamp=datetime.now()
        )
        
        option_b = MarketData(
            market_id="multi_market", 
            condition_id="condition_b",
            outcome_token="option_b_yes",
            price=0.35,
            timestamp=datetime.now()
        )
        
        option_c = MarketData(
            market_id="multi_market",
            condition_id="condition_c",
            outcome_token="option_c_yes", 
            price=0.40,
            timestamp=datetime.now()
        )
        
        # 分析市场数据
        await self.engine.analyze_market_data(option_a)
        await self.engine.analyze_market_data(option_b)
        await self.engine.analyze_market_data(option_c)
        
        # 检查是否发现套利机会
        multi_opportunities = [opp for opp in self.engine.arbitrage_opportunities
                             if opp.strategy_type == "multi_option"]
        self.assertEqual(len(multi_opportunities), 1)
        
        opportunity = multi_opportunities[0]
        self.assertEqual(opportunity.action, "sell_all")
        self.assertAlmostEqual(opportunity.expected_profit, 0.15, places=2)
        
    async def test_no_arbitrage_opportunity(self):
        """测试无套利机会的情况"""
        # 创建总概率接近1的市场数据
        yes_data = MarketData(
            market_id="balanced_market",
            condition_id="balanced_condition",
            outcome_token="yes_token_balanced",
            price=0.505,
            timestamp=datetime.now()
        )
        
        no_data = MarketData(
            market_id="balanced_market", 
            condition_id="balanced_condition",
            outcome_token="no_token_balanced",
            price=0.495,
            timestamp=datetime.now()
        )
        
        # 分析市场数据
        original_count = len(self.engine.arbitrage_opportunities)
        await self.engine.analyze_market_data(yes_data)
        await self.engine.analyze_market_data(no_data)
        
        # 应该没有新的套利机会
        self.assertEqual(len(self.engine.arbitrage_opportunities), original_count)

class TestRiskManager(unittest.TestCase):
    """测试风险管理器"""
    
    def setUp(self):
        self.risk_manager = RiskManager(
            max_position_size=1000,
            max_daily_trades=10
        )
        
    def test_risk_limits_check(self):
        """测试风险限制检查"""
        opportunity = ArbitrageOpportunity(
            strategy_type="binary",
            market_id="test",
            condition_id="test", 
            action="buy_all",
            expected_profit=0.05,
            confidence=0.95,
            tokens=["token1", "token2"],
            prices=[0.45, 0.50]
        )
        
        # 初始状态应该通过风险检查
        self.assertTrue(self.risk_manager.check_risk_limits(opportunity))
        
        # 达到交易次数限制
        self.risk_manager.daily_trade_count = 10
        self.assertFalse(self.risk_manager.check_risk_limits(opportunity))
        
        # 重置交易次数，测试仓位限制
        self.risk_manager.daily_trade_count = 0
        self.risk_manager.current_positions = {"token1": 500, "token2": 600}
        self.assertFalse(self.risk_manager.check_risk_limits(opportunity))
        
    def test_position_update(self):
        """测试仓位更新"""
        self.risk_manager.update_positions("token1", 100)
        self.assertEqual(self.risk_manager.current_positions["token1"], 100)
        self.assertEqual(self.risk_manager.daily_trade_count, 1)
        
        self.risk_manager.update_positions("token1", -50)
        self.assertEqual(self.risk_manager.current_positions["token1"], 50)
        self.assertEqual(self.risk_manager.daily_trade_count, 2)

async def run_async_tests():
    """运行异步测试"""
    print("运行套利引擎测试...")
    
    # 创建测试实例
    engine_test = TestArbitrageEngine()
    engine_test.setUp()
    
    # 运行异步测试
    await engine_test.test_binary_arbitrage_buy_opportunity()
    print("✓ 二元预测买入套利测试通过")
    
    await engine_test.test_binary_arbitrage_sell_opportunity()
    print("✓ 二元预测卖出套利测试通过")
    
    await engine_test.test_multi_option_arbitrage()
    print("✓ 多选项套利测试通过")
    
    await engine_test.test_no_arbitrage_opportunity()
    print("✓ 无套利机会测试通过")

def run_sync_tests():
    """运行同步测试"""
    print("运行风险管理测试...")
    
    # 创建测试实例
    risk_test = TestRiskManager()
    risk_test.setUp()
    
    risk_test.test_risk_limits_check()
    print("✓ 风险限制检查测试通过")
    
    risk_test.test_position_update()
    print("✓ 仓位更新测试通过")

def main():
    """主测试函数"""
    print("开始Polymarket套利机器人测试...")
    print("=" * 50)
    
    # 运行同步测试
    run_sync_tests()
    print()
    
    # 运行异步测试
    asyncio.run(run_async_tests())
    print()
    
    print("=" * 50)
    print("所有测试完成！✓")

if __name__ == "__main__":
    main()
