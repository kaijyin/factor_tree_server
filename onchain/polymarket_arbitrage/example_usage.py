#!/usr/bin/env python3
"""
Polymarket套利机器人使用示例
展示如何使用套利框架进行实际监控和交易
"""

import asyncio
import logging
from datetime import datetime
from polymarket_arbitrage import PolymarketArbitrageBot, ArbitrageOpportunity
from polymarket_config import MARKETS_TO_MONITOR, ARBITRAGE_CONFIG, RISK_CONFIG

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomArbitrageBot(PolymarketArbitrageBot):
    """自定义套利机器人，添加额外功能"""

    def __init__(self, markets_to_monitor):
        super().__init__(markets_to_monitor)
        self.profitable_trades = 0
        self.total_profit = 0.0

    async def on_arbitrage_opportunity(self, opportunity: ArbitrageOpportunity):
        """处理套利机会的回调函数"""
        logger.info(f"发现新的套利机会:")
        logger.info(f"  策略类型: {opportunity.strategy_type}")
        logger.info(f"  市场ID: {opportunity.market_id}")
        logger.info(f"  操作: {opportunity.action}")
        logger.info(f"  预期利润: {opportunity.expected_profit:.4f}")
        logger.info(f"  置信度: {opportunity.confidence:.2f}")

        # 检查风险限制
        if self.risk_manager.check_risk_limits(opportunity):
            await self.execute_opportunity(opportunity)
        else:
            logger.warning("由于风险限制，跳过此套利机会")

    async def execute_opportunity(self, opportunity: ArbitrageOpportunity):
        """执行套利机会"""
        try:
            # 模拟交易执行（实际应用中需要连接到Polymarket API）
            success = await self.simulate_trade(opportunity)

            if success:
                self.profitable_trades += 1
                self.total_profit += opportunity.expected_profit
                logger.info(f"套利交易成功，累计利润: {self.total_profit:.4f}")
            else:
                logger.error("套利交易失败")

        except Exception as e:
            logger.error(f"执行套利时出错: {e}")

    async def simulate_trade(self, opportunity: ArbitrageOpportunity) -> bool:
        """模拟交易执行（演示用）"""
        logger.info("模拟交易执行...")

        # 模拟交易延迟
        await asyncio.sleep(0.1)

        # 模拟90%成功率
        import random

        return random.random() > 0.1

    def print_statistics(self):
        """打印交易统计"""
        logger.info(f"交易统计:")
        logger.info(f"  成功交易数: {self.profitable_trades}")
        logger.info(f"  总利润: {self.total_profit:.4f}")
        if self.profitable_trades > 0:
            avg_profit = self.total_profit / self.profitable_trades
            logger.info(f"  平均利润: {avg_profit:.4f}")


async def monitor_specific_markets():
    """监控特定市场的示例"""
    # 定义要监控的特定市场
    specific_markets = [
        "0x1234567890abcdef1234567890abcdef12345678",  # 美国大选市场
        "0xabcdef1234567890abcdef1234567890abcdef12",  # NFL超级碗市场
    ]

    # 创建自定义套利机器人
    bot = CustomArbitrageBot(specific_markets)

    # 调整套利参数
    bot.arbitrage_engine.min_profit_threshold = 0.005  # 降低到0.5%以获得更多机会

    logger.info("开始监控特定市场...")

    try:
        await bot.start()
    except KeyboardInterrupt:
        logger.info("收到停止信号")
    finally:
        bot.print_statistics()
        await bot.stop()


async def demo_arbitrage_detection():
    """演示套利检测逻辑"""
    from polymarket_arbitrage import ArbitrageEngine, MarketData
    from datetime import datetime

    engine = ArbitrageEngine(min_profit_threshold=0.01)

    # 模拟市场数据
    # 场景1：二元预测套利机会（总概率 < 1）
    logger.info("=== 场景1：二元预测套利机会 ===")

    yes_data = MarketData(
        market_id="market_1",
        condition_id="condition_1",
        outcome_token="yes_token",
        price=0.45,  # 45%概率
        timestamp=datetime.now(),
    )

    no_data = MarketData(
        market_id="market_1",
        condition_id="condition_1",
        outcome_token="no_token",
        price=0.50,  # 50%概率
        timestamp=datetime.now(),
    )

    # 总概率 = 0.95 < 1，存在套利机会
    await engine.analyze_market_data(yes_data)
    await engine.analyze_market_data(no_data)

    # 场景2：多选项预测套利机会（总概率 > 1）
    logger.info("\n=== 场景2：多选项预测套利机会 ===")

    option_a = MarketData(
        market_id="market_2",
        condition_id="condition_2a",
        outcome_token="option_a_yes",
        price=0.35,
        timestamp=datetime.now(),
    )

    option_b = MarketData(
        market_id="market_2",
        condition_id="condition_2b",
        outcome_token="option_b_yes",
        price=0.40,
        timestamp=datetime.now(),
    )

    option_c = MarketData(
        market_id="market_2",
        condition_id="condition_2c",
        outcome_token="option_c_yes",
        price=0.35,
        timestamp=datetime.now(),
    )

    # 总概率 = 1.10 > 1，存在套利机会
    await engine.analyze_market_data(option_a)
    await engine.analyze_market_data(option_b)
    await engine.analyze_market_data(option_c)

    # 打印发现的套利机会
    logger.info(f"\n发现 {len(engine.arbitrage_opportunities)} 个套利机会:")
    for i, opp in enumerate(engine.arbitrage_opportunities):
        logger.info(
            f"  机会 {i+1}: {opp.strategy_type} - {opp.action} - 利润: {opp.expected_profit:.4f}"
        )


async def real_time_monitoring_example():
    """实时监控示例"""
    logger.info("=== 实时监控示例 ===")

    # 使用配置文件中的市场
    bot = CustomArbitrageBot(MARKETS_TO_MONITOR[:2])  # 只监控前两个市场

    # 设置更激进的参数以获得更多套利机会
    bot.arbitrage_engine.min_profit_threshold = 0.001  # 0.1%
    bot.risk_manager.max_daily_trades = 50

    # 添加定期统计报告
    async def periodic_report():
        while bot.running:
            await asyncio.sleep(60)  # 每分钟报告一次
            bot.print_statistics()

    # 启动监控和报告任务
    monitoring_task = asyncio.create_task(bot.start())
    report_task = asyncio.create_task(periodic_report())

    try:
        await asyncio.gather(monitoring_task, report_task)
    except KeyboardInterrupt:
        logger.info("停止实时监控")
        bot.running = False
        monitoring_task.cancel()
        report_task.cancel()
        await bot.stop()


def main():
    """主函数"""
    import sys

    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "demo"

    if mode == "monitor":
        # 监控特定市场
        asyncio.run(monitor_specific_markets())
    elif mode == "realtime":
        # 实时监控
        asyncio.run(real_time_monitoring_example())
    else:
        # 演示套利检测
        asyncio.run(demo_arbitrage_detection())


if __name__ == "__main__":
    print("Polymarket套利机器人使用示例")
    print("用法:")
    print("  python example_usage.py demo     - 运行套利检测演示")
    print("  python example_usage.py monitor  - 监控特定市场")
    print("  python example_usage.py realtime - 实时监控模式")
    print()

    main()
