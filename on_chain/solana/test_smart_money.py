#!/usr/bin/env python3
"""
聪明钱识别系统测试脚本
"""

import asyncio
import logging
from smart_money_config import get_config, SmartMoneyConfig
from smart_money_api import SmartMoneyAPI, quick_check, find_smart_money

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_config():
    """测试配置功能"""
    print("=== 测试配置功能 ===")

    # 测试预定义配置
    configs = ["conservative", "moderate", "aggressive"]
    for config_name in configs:
        config = get_config(config_name)
        print(f"{config_name} 配置:")
        print(f"  最低胜率: {config.min_win_rate:.2%}")
        print(f"  最低平均收益率: {config.min_avg_return:.2%}")
        print(f"  最少交易次数: {config.min_trades}")
        print(f"  最低钱包价值: ${config.min_wallet_value:,.2f}")
        print()

    # 测试自定义配置
    custom_config = get_config("moderate", min_win_rate=0.7, min_trades=100)
    print("自定义配置:")
    print(f"  最低胜率: {custom_config.min_win_rate:.2%}")
    print(f"  最少交易次数: {custom_config.min_trades}")
    print()

    # 测试配置验证
    try:
        invalid_config = SmartMoneyConfig(min_win_rate=1.5)  # 无效的胜率
        invalid_config.validate()
    except ValueError as e:
        print(f"配置验证失败 (预期): {e}")
    print()


async def test_api():
    """测试API功能"""
    print("=== 测试API功能 ===")

    # 创建API实例
    config = get_config("moderate")
    api = SmartMoneyAPI(config)

    # 测试钱包地址 (这些是示例地址，实际使用时需要替换为真实地址)
    test_wallets = [
        "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU",  # 示例地址1
        "9WzDXwBbmkg8ZTbNMqUxvQRAyrZzDsGYdLVL9zYtAWWM",  # 示例地址2
    ]

    print(f"测试钱包数量: {len(test_wallets)}")
    print("注意: 这些是示例地址，实际分析需要真实的钱包地址")
    print()

    # 测试快速检查 (由于是示例地址，预期会失败)
    print("测试快速检查:")
    for wallet in test_wallets[:1]:  # 只测试第一个
        try:
            is_smart = await quick_check(wallet, "moderate")
            print(f"钱包 {wallet}: {'是' if is_smart else '不是'}聪明钱")
        except Exception as e:
            print(f"钱包 {wallet}: 分析失败 - {e}")
    print()

    # 测试批量分析
    print("测试批量分析:")
    try:
        smart_money_list = await find_smart_money(test_wallets, "moderate")
        print(f"聪明钱钱包: {smart_money_list}")
    except Exception as e:
        print(f"批量分析失败: {e}")
    print()


async def test_metrics_calculation():
    """测试指标计算功能"""
    print("=== 测试指标计算功能 ===")

    from solana_smart_money import TradeRecord, SolanaSmartMoneyAnalyzer
    from datetime import datetime, timedelta
    import numpy as np

    # 创建模拟交易记录
    mock_trades = []
    base_time = datetime.now() - timedelta(days=30)

    # 生成一些模拟交易数据
    for i in range(50):
        trade = TradeRecord(
            timestamp=base_time + timedelta(hours=i*12),
            token_in="SOL",
            token_out="TOKEN",
            amount_in=1.0,
            amount_out=1.1 + np.random.normal(0, 0.1),  # 模拟收益率
            price_in=100.0,
            price_out=100.0,
            value_usd=100.0,
            tx_hash=f"mock_tx_{i}",
            hold_time_hours=24.0
        )
        mock_trades.append(trade)

    # 测试指标计算
    config = get_config("moderate")
    analyzer = SolanaSmartMoneyAnalyzer(config)

    # 模拟计算指标
    wallet_value = 10000.0
    metrics = analyzer._calculate_metrics(mock_trades, wallet_value)

    print("模拟交易指标:")
    print(f"  总交易数: {metrics.total_trades}")
    print(f"  胜率: {metrics.win_rate:.2%}")
    print(f"  平均收益率: {metrics.avg_return:.2%}")
    print(f"  总收益率: {metrics.total_return:.2%}")
    print(f"  钱包价值: ${metrics.wallet_value_usd:,.2f}")
    print(f"  平均交易金额: ${metrics.avg_trade_size:.2f}")
    print(f"  交易天数: {metrics.trading_days}")
    print(f"  日交易频率: {metrics.daily_frequency:.2f}")
    print(f"  交易代币种类: {metrics.uniq_tokens}")
    print(f"  Sharpe比率: {metrics.sharpe_ratio:.2f}")
    print(f"  最大回撤: {metrics.max_drawdown:.2%}")
    print()

    # 测试聪明钱评估
    is_smart, reason = analyzer._evaluate_smart_money(metrics)
    print(f"是否为聪明钱: {is_smart}")
    print(f"原因: {reason}")
    print()


async def test_error_handling():
    """测试错误处理"""
    print("=== 测试错误处理 ===")

    # 测试无效钱包地址
    invalid_wallets = [
        "invalid_address",
        "",
        "123",
        "not_a_valid_solana_address"
    ]

    for wallet in invalid_wallets:
        try:
            is_smart = await quick_check(wallet, "moderate")
            print(f"无效地址 {wallet}: {'是' if is_smart else '不是'}聪明钱")
        except Exception as e:
            print(f"无效地址 {wallet}: 正确处理错误 - {type(e).__name__}")
    print()

    # 测试空列表
    try:
        smart_money_list = await find_smart_money([], "moderate")
        print(f"空列表测试: {smart_money_list}")
    except Exception as e:
        print(f"空列表测试: 正确处理错误 - {type(e).__name__}")
    print()


async def main():
    """主测试函数"""
    print("聪明钱识别系统测试")
    print("=" * 50)

    try:
        await test_config()
        await test_metrics_calculation()
        await test_error_handling()

        # 注意: 实际API测试需要真实的钱包地址和网络连接
        print("注意: 跳过实际API测试，因为需要真实的钱包地址和网络连接")
        print("要测试实际功能，请:")
        print("1. 替换test_wallets中的地址为真实的Solana钱包地址")
        print("2. 确保网络连接正常")
        print("3. 取消注释下面的代码")

        # await test_api()

    except Exception as e:
        logger.error(f"测试失败: {e}")
        raise

    print("测试完成!")


if __name__ == "__main__":
    asyncio.run(main())
