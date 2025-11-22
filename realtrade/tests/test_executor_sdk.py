"""测试交易所 SDK 集成"""

import os
import sys
import asyncio
import logging
import pytest

# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.mark.asyncio
async def test_binance_sdk_import():
    """测试 Binance SDK 导入"""
    try:
        from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
            DerivativesTradingUsdsFutures,
            ConfigurationRestAPI,
            DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
        )

        # 尝试导入测试网URL（可能不存在）
        try:
            from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
                DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL,
            )

            testnet_url = DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL
        except ImportError:
            testnet_url = "https://testnet.binancefuture.com (默认值)"

        logger.info("✅ Binance SDK 导入成功")
        logger.info(
            f"   - 主网URL: {DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL}"
        )
        logger.info(f"   - 测试网URL: {testnet_url}")
        return True
    except ImportError as e:
        logger.error(f"❌ Binance SDK 导入失败: {e}")
        logger.error(
            "   请运行: pip install binance-sdk-derivatives-trading-usds-futures"
        )
        return False


@pytest.mark.asyncio
async def test_okx_sdk_import():
    """测试 OKX SDK 导入"""
    try:
        import okx.Account as Account
        import okx.Trade as Trade

        logger.info("✅ OKX SDK 导入成功")
        logger.info(f"   - Account API: {Account}")
        logger.info(f"   - Trade API: {Trade}")
        return True
    except ImportError as e:
        logger.error(f"❌ OKX SDK 导入失败: {e}")
        logger.error("   请运行: pip install python-okx")
        return False


@pytest.mark.asyncio
async def test_binance_executor():
    """测试 Binance Executor 初始化"""
    try:
        from realtrade.executor.binance import BinanceOrderExecutor

        executor = BinanceOrderExecutor(testnet=True)
        logger.info("✅ Binance Executor 初始化成功")
        logger.info(f"   - Executor名称: {executor.get_executor_name()}")

        # 注意：不实际初始化客户端（需要API密钥）
        logger.info("   - 提示: 实际使用需要配置 API Key 和 Secret")
        return True
    except Exception as e:
        logger.error(f"❌ Binance Executor 初始化失败: {e}")
        return False


@pytest.mark.asyncio
async def test_okx_executor():
    """测试 OKX Executor 初始化"""
    try:
        from realtrade.executor.okx import OKXOrderExecutor

        executor = OKXOrderExecutor(testnet=True)
        logger.info("✅ OKX Executor 初始化成功")
        logger.info(f"   - Executor名称: {executor.get_executor_name()}")

        # 注意：不实际初始化客户端（需要API密钥）
        logger.info("   - 提示: 实际使用需要配置 API Key, Secret 和 Passphrase")
        return True
    except Exception as e:
        logger.error(f"❌ OKX Executor 初始化失败: {e}")
        return False


@pytest.mark.asyncio
async def test_market_data_sources():
    """测试行情数据源"""
    try:
        from realtrade.market.binance import BinanceMarketDataSource
        from realtrade.market.okx import OKXMarketDataSource

        binance_source = BinanceMarketDataSource(testnet=True)
        okx_source = OKXMarketDataSource(testnet=True)

        logger.info("✅ 行情数据源初始化成功")
        logger.info(f"   - Binance WebSocket: {binance_source.ws_url}")
        logger.info(f"   - OKX WebSocket: {okx_source.ws_url}")
        return True
    except Exception as e:
        logger.error(f"❌ 行情数据源初始化失败: {e}")
        return False


async def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("开始测试交易所 SDK 集成")
    logger.info("=" * 80)
    logger.info("")

    results = []

    # 1. 测试 SDK 导入
    logger.info("1️⃣  测试 SDK 导入")
    results.append(await test_binance_sdk_import())
    results.append(await test_okx_sdk_import())
    logger.info("")

    # 2. 测试 Executor
    logger.info("2️⃣  测试 Order Executor")
    results.append(await test_binance_executor())
    results.append(await test_okx_executor())
    logger.info("")

    # 3. 测试行情数据源
    logger.info("3️⃣  测试行情数据源")
    results.append(await test_market_data_sources())
    logger.info("")

    # 总结
    logger.info("=" * 80)
    logger.info("测试总结")
    logger.info("=" * 80)
    logger.info(f"总计: {len(results)} 个测试")
    logger.info(f"通过: {sum(results)} 个")
    logger.info(f"失败: {len(results) - sum(results)} 个")

    if all(results):
        logger.info("\n🎉 所有测试通过！SDK 集成正常")
        logger.info("\n下一步:")
        logger.info("  1. 配置 .env 文件中的 API 密钥")
        logger.info("  2. 运行实盘交易系统: python realtrade/main.py")
    else:
        logger.error("\n⚠️  部分测试失败，请检查依赖安装")
        logger.error("  运行: pip install -r requirements.txt")

    logger.info("=" * 80)

    return all(results)


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
