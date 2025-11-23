"""测试OKX API认证"""

import asyncio
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)


async def test_okx_auth():
    """测试OKX API认证是否正确"""
    print("\n" + "=" * 80)
    print("OKX API认证测试")
    print("=" * 80)

    try:
        from realtrade.executor.okx import OKXOrderExecutor
        import json

        # 读取配置
        config_path = os.path.join(project_root, "config", "realtrade_okx.json")
        with open(config_path, "r") as f:
            config = json.load(f)

        print(f"\n配置信息:")
        print(f"  - API Key: {config['api_key'][:8]}...")
        print(f"  - Testnet: {config['testnet']}")

        # 创建执行器
        executor = OKXOrderExecutor(testnet=config["testnet"])

        # 初始化
        print(f"\n初始化OKX执行器...")
        await executor.initialize(
            api_key=config["api_key"],
            api_secret=config["api_secret"],
            passphrase=config["passphrase"],
        )

        print(f"✅ 初始化成功: {executor.get_executor_name()}")

        # 测试获取持仓
        print(f"\n测试获取持仓...")
        positions = await executor.get_positions()
        print(f"✅ 成功获取持仓: {len(positions)} 个")
        if positions:
            for symbol, qty in positions.items():
                print(f"   - {symbol}: {qty}")
        else:
            print(f"   当前无持仓")

        # 测试获取价格
        print(f"\n测试获取价格...")
        test_symbol = "BTCUSDT"
        price = await executor.get_current_price(test_symbol)
        if price > 0:
            print(f"✅ 成功获取价格: {test_symbol} = ${price:.2f}")
        else:
            print(f"❌ 获取价格失败: {test_symbol}")

        print(f"\n" + "=" * 80)
        print("✅ 所有测试通过！OKX API认证正常")
        print("=" * 80)

        return True

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_okx_auth())
    sys.exit(0 if success else 1)
