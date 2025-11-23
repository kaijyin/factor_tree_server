"""测试并发调仓的性能"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)


async def test_concurrent_rebalance_performance():
    """测试并发调仓的性能提升"""
    print("\n" + "=" * 80)
    print("并发调仓性能测试")
    print("=" * 80)

    # 模拟 order_executor
    mock_executor = AsyncMock()

    # 模拟获取价格（每次耗时100ms）
    async def mock_get_price(symbol):
        await asyncio.sleep(0.1)  # 模拟网络延迟
        return 1000.0

    # 模拟下单（每次耗时100ms）
    async def mock_place_order(order):
        await asyncio.sleep(0.1)  # 模拟网络延迟
        order.status = "FILLED"
        return order

    mock_executor.get_current_price = mock_get_price
    mock_executor.place_order = mock_place_order
    mock_executor.get_executor_name = lambda: "Mock Executor"

    # 模拟 symbol_info_manager
    mock_symbol_manager = MagicMock()
    mock_symbol_manager.calculate_quantity = (
        lambda symbol, notional, price: notional / price
    )

    mock_symbol_info = MagicMock()
    mock_symbol_info.valid_min_qty = 0.001
    mock_symbol_manager.get_symbol_info = lambda symbol: mock_symbol_info

    # 导入 OrderManager
    from realtrade.modules.order_manager import OrderManager
    from realtrade.core.data_types import Order, OrderSide, OrderType

    # 创建 OrderManager
    manager = OrderManager(
        order_executor=mock_executor,
        symbol_info_manager=mock_symbol_manager,
        total_capital=10000.0,
        slippage=0.0001,
        use_limit_order=False,
    )

    # 准备测试数据：10个symbol需要调仓
    num_symbols = 10
    target_positions = {f"SYM{i}": 0.1 for i in range(num_symbols)}
    current_positions = {f"SYM{i}": 0.0 for i in range(num_symbols)}

    print(f"\n测试场景:")
    print(f"  - Symbol数量: {num_symbols}")
    print(f"  - 每个symbol需要调仓")
    print(f"  - 获取价格耗时: 100ms")
    print(f"  - 下单耗时: 100ms")
    print(f"  - 每个symbol总耗时: 200ms")

    # 执行并发调仓
    print(f"\n开始并发调仓...")
    start_time = time.time()
    orders = await manager.execute_rebalance(target_positions, current_positions)
    elapsed = time.time() - start_time

    print(f"\n结果:")
    print(f"  - 提交订单数: {len(orders)}")
    print(f"  - 实际耗时: {elapsed:.3f}s")
    print(f"  - 串行预计耗时: {num_symbols * 0.2:.3f}s")
    print(f"  - 性能提升: {(num_symbols * 0.2 / elapsed):.1f}x")

    # 验证
    assert len(orders) == num_symbols, f"应该生成 {num_symbols} 个订单"
    assert elapsed < 0.5, f"并发执行应该快于0.5s，实际 {elapsed:.3f}s"

    # 理想情况下应该接近 0.2s（单个symbol的时间）
    # 但由于并发调度开销，实际会稍慢
    print(f"\n✅ 测试通过!")
    print(f"   并发执行 {num_symbols} 个订单仅需 {elapsed:.3f}s")
    print(f"   如果串行执行需要 {num_symbols * 0.2:.1f}s")

    return True


async def test_concurrent_error_handling():
    """测试并发调仓的错误处理"""
    print("\n" + "=" * 80)
    print("并发调仓错误处理测试")
    print("=" * 80)

    # 模拟 order_executor，某些symbol会失败
    mock_executor = AsyncMock()

    failure_symbols = {"SYM3", "SYM7"}  # 这些symbol会失败

    async def mock_get_price(symbol):
        await asyncio.sleep(0.05)
        if symbol in failure_symbols:
            raise Exception(f"{symbol} price fetch failed")
        return 1000.0

    async def mock_place_order(order):
        await asyncio.sleep(0.05)
        order.status = "FILLED"
        return order

    mock_executor.get_current_price = mock_get_price
    mock_executor.place_order = mock_place_order
    mock_executor.get_executor_name = lambda: "Mock Executor"

    # 模拟 symbol_info_manager
    mock_symbol_manager = MagicMock()
    mock_symbol_manager.calculate_quantity = (
        lambda symbol, notional, price: notional / price
    )

    mock_symbol_info = MagicMock()
    mock_symbol_info.valid_min_qty = 0.001
    mock_symbol_manager.get_symbol_info = lambda symbol: mock_symbol_info

    # 导入 OrderManager
    from realtrade.modules.order_manager import OrderManager

    # 创建 OrderManager
    manager = OrderManager(
        order_executor=mock_executor,
        symbol_info_manager=mock_symbol_manager,
        total_capital=10000.0,
        slippage=0.0001,
        use_limit_order=False,
    )

    # 准备测试数据：10个symbol，其中2个会失败
    num_symbols = 10
    target_positions = {f"SYM{i}": 0.1 for i in range(num_symbols)}
    current_positions = {f"SYM{i}": 0.0 for i in range(num_symbols)}

    print(f"\n测试场景:")
    print(f"  - Symbol数量: {num_symbols}")
    print(f"  - 失败的symbol: {failure_symbols}")

    # 执行并发调仓
    print(f"\n开始并发调仓...")
    start_time = time.time()
    orders = await manager.execute_rebalance(target_positions, current_positions)
    elapsed = time.time() - start_time

    expected_success = num_symbols - len(failure_symbols)

    print(f"\n结果:")
    print(f"  - 成功订单数: {len(orders)}")
    print(f"  - 预期成功数: {expected_success}")
    print(f"  - 耗时: {elapsed:.3f}s")

    # 验证
    assert (
        len(orders) == expected_success
    ), f"应该成功 {expected_success} 个订单，实际 {len(orders)}"

    print(f"\n✅ 测试通过!")
    print(f"   即使某些symbol失败，其他symbol的订单仍然成功")
    print(f"   错误被正确隔离和处理")

    return True


async def run_all_tests():
    """运行所有测试"""
    print("\n" + "🚀 " * 40)
    print("并发调仓测试套件")
    print("🚀 " * 40)

    tests = [
        ("并发性能测试", test_concurrent_rebalance_performance),
        ("并发错误处理测试", test_concurrent_error_handling),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            await test_func()
            passed += 1
        except AssertionError as e:
            failed += 1
            print(f"\n❌ 测试失败: {name}")
            print(f"   错误: {e}")
        except Exception as e:
            failed += 1
            print(f"\n❌ 测试异常: {name}")
            print(f"   错误: {e}")
            import traceback

            traceback.print_exc()

    print("\n" + "=" * 80)
    print("测试结果汇总")
    print("=" * 80)
    print(f"✅ 通过: {passed}/{len(tests)}")
    print(f"❌ 失败: {failed}/{len(tests)}")
    print(f"成功率: {passed/len(tests)*100:.1f}%")

    if failed == 0:
        print("\n🎉 所有测试通过！")
    else:
        print(f"\n⚠️  有 {failed} 个测试失败")

    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(run_all_tests())
    sys.exit(0 if success else 1)
