"""简化的仓位计算测试 - 独立运行"""

import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

import numpy as np
import math


# 直接复制 SymbolInfo 类的核心逻辑进行测试
class SymbolInfoTest:
    """用于测试的 SymbolInfo 类"""

    def __init__(
        self, symbol, min_notional, market_min_qty, market_step_size, valid_min_qty
    ):
        self.symbol = symbol
        self.min_notional = min_notional
        self.market_min_qty = market_min_qty
        self.market_step_size = market_step_size
        self.valid_min_qty = valid_min_qty

    def calculate_quantity(self, notional_value, price):
        """计算合法的成交量"""
        if price <= 0:
            print(f"❌ {self.symbol}: 价格必须大于0")
            return 0.0

        # 计算基础数量
        base_qty = notional_value / price

        # 确保满足最小金额要求
        if notional_value < self.min_notional:
            print(
                f"⚠️  {self.symbol}: 下单金额 {notional_value:.2f} 小于最小金额 {self.min_notional:.2f}"
            )
            base_qty = self.min_notional / price

        # 确保满足最小数量要求
        if base_qty < self.market_min_qty:
            base_qty = self.market_min_qty

        # 向上取整到最近的步进倍数
        if self.market_step_size > 0:
            steps = math.ceil(base_qty / self.market_step_size)
            qty = steps * self.market_step_size
        else:
            qty = base_qty

        # 使用预计算的最小合法数量
        if self.valid_min_qty is not None and qty < self.valid_min_qty:
            qty = self.valid_min_qty

        # 根据步进精度进行舍入
        if self.market_step_size > 0:
            decimal_places = len(str(self.market_step_size).split(".")[-1])
            qty = round(qty, decimal_places)

        return qty


def test_basic_quantity_calculation():
    """测试1: 基本的成交量计算"""
    print("\n" + "=" * 80)
    print("测试1: 基本的成交量计算")
    print("=" * 80)

    symbol_info = SymbolInfoTest(
        symbol="BTCUSDT",
        min_notional=5.0,
        market_min_qty=0.001,
        market_step_size=0.001,
        valid_min_qty=0.002,
    )

    # 测试: 1000 USDT / 50000 = 0.02 BTC
    notional = 1000.0
    price = 50000.0
    qty = symbol_info.calculate_quantity(notional, price)

    print(f"下单金额: {notional} USDT")
    print(f"价格: {price} USDT")
    print(f"计算的成交量: {qty} BTC")
    print(f"预期: 0.02 BTC")

    assert qty == 0.02, f"❌ 失败: 预期 0.02, 得到 {qty}"
    print("✅ 通过")
    return True


def test_realistic_btc_scenario():
    """测试2: 真实的BTC场景"""
    print("\n" + "=" * 80)
    print("测试2: 真实的BTC场景")
    print("=" * 80)

    symbol_info = SymbolInfoTest(
        symbol="BTCUSDT",
        min_notional=5.0,
        market_min_qty=0.001,
        market_step_size=0.001,
        valid_min_qty=0.002,
    )

    # 真实场景：10% 仓位，总资金 10000 USDT，BTC 价格 85000
    total_capital = 10000.0
    position_ratio = 0.1
    notional = position_ratio * total_capital  # 1000 USDT
    price = 85000.0

    qty = symbol_info.calculate_quantity(notional, price)

    print(f"总资金: {total_capital} USDT")
    print(f"仓位比例: {position_ratio} (10%)")
    print(f"下单金额: {notional} USDT")
    print(f"BTC价格: {price} USDT")
    print(f"基础成交量: {notional/price:.6f} BTC")
    print(f"向上取整后: {qty} BTC")
    print(f"预期: 0.012 BTC")
    print(f"实际价值: {qty * price:.2f} USDT")

    # 1000 / 85000 = 0.01176，向上取整到 0.012
    expected = 0.012
    assert abs(qty - expected) < 1e-6, f"❌ 失败: 预期 {expected}, 得到 {qty}"
    print("✅ 通过")
    return True


def test_min_notional_constraint():
    """测试3: 最小下单金额约束（与最小数量约束叠加）"""
    print("\n" + "=" * 80)
    print("测试3: 最小下单金额约束（与最小数量约束叠加）")
    print("=" * 80)

    symbol_info = SymbolInfoTest(
        symbol="BTCUSDT",
        min_notional=10.0,
        market_min_qty=0.001,
        market_step_size=0.001,
        valid_min_qty=0.001,
    )

    # 下单金额小于最小值，应该自动调整到最小金额
    # 但是！调整后的数量仍然需要满足最小数量约束
    notional = 5.0  # < 10.0
    price = 50000.0
    qty = symbol_info.calculate_quantity(notional, price)

    print(f"尝试下单金额: {notional} USDT")
    print(f"最小下单金额: {symbol_info.min_notional} USDT")
    print(f"最小数量: {symbol_info.market_min_qty} BTC")
    print(f"价格: {price} USDT")
    print(f"\n计算过程:")
    print(f"  1. 基础数量: {notional/price:.6f} BTC")
    print(f"  2. 调整到最小金额: {symbol_info.min_notional/price:.6f} BTC")
    print(f"  3. 但这仍小于最小数量 {symbol_info.market_min_qty}, 使用最小数量")
    print(f"\n最终成交量: {qty} BTC")
    print(f"实际下单金额: {qty * price:.2f} USDT")

    # 关键：必须同时满足最小金额和最小数量约束
    # min_notional/price = 0.0002，但 market_min_qty = 0.001
    # 所以最终应该是 max(0.0002, 0.001) = 0.001
    expected = symbol_info.market_min_qty  # 0.001，不是 0.0002！
    assert abs(qty - expected) < 1e-6, f"❌ 失败: 预期 {expected}, 得到 {qty}"
    assert qty >= symbol_info.market_min_qty, "❌ 失败: 数量小于最小数量"
    assert (
        qty * price >= symbol_info.min_notional or qty >= symbol_info.market_min_qty
    ), "❌ 失败: 必须满足最小金额或最小数量约束"
    print("✅ 通过 - 正确处理了叠加约束")
    return True


def test_min_qty_vs_min_notional():
    """测试3.5: 最小数量约束优先于最小金额约束"""
    print("\n" + "=" * 80)
    print("测试3.5: 最小数量约束优先于最小金额约束")
    print("=" * 80)

    # 场景：高价币种，最小金额会导致很小的数量
    symbol_info = SymbolInfoTest(
        symbol="BTCUSDT",
        min_notional=5.0,  # 最小 5 USDT
        market_min_qty=0.01,  # 但最小必须 0.01 BTC
        market_step_size=0.01,
        valid_min_qty=0.01,
    )

    # 尝试下单 5 USDT
    notional = 5.0
    price = 100000.0  # BTC 价格 10万
    qty = symbol_info.calculate_quantity(notional, price)

    print(f"BTC 价格: {price:.0f} USDT (高价)")
    print(f"尝试下单: {notional} USDT")
    print(f"最小金额: {symbol_info.min_notional} USDT")
    print(f"最小数量: {symbol_info.market_min_qty} BTC")
    print(f"\n如果只考虑最小金额:")
    print(f"  数量 = {notional/price:.6f} BTC")
    print(f"\n但这小于最小数量 {symbol_info.market_min_qty} BTC，所以:")
    print(f"  实际数量 = {qty} BTC")
    print(f"  实际金额 = {qty * price:.0f} USDT (远超过最初的 {notional} USDT!)")

    # 最终必须使用 market_min_qty，即使这意味着超出我们想要的金额
    assert (
        qty == symbol_info.market_min_qty
    ), f"应该使用最小数量 {symbol_info.market_min_qty}"
    assert qty * price > notional, "实际金额会远大于尝试的金额"
    print("✅ 通过 - 这就是为什么需要 valid_min_qty 预计算！")
    return True


def test_step_size_rounding():
    """测试4: 步进约束"""
    print("\n" + "=" * 80)
    print("测试4: 步进约束")
    print("=" * 80)

    symbol_info = SymbolInfoTest(
        symbol="ETHUSDT",
        min_notional=5.0,
        market_min_qty=0.01,
        market_step_size=0.01,  # 步进 0.01
        valid_min_qty=0.01,
    )

    # 1000 USDT / 3333.33 = 0.300003，应该向上取整到 0.31
    notional = 1000.0
    price = 3333.33
    qty = symbol_info.calculate_quantity(notional, price)

    base_qty = notional / price
    expected_steps = math.ceil(base_qty / symbol_info.market_step_size)
    expected = expected_steps * symbol_info.market_step_size

    print(f"下单金额: {notional} USDT")
    print(f"价格: {price} USDT")
    print(f"基础成交量: {base_qty:.6f} ETH")
    print(f"步进: {symbol_info.market_step_size}")
    print(f"需要步数: {expected_steps}")
    print(f"向上取整后: {qty} ETH")
    print(f"预期: {expected} ETH")

    assert abs(qty - expected) < 1e-6, f"❌ 失败: 预期 {expected}, 得到 {qty}"
    print("✅ 通过")
    return True


def test_position_manager_logic():
    """测试5: PositionManager 逻辑"""
    print("\n" + "=" * 80)
    print("测试5: PositionManager 仓位分配逻辑")
    print("=" * 80)

    # 模拟 PositionManager 的逻辑
    seg_num = 10
    max_position_per_symbol = 0.1

    # 创建100个预测值
    np.random.seed(42)
    predictions = np.random.randn(100)
    symbols = [f"SYM{i}" for i in range(100)]

    # 排序分组
    sorted_indices = np.argsort(predictions)
    seg_size = max(1, len(predictions) // seg_num)

    # 最后一组做多
    long_segment = seg_num - 1
    start_idx = long_segment * seg_size
    long_indices = sorted_indices[start_idx:]

    # 计算每个做多symbol的仓位
    pos_per_long = min(max_position_per_symbol, 1.0 / len(long_indices))

    print(f"总symbol数: {len(predictions)}")
    print(f"分组数: {seg_num}")
    print(f"每组大小: ~{seg_size}")
    print(f"做多组: 第{long_segment}组")
    print(f"做多symbol数: {len(long_indices)}")
    print(f"每个做多仓位: {pos_per_long:.4f} ({pos_per_long*100:.2f}%)")
    print(
        f"总仓位: {pos_per_long * len(long_indices):.4f} ({pos_per_long * len(long_indices)*100:.2f}%)"
    )

    assert len(long_indices) > 0, "❌ 失败: 没有做多的symbol"
    assert pos_per_long <= max_position_per_symbol, f"❌ 失败: 单个仓位超过最大值"
    print("✅ 通过")
    return True


def test_full_workflow():
    """测试6: 完整工作流"""
    print("\n" + "=" * 80)
    print("测试6: 完整的仓位计算工作流")
    print("=" * 80)

    # 1. 创建几个symbol的信息
    symbols_info = {
        "BTCUSDT": SymbolInfoTest("BTCUSDT", 5.0, 0.001, 0.001, 0.002),
        "ETHUSDT": SymbolInfoTest("ETHUSDT", 5.0, 0.01, 0.01, 0.01),
        "BNBUSDT": SymbolInfoTest("BNBUSDT", 5.0, 0.01, 0.01, 0.01),
    }

    # 2. 模拟预测结果和仓位比例
    position_ratios = {
        "BTCUSDT": 0.1,  # 10% 做多
        "ETHUSDT": -0.05,  # 5% 做空
        "BNBUSDT": 0.08,  # 8% 做多
    }

    # 3. 总资金
    total_capital = 10000.0

    # 4. 模拟当前持仓（币数量）
    current_positions = {
        "BTCUSDT": 0.005,  # 持有 0.005 BTC
        "ETHUSDT": 0.0,  # 没有持仓
        "BNBUSDT": 0.0,
    }

    # 5. 模拟价格
    prices = {
        "BTCUSDT": 85000.0,
        "ETHUSDT": 3000.0,
        "BNBUSDT": 600.0,
    }

    print(f"总资金: {total_capital} USDT")
    print(f"\n目标仓位比例:")
    for symbol, ratio in position_ratios.items():
        print(f"  {symbol}: {ratio:+.2%}")

    print(f"\n当前持仓:")
    for symbol, qty in current_positions.items():
        print(f"  {symbol}: {qty}")

    # 6. 计算目标成交量和需要调整的量
    print(f"\n计算过程:")
    target_quantities = {}
    orders = []

    for symbol, ratio in position_ratios.items():
        # 计算目标金额
        target_notional = abs(ratio) * total_capital

        # 计算目标数量
        price = prices[symbol]
        info = symbols_info[symbol]
        target_qty = info.calculate_quantity(target_notional, price)

        # 处理做空
        if ratio < 0:
            target_qty = -target_qty

        target_quantities[symbol] = target_qty

        # 计算需要调整的量
        current_qty = current_positions.get(symbol, 0.0)
        delta_qty = target_qty - current_qty

        print(f"\n  {symbol}:")
        print(f"    仓位比例: {ratio:+.2%}")
        print(f"    目标金额: {target_notional:.2f} USDT")
        print(f"    价格: {price:.2f}")
        print(f"    目标数量: {target_qty:+.6f}")
        print(f"    当前数量: {current_qty:+.6f}")
        print(f"    需调整: {delta_qty:+.6f}")

        if abs(delta_qty) >= info.valid_min_qty:
            side = "BUY" if delta_qty > 0 else "SELL"
            orders.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "quantity": abs(delta_qty),
                }
            )
            print(f"    ▶ 下单: {side} {abs(delta_qty):.6f}")

    print(f"\n总共需要下单: {len(orders)} 个")

    # 验证
    assert len(orders) > 0, "❌ 失败: 没有生成订单"
    print("✅ 通过")
    return True


def run_all_tests():
    """运行所有测试"""
    print("\n" + "🚀 " * 40)
    print("开始运行仓位计算测试套件")
    print("🚀 " * 40)

    tests = [
        ("基本成交量计算", test_basic_quantity_calculation),
        ("真实BTC场景", test_realistic_btc_scenario),
        ("最小金额约束（叠加）", test_min_notional_constraint),
        ("最小数量优先", test_min_qty_vs_min_notional),
        ("步进约束", test_step_size_rounding),
        ("PositionManager逻辑", test_position_manager_logic),
        ("完整工作流", test_full_workflow),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            test_func()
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
    success = run_all_tests()
    sys.exit(0 if success else 1)
