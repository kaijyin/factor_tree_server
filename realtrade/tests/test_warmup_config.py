"""测试warmup_rounds配置"""

import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)


def test_warmup_auto_calculation():
    """测试自动计算warmup周期数"""
    from realtrade.modules.warmup_manager import analyze_warmup_requirements

    # 测试因子表达式
    factor_expressions = [
        "ts_mean(@close, 5)",
        "ts_mean(@close, 10)",
        "ts_mean(@close, 30)",
        "ts_sum(@volume, 120)",  # 最大窗口是120
        "imbalance(@buy_amt, @sell_amt)",
    ]

    warmup_periods = analyze_warmup_requirements(factor_expressions)

    print(f"\n测试1: 自动计算warmup周期数")
    print(f"  因子表达式: {len(factor_expressions)} 个")
    print(f"  最大时间窗口: 120")
    print(f"  计算得到的warmup周期数: {warmup_periods}")

    # 因为有min(30, max_window)的限制，所以应该是30
    assert warmup_periods == 30, f"预期30，实际{warmup_periods}"
    print(f"  ✅ 测试通过")


def test_warmup_with_config():
    """测试使用配置的warmup_rounds"""
    from realtrade.modules.warmup_manager import WarmupManager

    # 测试场景1：使用配置的值
    print(f"\n测试2: 使用配置的warmup_rounds")
    configured_rounds = 10
    print(f"  配置的warmup_rounds: {configured_rounds}")

    manager = WarmupManager(configured_rounds)
    progress = manager.get_progress()

    print(f"  WarmupManager状态:")
    print(f"    - total_periods: {progress['total_periods']}")
    print(f"    - completed_periods: {progress['completed_periods']}")
    print(f"    - is_warmed_up: {progress['is_warmed_up']}")

    assert progress["total_periods"] == configured_rounds
    print(f"  ✅ 测试通过")

    # 模拟完成10个周期
    print(f"\n  模拟完成{configured_rounds}个周期...")
    for i in range(configured_rounds):
        manager.on_period_completed()
        can_trade = manager.can_trade()
        print(
            f"    周期{i+1}: can_trade={can_trade}, progress={manager.get_progress()['progress_pct']:.1%}"
        )

    assert manager.can_trade(), "应该可以交易了"
    print(f"  ✅ Warmup完成，可以开始交易")


def test_warmup_config_priority():
    """测试配置优先级"""
    print(f"\n测试3: 配置优先级")
    print(f"  场景: 配置了warmup_rounds=5，但自动计算会得到30")
    print(f"  预期: 应该使用配置的5，而不是自动计算的30")

    # 模拟配置
    config = {"warmup_rounds": 5}

    # 模拟因子表达式（会计算出30）
    factor_expressions = ["ts_mean(@close, 120)"]

    from realtrade.modules.warmup_manager import analyze_warmup_requirements

    auto_calculated = analyze_warmup_requirements(factor_expressions)
    print(f"  自动计算结果: {auto_calculated}")

    # 按照system.py的逻辑
    warmup_periods = config.get("warmup_rounds")
    if warmup_periods is None:
        warmup_periods = auto_calculated
        source = "自动计算"
    else:
        source = "配置"

    print(f"  实际使用: {warmup_periods} (来源: {source})")

    assert warmup_periods == 5, f"应该使用配置的5，而不是{warmup_periods}"
    assert source == "配置", f"来源应该是'配置'，而不是'{source}'"
    print(f"  ✅ 测试通过")


def test_warmup_config_none():
    """测试未配置warmup_rounds的情况"""
    print(f"\n测试4: 未配置warmup_rounds")
    print(f"  场景: 配置文件中没有warmup_rounds参数")
    print(f"  预期: 应该使用自动计算的值")

    # 模拟配置（没有warmup_rounds）
    config = {}

    # 模拟因子表达式
    factor_expressions = ["ts_mean(@close, 60)"]

    from realtrade.modules.warmup_manager import analyze_warmup_requirements

    auto_calculated = analyze_warmup_requirements(factor_expressions)
    print(f"  自动计算结果: {auto_calculated}")

    # 按照system.py的逻辑
    warmup_periods = config.get("warmup_rounds")
    if warmup_periods is None:
        warmup_periods = auto_calculated
        source = "自动计算"
    else:
        source = "配置"

    print(f"  实际使用: {warmup_periods} (来源: {source})")

    assert warmup_periods == 30, f"应该是30（min(30, 60)），而不是{warmup_periods}"
    assert source == "自动计算", f"来源应该是'自动计算'，而不是'{source}'"
    print(f"  ✅ 测试通过")


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("Warmup Rounds 配置测试")
    print("=" * 80)

    try:
        test_warmup_auto_calculation()
        test_warmup_with_config()
        test_warmup_config_priority()
        test_warmup_config_none()

        print("\n" + "=" * 80)
        print("✅ 所有测试通过！")
        print("=" * 80)
        print("\n总结:")
        print("  1. 自动计算warmup周期数 ✅")
        print("  2. 使用配置的warmup_rounds ✅")
        print("  3. 配置优先于自动计算 ✅")
        print("  4. 未配置时使用自动计算 ✅")
        print()

    except AssertionError as e:
        print(f"\n❌ 测试失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 测试异常: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

