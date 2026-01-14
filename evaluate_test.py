"""
CrossSectionEvaluator 测试脚本

测试不同场景下的指标计算结果，包括：
1. 基本场景：等权收益
2. 流动性约束场景
3. 边界情况：NaN值、极端值
4. 多周期回测
"""

import sys
import os

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import logging
from util.evaluate import CrossSectionEvaluator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_basic_equal_weight():
    """
    测试1：基本场景 - 等权收益

    场景：
    - 10个标的，5个时间点
    - 因子值递增：标的0最小，标的9最大
    - 收益与因子值正相关
    - 不使用流动性约束

    预期：
    - IC > 0（因子值与收益正相关）
    - RankIC > 0
    - 多空收益 > 0（做多高因子值，做空低因子值）
    """
    logger.info("=" * 80)
    logger.info("测试1：基本场景 - 等权收益")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 5, 10
    seg_num = 5

    # 生成因子值：标的0最小，标的9最大（每个时间点都是这个顺序）
    factor_values = np.zeros((T, N))
    for t in range(T):
        factor_values[t] = np.arange(N) + np.random.randn(N) * 0.1

    # 生成收益：与因子值正相关 + 噪音
    returns = np.zeros((T, N))
    for t in range(T):
        returns[t] = factor_values[t] * 0.01 + np.random.randn(N) * 0.005

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")
    logger.info(f"RankIC均值: {evaluator.metrics.get('rankic', np.nan):.4f}")
    logger.info(f"多空收益均值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}")
    logger.info(f"换手率: {evaluator.metrics.get('turnover_rate', np.nan):.4f}")

    # 验证
    assert evaluator.metrics.get("ic", np.nan) > 0, "IC应该为正"
    assert evaluator.metrics.get("rankic", np.nan) > 0, "RankIC应该为正"
    logger.info("✓ 测试通过：IC和RankIC为正")

    logger.info("")


def test_liquidity_constraint():
    """
    测试2：流动性约束场景

    场景：
    - 10个标的，5个时间点
    - 因子值递增
    - 收益与因子值正相关
    - 使用流动性约束，且流动性充足

    预期：
    - 多空收益应该与等权场景接近（流动性充足时）
    - 实际投入资金应该接近计划资金
    """
    logger.info("=" * 80)
    logger.info("测试2：流动性约束 - 流动性充足")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 5, 10
    seg_num = 5
    money = 10000

    # 生成因子值
    factor_values = np.zeros((T, N))
    for t in range(T):
        factor_values[t] = np.arange(N) + np.random.randn(N) * 0.1

    # 生成收益
    returns = np.zeros((T, N))
    for t in range(T):
        returns[t] = factor_values[t] * 0.01 + np.random.randn(N) * 0.005

    # 生成流动性矩阵（充足）
    liquidity = np.full((T, N), 2000.0)  # 每个标的都可以交易2000

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
        liquidity=liquidity,
        money=money,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")
    logger.info(f"RankIC均值: {evaluator.metrics.get('rankic', np.nan):.4f}")
    logger.info(f"多空收益均值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}")
    logger.info(f"换手率: {evaluator.metrics.get('turnover_rate', np.nan):.4f}")

    # 验证
    assert evaluator.metrics.get("ic", np.nan) > 0, "IC应该为正"
    assert evaluator.metrics.get("long_short_mean", np.nan) > 0, "多空收益应该为正"
    logger.info("✓ 测试通过：流动性充足时收益为正")

    logger.info("")


def test_liquidity_constraint_insufficient():
    """
    测试3：流动性约束 - 流动性不足

    场景：
    - 10个标的，5个时间点
    - 因子值递增
    - 收益与因子值正相关（强相关）
    - 使用流动性约束，但流动性严重不足

    预期：
    - 即使流动性不足，收益率计算应该基于实际投入的资金
    - 多空收益应该仍然为正（因为用实际投入金额做分母）
    """
    logger.info("=" * 80)
    logger.info("测试3：流动性约束 - 流动性不足")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 5, 10
    seg_num = 5
    money = 10000

    # 生成因子值
    factor_values = np.zeros((T, N))
    for t in range(T):
        factor_values[t] = np.arange(N) + np.random.randn(N) * 0.1

    # 生成收益（强相关，收益更大）
    returns = np.zeros((T, N))
    for t in range(T):
        returns[t] = factor_values[t] * 0.02 + np.random.randn(N) * 0.005

    # 生成流动性矩阵（不足）- 只能用到30%的资金
    liquidity = np.full((T, N), 300.0)  # 每个标的只能交易300

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
        liquidity=liquidity,
        money=money,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")
    logger.info(f"RankIC均值: {evaluator.metrics.get('rankic', np.nan):.4f}")
    logger.info(f"多空收益均值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}")
    logger.info(f"换手率: {evaluator.metrics.get('turnover_rate', np.nan):.4f}")

    # 关键验证：即使流动性不足，收益应该为正（因为修复了bug）
    assert evaluator.metrics.get("ic", np.nan) > 0, "IC应该为正"
    assert (
        evaluator.metrics.get("long_short_mean", np.nan) > 0
    ), f"多空收益应该为正（当前值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}）"
    logger.info("✓ 测试通过：流动性不足时，收益率计算正确（基于实际投入）")

    logger.info("")


def test_negative_correlation():
    """
    测试4：负相关因子

    场景：
    - 因子值与收益负相关
    - 做多高因子值应该亏损，做空低因子值应该盈利

    预期：
    - IC < 0
    - 多空收益 < 0（因为策略是反的）
    """
    logger.info("=" * 80)
    logger.info("测试4：负相关因子")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 5, 10
    seg_num = 5

    # 生成因子值
    factor_values = np.zeros((T, N))
    for t in range(T):
        factor_values[t] = np.arange(N) + np.random.randn(N) * 0.1

    # 生成收益：与因子值负相关
    returns = np.zeros((T, N))
    for t in range(T):
        returns[t] = -factor_values[t] * 0.01 + np.random.randn(N) * 0.005

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")
    logger.info(f"RankIC均值: {evaluator.metrics.get('rankic', np.nan):.4f}")
    logger.info(f"多空收益均值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}")

    # 验证
    assert evaluator.metrics.get("ic", np.nan) < 0, "IC应该为负"
    assert evaluator.metrics.get("rankic", np.nan) < 0, "RankIC应该为负"
    assert evaluator.metrics.get("long_short_mean", np.nan) < 0, "多空收益应该为负"
    logger.info("✓ 测试通过：负相关因子的指标正确")

    logger.info("")


def test_with_nan_values():
    """
    测试5：包含NaN值的场景

    场景：
    - 部分因子值和收益为NaN

    预期：
    - 能正确处理NaN值
    - 不会崩溃
    - 计算结果基于有效样本
    """
    logger.info("=" * 80)
    logger.info("测试5：包含NaN值")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 5, 10
    seg_num = 5

    # 生成因子值，包含NaN
    factor_values = np.zeros((T, N))
    for t in range(T):
        factor_values[t] = np.arange(N) + np.random.randn(N) * 0.1
    # 随机设置30%为NaN
    mask = np.random.rand(T, N) < 0.3
    factor_values[mask] = np.nan

    # 生成收益，包含NaN
    returns = np.zeros((T, N))
    for t in range(T):
        returns[t] = factor_values[t] * 0.01 + np.random.randn(N) * 0.005
    # 再随机设置一些为NaN
    mask = np.random.rand(T, N) < 0.2
    returns[mask] = np.nan

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")
    logger.info(f"RankIC均值: {evaluator.metrics.get('rankic', np.nan):.4f}")
    logger.info(f"多空收益均值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}")

    # 验证：不应该崩溃，且结果是有限值（或NaN）
    assert np.isfinite(evaluator.metrics.get("ic", np.nan)) or np.isnan(
        evaluator.metrics.get("ic", np.nan)
    )
    logger.info("✓ 测试通过：正确处理NaN值")

    logger.info("")


def test_high_turnover():
    """
    测试6：高换手率场景

    场景：
    - 因子值每个时间点随机打乱
    - 预期换手率接近100%
    """
    logger.info("=" * 80)
    logger.info("测试6：高换手率场景")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 10, 20
    seg_num = 5

    # 生成因子值：每个时间点完全随机
    factor_values = np.random.randn(T, N)

    # 生成收益：与因子值弱相关
    returns = factor_values * 0.005 + np.random.randn(T, N) * 0.01

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"换手率: {evaluator.metrics.get('turnover_rate', np.nan):.4f}")
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")

    # 验证：换手率应该很高（接近1.0）
    assert evaluator.metrics.get("turnover_rate", 0) > 0.7, "随机因子的换手率应该很高"
    logger.info("✓ 测试通过：高换手率场景正确")

    logger.info("")


def test_real_world_scenario():
    """
    测试7：模拟真实场景

    场景：
    - 模拟加密货币市场
    - 100个标的，30天数据
    - 因子值与收益有一定相关性，但有噪音
    - 使用流动性约束
    """
    logger.info("=" * 80)
    logger.info("测试7：模拟真实场景（100个标的，30天）")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 30, 100
    seg_num = 10
    money = 100000

    # 生成因子值（有一定持续性）
    factor_values = np.zeros((T, N))
    factor_values[0] = np.random.randn(N)
    for t in range(1, T):
        factor_values[t] = factor_values[t - 1] * 0.7 + np.random.randn(N) * 0.3

    # 生成收益（与因子值相关 + 市场噪音）
    returns = np.zeros((T, N))
    market_return = np.random.randn(T) * 0.02  # 市场收益
    for t in range(T):
        returns[t] = (
            factor_values[t] * 0.005 + market_return[t] + np.random.randn(N) * 0.015
        )

    # 生成流动性矩阵（不同标的流动性不同）
    base_liquidity = np.random.uniform(500, 5000, N)
    liquidity = np.zeros((T, N))
    for t in range(T):
        liquidity[t] = base_liquidity * np.random.uniform(0.8, 1.2, N)

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 创建评估器
    evaluator = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.0005,
        liquidity=liquidity,
        money=money,
    )

    # 计算指标
    evaluator.calculate_metrics()

    # 输出结果
    logger.info(f"IC均值: {evaluator.metrics.get('ic', np.nan):.4f}")
    logger.info(f"ICIR: {evaluator.metrics.get('icir', np.nan):.4f}")
    logger.info(f"RankIC均值: {evaluator.metrics.get('rankic', np.nan):.4f}")
    logger.info(f"RankICIR: {evaluator.metrics.get('rankicir', np.nan):.4f}")
    logger.info(f"多空收益均值: {evaluator.metrics.get('long_short_mean', np.nan):.6f}")
    logger.info(f"换手率: {evaluator.metrics.get('turnover_rate', np.nan):.4f}")

    # 验证
    assert np.isfinite(evaluator.metrics.get("ic", np.nan)), "IC应该是有限值"
    assert np.isfinite(
        evaluator.metrics.get("long_short_mean", np.nan)
    ), "多空收益应该是有限值"
    logger.info("✓ 测试通过：真实场景模拟正确")

    logger.info("")


def compare_liquidity_vs_no_liquidity():
    """
    测试8：对比流动性约束 vs 无约束

    对比同样的数据，使用和不使用流动性约束的结果差异
    """
    logger.info("=" * 80)
    logger.info("测试8：对比流动性约束 vs 无约束")
    logger.info("=" * 80)

    np.random.seed(42)
    T, N = 10, 20
    seg_num = 5
    money = 10000

    # 生成因子值
    factor_values = np.zeros((T, N))
    for t in range(T):
        factor_values[t] = np.arange(N) + np.random.randn(N) * 0.1

    # 生成收益
    returns = np.zeros((T, N))
    for t in range(T):
        returns[t] = factor_values[t] * 0.01 + np.random.randn(N) * 0.005

    # 生成流动性矩阵（中等流动性）
    liquidity = np.full((T, N), 800.0)

    timestamps = pd.date_range("2024-01-01", periods=T, freq="1D")

    # 场景1：无流动性约束
    evaluator_no_liq = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
    )
    evaluator_no_liq.calculate_metrics()

    # 场景2：有流动性约束
    evaluator_with_liq = CrossSectionEvaluator(
        factor_values=factor_values,
        returns=returns,
        timestamps=timestamps,
        returns_raw=returns,
        ret_step=1,
        seg_num=seg_num,
        fee_rate=0.001,
        liquidity=liquidity,
        money=money,
    )
    evaluator_with_liq.calculate_metrics()

    # 对比结果
    logger.info("【无流动性约束】")
    logger.info(f"  IC: {evaluator_no_liq.metrics.get('ic', np.nan):.4f}")
    logger.info(
        f"  多空收益: {evaluator_no_liq.metrics.get('long_short_mean', np.nan):.6f}"
    )

    logger.info("【有流动性约束】")
    logger.info(f"  IC: {evaluator_with_liq.metrics.get('ic', np.nan):.4f}")
    logger.info(
        f"  多空收益: {evaluator_with_liq.metrics.get('long_short_mean', np.nan):.6f}"
    )

    # 验证：IC应该相同（因为IC计算不依赖流动性）
    ic_diff = abs(
        evaluator_no_liq.metrics.get("ic", 0) - evaluator_with_liq.metrics.get("ic", 0)
    )
    assert ic_diff < 0.001, "两种方式的IC应该相同"

    # 验证：两种方式的多空收益符号应该一致
    assert (
        evaluator_no_liq.metrics.get("long_short_mean", 0)
        * evaluator_with_liq.metrics.get("long_short_mean", 0)
        > 0
    ), "两种方式的多空收益符号应该一致"

    logger.info("✓ 测试通过：流动性约束对比正确")
    logger.info("")


def run_all_tests():
    """运行所有测试"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("开始运行 CrossSectionEvaluator 测试套件")
    logger.info("=" * 80)
    logger.info("")

    try:
        test_basic_equal_weight()
        test_liquidity_constraint()
        test_liquidity_constraint_insufficient()
        test_negative_correlation()
        test_with_nan_values()
        test_high_turnover()
        test_real_world_scenario()
        compare_liquidity_vs_no_liquidity()

        logger.info("=" * 80)
        logger.info("✓ 所有测试通过！")
        logger.info("=" * 80)

    except AssertionError as e:
        logger.error("=" * 80)
        logger.error(f"✗ 测试失败: {str(e)}")
        logger.error("=" * 80)
        raise
    except Exception as e:
        logger.error("=" * 80)
        logger.error(f"✗ 测试出错: {str(e)}")
        logger.error("=" * 80)
        raise


if __name__ == "__main__":
    run_all_tests()
