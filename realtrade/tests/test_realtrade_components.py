"""实盘系统组件测试脚本"""

import asyncio
import logging
import sys
import os

# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

from realtrade.factory import (
    MarketDataSourceFactory,
    OrderExecutorFactory,
    PredictorFactory,
)
from realtrade.core import TimeAligner, CrossSectionNormalizer, BucketThresholdLoader
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_market_data_source():
    """测试行情数据源"""
    logger.info("测试Binance行情数据源...")

    source = MarketDataSourceFactory.create("binance", testnet=True)

    try:
        # 连接
        await source.connect(["BTCUSDT"])
        assert source.is_connected(), "连接失败"

        # 订阅
        queue = await source.subscribe_trades("BTCUSDT")

        # 等待接收几条数据
        logger.info("等待接收trades数据（5秒）...")
        await asyncio.sleep(5)

        count = queue.qsize()
        logger.info(f"接收到 {count} 条trades")

        # 断开
        await source.disconnect()
        assert not source.is_connected(), "断开失败"

        logger.info("✅ 行情数据源测试通过")

    except Exception as e:
        logger.error(f"❌ 行情数据源测试失败: {e}")


def test_time_aligner():
    """测试时间对齐"""
    logger.info("测试时间对齐工具...")

    from datetime import datetime

    # 测试时间对齐
    dt = datetime(2025, 1, 20, 10, 45, 30)
    aligned = TimeAligner.get_current_period_timestamp(dt, 30)
    expected = datetime(2025, 1, 20, 10, 30, 0)

    assert aligned == expected, f"时间对齐错误: {aligned} != {expected}"

    # 测试下一个周期
    next_period = TimeAligner.get_next_period_timestamp(dt, 30)
    expected_next = datetime(2025, 1, 20, 11, 0, 0)

    assert (
        next_period == expected_next
    ), f"下一周期错误: {next_period} != {expected_next}"

    logger.info("✅ 时间对齐测试通过")


def test_normalizer():
    """测试标准化器"""
    logger.info("测试截面标准化...")

    # 创建测试数据
    factor_matrix = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
        ]
    )

    normalizer = CrossSectionNormalizer()
    normalized = normalizer.normalize_factors(factor_matrix)

    # 检查形状
    assert normalized.shape == factor_matrix.shape, "形状不一致"

    # 检查每行的范围应该在 [-1, 1] 之间
    for i in range(normalized.shape[0]):
        min_val = normalized[i].min()
        max_val = normalized[i].max()
        assert -1.0 <= min_val <= 1.0, f"最小值超出范围: {min_val}"
        assert -1.0 <= max_val <= 1.0, f"最大值超出范围: {max_val}"

    logger.info("✅ 标准化测试通过")


def test_predictor():
    """测试预测器加载"""
    logger.info("测试LGBM预测器...")

    try:
        predictor = PredictorFactory.create("lgbm")

        # 这里需要实际的模型路径
        model_path = "output/model/lgbm_cs/baseline_30m"

        if os.path.exists(model_path):
            predictor.load_model(model_path)
            info = predictor.get_model_info()
            logger.info(f"模型信息: {info}")
            logger.info("✅ 预测器测试通过")
        else:
            logger.warning(f"⚠️  模型路径不存在，跳过加载测试: {model_path}")

    except Exception as e:
        logger.error(f"❌ 预测器测试失败: {e}")


def test_bucket_threshold_loader():
    """测试阈值加载器"""
    logger.info("测试分桶阈值加载器...")

    threshold_file = "config/bucket_thresholds.json"

    if os.path.exists(threshold_file):
        loader = BucketThresholdLoader(threshold_file)

        # 获取摘要
        summary = loader.get_summary()
        logger.info(f"阈值摘要: {summary}")

        # 获取某个symbol的阈值
        symbols = loader.get_all_symbols()
        if symbols:
            test_symbol = symbols[0]
            thresholds = loader.get_thresholds(test_symbol)
            logger.info(f"{test_symbol} 阈值: {thresholds}")

        logger.info("✅ 阈值加载器测试通过")
    else:
        logger.warning(f"⚠️  阈值文件不存在，跳过测试: {threshold_file}")


async def main():
    """运行所有测试"""
    logger.info("=" * 80)
    logger.info("开始实盘系统组件测试")
    logger.info("=" * 80)

    # 基础工具测试
    test_time_aligner()
    test_normalizer()
    test_bucket_threshold_loader()
    test_predictor()

    # 异步组件测试
    # 注意：需要有效的网络连接和API
    try:
        await test_market_data_source()
    except Exception as e:
        logger.warning(f"⚠️  行情数据源测试跳过: {e}")

    logger.info("=" * 80)
    logger.info("测试完成")
    logger.info("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
