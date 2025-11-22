"""性能测试"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
import numpy as np
import pytz

# 添加项目路径
# 添加项目根路径到 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from realtrade.core.data_types import Trade
from realtrade.core.bucket_threshold import BucketThresholdLoader
from realtrade.modules.field_aggregator import FieldAggregator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_random_trades(num_trades: int, base_time: datetime):
    """生成随机交易数据"""
    trades = []
    base_price = 100.0

    for i in range(num_trades):
        # 随机时间戳（在30分钟内）
        ts = base_time + timedelta(seconds=np.random.uniform(0, 30 * 60))

        # 随机价格（小幅波动）
        price = base_price * (1 + np.random.normal(0, 0.001))

        # 随机数量（对数正态分布）
        qty = np.random.lognormal(mean=0, sigma=1.5)

        # 金额
        amount = price * qty

        # 随机买卖方向
        is_buyer_maker = np.random.random() < 0.5

        trades.append(
            Trade(
                timestamp=ts,
                price=price,
                qty=qty,
                amount=amount,
                is_buyer_maker=is_buyer_maker,
            )
        )

    return trades


def benchmark_aggregation(
    aggregator: FieldAggregator,
    num_trades_list: list,
    num_iterations: int = 100,
):
    """
    基准测试聚合性能

    Args:
        aggregator: 字段聚合器
        num_trades_list: 不同交易数量的列表
        num_iterations: 每个配置的迭代次数
    """
    logger.info("=" * 80)
    logger.info("字段聚合性能测试")
    logger.info("=" * 80)

    symbol = "BTCUSDT"
    base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)

    results = []

    for num_trades in num_trades_list:
        logger.info(f"\n测试配置: {num_trades} 条交易, {num_iterations} 次迭代")

        # 预生成交易数据
        trades_list = [
            generate_random_trades(num_trades, base_time) for _ in range(num_iterations)
        ]

        # 预热
        for _ in range(5):
            aggregator.aggregate_period(symbol, trades_list[0], base_time)

        # 计时
        start_time = time.time()
        for trades in trades_list:
            aggregator.aggregate_period(symbol, trades, base_time)
        elapsed_time = time.time() - start_time

        # 统计
        avg_time_ms = (elapsed_time / num_iterations) * 1000
        throughput = num_iterations / elapsed_time

        logger.info(f"  总耗时: {elapsed_time:.3f}s")
        logger.info(f"  平均耗时: {avg_time_ms:.2f}ms")
        logger.info(f"  吞吐量: {throughput:.2f} periods/s")
        logger.info(f"  单笔交易处理时间: {avg_time_ms/num_trades:.4f}ms")

        results.append(
            {
                "num_trades": num_trades,
                "avg_time_ms": avg_time_ms,
                "throughput": throughput,
                "per_trade_us": avg_time_ms * 1000 / num_trades,
            }
        )

    # 输出总结
    logger.info("\n" + "=" * 80)
    logger.info("性能总结")
    logger.info("=" * 80)
    logger.info(
        f"{'交易数量':<12} {'平均耗时(ms)':<15} {'吞吐量(p/s)':<15} {'单笔耗时(μs)':<15}"
    )
    logger.info("-" * 80)
    for r in results:
        logger.info(
            f"{r['num_trades']:<12} {r['avg_time_ms']:<15.2f} {r['throughput']:<15.2f} {r['per_trade_us']:<15.2f}"
        )
    logger.info("=" * 80)

    return results


def benchmark_memory():
    """测试内存使用"""
    import tracemalloc

    logger.info("\n" + "=" * 80)
    logger.info("内存使用测试")
    logger.info("=" * 80)

    # 启动内存追踪
    tracemalloc.start()

    # 创建阈值加载器（模拟）
    threshold_file = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "config", "bucket_thresholds.json"
    )

    if not os.path.exists(threshold_file):
        logger.warning("⚠️  阈值文件不存在，跳过内存测试")
        return

    threshold_loader = BucketThresholdLoader(threshold_file)
    aggregator = FieldAggregator(threshold_loader, frequency="30m")

    # 快照1
    snapshot1 = tracemalloc.take_snapshot()

    # 处理1000个period
    symbol = "BTCUSDT"
    base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)

    for i in range(1000):
        trades = generate_random_trades(100, base_time + timedelta(minutes=30 * i))
        aggregator.aggregate_period(
            symbol, trades, base_time + timedelta(minutes=30 * i)
        )

    # 快照2
    snapshot2 = tracemalloc.take_snapshot()

    # 对比
    top_stats = snapshot2.compare_to(snapshot1, "lineno")

    logger.info("\n内存增长 Top 10:")
    for stat in top_stats[:10]:
        logger.info(f"  {stat}")

    current, peak = tracemalloc.get_traced_memory()
    logger.info(f"\n当前内存使用: {current / 1024 / 1024:.2f} MB")
    logger.info(f"峰值内存使用: {peak / 1024 / 1024:.2f} MB")

    tracemalloc.stop()


def main():
    """主函数"""
    # 创建临时阈值文件
    import json
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        thresholds = {
            "BTCUSDT": [100.0, 5000.0, 50000.0, 500000.0],
            "ETHUSDT": [50.0, 3000.0, 30000.0, 300000.0],
        }
        json.dump(thresholds, f)
        threshold_file = f.name

    try:
        # 创建聚合器
        threshold_loader = BucketThresholdLoader(threshold_file)
        aggregator = FieldAggregator(threshold_loader, frequency="30m")

        # 运行性能测试
        num_trades_list = [10, 50, 100, 200, 500, 1000]
        benchmark_aggregation(aggregator, num_trades_list, num_iterations=100)

        # 运行内存测试
        benchmark_memory()

    finally:
        # 清理临时文件
        os.unlink(threshold_file)


if __name__ == "__main__":
    main()
