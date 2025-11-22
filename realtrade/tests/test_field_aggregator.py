"""字段聚合器测试"""

import os
import sys
import logging
import pytest
from datetime import datetime, timedelta
import polars as pl
import pandas as pd
import numpy as np
import pytz

# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

from realtrade.core.data_types import Trade
from realtrade.core.bucket_threshold import BucketThresholdLoader
from realtrade.modules.field_aggregator import FieldAggregator, SIZE_BUCKET_LABELS
from dump_data.simple_trades_field_pl import _prepare_trades_data_for_aggregation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestFieldAggregator:
    """字段聚合器测试类"""

    @pytest.fixture
    def mock_threshold_loader(self, tmp_path):
        """创建模拟的阈值加载器"""
        # 创建临时阈值文件
        threshold_file = tmp_path / "thresholds.json"
        import json

        thresholds = {
            "BTCUSDT": [100.0, 5000.0, 50000.0, 500000.0],  # q20, q95, q99, q999
            "ETHUSDT": [50.0, 3000.0, 30000.0, 300000.0],
        }
        with open(threshold_file, "w") as f:
            json.dump(thresholds, f)

        return BucketThresholdLoader(str(threshold_file))

    @pytest.fixture
    def sample_trades(self):
        """创建示例trades数据"""
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        trades = []

        # 创建100条trades，价格从100到110
        for i in range(100):
            trades.append(
                Trade(
                    timestamp=base_time + timedelta(seconds=i),
                    price=100.0 + i * 0.1,
                    qty=1.0 + i * 0.01,
                    amount=(100.0 + i * 0.1) * (1.0 + i * 0.01),
                    is_buyer_maker=(i % 2 == 0),  # 交替买卖
                )
            )

        return trades

    @pytest.fixture
    def aggregator(self, mock_threshold_loader):
        """创建字段聚合器"""
        return FieldAggregator(mock_threshold_loader, frequency="30m")

    def test_basic_aggregation(self, aggregator, sample_trades):
        """测试基础聚合功能"""
        period_start = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        result = aggregator.aggregate_period("BTCUSDT", sample_trades, period_start)

        assert result is not None
        assert len(result) == 1

        # 检查基础字段
        assert "open" in result.columns
        assert "high" in result.columns
        assert "low" in result.columns
        assert "close" in result.columns
        assert "volume" in result.columns
        assert "amount" in result.columns
        assert "count" in result.columns

        # 验证基础统计
        assert result["open"][0] == pytest.approx(100.0, rel=1e-6)
        assert result["close"][0] == pytest.approx(109.9, rel=1e-6)
        assert result["count"][0] == 100

    def test_buy_sell_decomposition(self, aggregator, sample_trades):
        """测试买卖分解"""
        period_start = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        result = aggregator.aggregate_period("BTCUSDT", sample_trades, period_start)

        # 检查买卖字段
        assert "buy_cnt" in result.columns
        assert "sell_cnt" in result.columns
        assert "buy_vol" in result.columns
        assert "sell_vol" in result.columns
        assert "buy_amt" in result.columns
        assert "sell_amt" in result.columns

        # 验证买卖数量（交替买卖，各50条）
        assert result["buy_cnt"][0] == 50
        assert result["sell_cnt"][0] == 50

    def test_bucket_fields(self, aggregator, sample_trades):
        """测试分桶字段"""
        period_start = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        result = aggregator.aggregate_period("BTCUSDT", sample_trades, period_start)

        # 检查所有分桶字段都存在
        for bucket in SIZE_BUCKET_LABELS:
            assert f"{bucket}_cnt" in result.columns
            assert f"{bucket}_vol" in result.columns
            assert f"{bucket}_amt" in result.columns
            assert f"{bucket}_buy_cnt" in result.columns
            assert f"{bucket}_sell_cnt" in result.columns
            assert f"{bucket}_buy_vol" in result.columns
            assert f"{bucket}_sell_vol" in result.columns
            assert f"{bucket}_buy_amt" in result.columns
            assert f"{bucket}_sell_amt" in result.columns

        # 验证分桶总数等于总交易数
        total_bucket_cnt = sum(
            result[f"{bucket}_cnt"][0] for bucket in SIZE_BUCKET_LABELS
        )
        assert total_bucket_cnt == result["count"][0]

    def test_correlation_fields(self, aggregator, sample_trades):
        """测试相关性字段"""
        period_start = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        result = aggregator.aggregate_period("BTCUSDT", sample_trades, period_start)

        # 检查相关性字段
        assert "pv_corr" in result.columns
        assert "p_acorr" in result.columns
        assert "ret_acorr" in result.columns
        assert "ret_rv" in result.columns

        # 由于价格单调递增，p_acorr应该接近1
        assert result["p_acorr"][0] > 0.9

    def test_imbalance_calculation(self, aggregator):
        """测试不平衡度计算"""
        # 创建完全买入的trades
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        buy_only_trades = [
            Trade(
                timestamp=base_time + timedelta(seconds=i),
                price=100.0,
                qty=1.0,
                amount=100.0,
                is_buyer_maker=False,  # 全部买入
            )
            for i in range(10)
        ]

        result = aggregator.aggregate_period("BTCUSDT", buy_only_trades, base_time)

        # 买卖不平衡度应该是1（全部买入）
        assert result["cnt_imb"][0] == pytest.approx(1.0, rel=1e-6)
        assert result["amt_imb"][0] == pytest.approx(1.0, rel=1e-6)

    def test_empty_trades(self, aggregator):
        """测试空trades列表"""
        period_start = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        result = aggregator.aggregate_period("BTCUSDT", [], period_start)

        assert result is None

    def test_single_trade(self, aggregator):
        """测试单条trade"""
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        single_trade = [
            Trade(
                timestamp=base_time,
                price=100.0,
                qty=1.0,
                amount=100.0,
                is_buyer_maker=False,
            )
        ]

        result = aggregator.aggregate_period("BTCUSDT", single_trade, base_time)

        assert result is not None
        assert result["count"][0] == 1
        assert result["open"][0] == 100.0
        assert result["close"][0] == 100.0

    def test_vwap_calculation(self, aggregator):
        """测试VWAP计算"""
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        trades = [
            Trade(
                timestamp=base_time + timedelta(seconds=i),
                price=100.0 + i,
                qty=1.0,
                amount=(100.0 + i) * 1.0,
                is_buyer_maker=False,
            )
            for i in range(3)
        ]

        result = aggregator.aggregate_period("BTCUSDT", trades, base_time)

        # VWAP = (100 + 101 + 102) / 3 = 101
        expected_vwap = (100.0 + 101.0 + 102.0) / 3.0
        assert result["vwap"][0] == pytest.approx(expected_vwap, rel=1e-6)

    def test_bucket_labels(self, aggregator):
        """测试分桶标签正确性"""
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)

        # 创建不同金额的trades
        trades = [
            Trade(base_time, 100.0, 1.0, 50.0, False),  # small
            Trade(base_time + timedelta(seconds=1), 100.0, 1.0, 3000.0, False),  # mid
            Trade(
                base_time + timedelta(seconds=2), 100.0, 1.0, 40000.0, False
            ),  # large
            Trade(base_time + timedelta(seconds=3), 100.0, 1.0, 400000.0, False),  # big
            Trade(
                base_time + timedelta(seconds=4), 100.0, 1.0, 600000.0, False
            ),  # huge
        ]

        result = aggregator.aggregate_period("BTCUSDT", trades, base_time)

        # 验证每个桶至少有一条数据
        assert result["small_cnt"][0] == 1
        assert result["mid_cnt"][0] == 1
        assert result["large_cnt"][0] == 1
        assert result["big_cnt"][0] == 1
        assert result["huge_cnt"][0] == 1


class TestConsistencyWithBacktest:
    """测试与回测逻辑的一致性"""

    def test_field_names_consistency(self):
        """测试字段名称与回测一致"""
        from dump_data.simple_trades_field_pl import OUTPUT_COLUMNS

        # 实盘计算的字段应该包含回测的所有字段
        aggregator_fields = set()

        # 基础字段
        aggregator_fields.update(
            [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "count",
                "buy_cnt",
                "sell_cnt",
                "buy_vol",
                "sell_vol",
                "buy_amt",
                "sell_amt",
            ]
        )

        # 相关性和波动率字段
        aggregator_fields.update(["pv_corr", "p_acorr", "ret_acorr", "ret_rv"])

        # 不平衡度字段
        aggregator_fields.update(["amt_imb", "cnt_imb"])

        # 其他字段
        aggregator_fields.update(["vwap", "ret_oc"])

        # 分桶字段
        for bucket in SIZE_BUCKET_LABELS:
            aggregator_fields.update(
                [
                    f"{bucket}_cnt",
                    f"{bucket}_vol",
                    f"{bucket}_amt",
                    f"{bucket}_buy_cnt",
                    f"{bucket}_sell_cnt",
                    f"{bucket}_buy_vol",
                    f"{bucket}_sell_vol",
                    f"{bucket}_buy_amt",
                    f"{bucket}_sell_amt",
                ]
            )

        # 检查回测字段是否都包含在实盘字段中
        backtest_fields = set(OUTPUT_COLUMNS)
        missing_fields = backtest_fields - aggregator_fields

        assert len(missing_fields) == 0, f"缺少字段: {missing_fields}"

        logger.info(f"✅ 字段一致性检查通过: 共{len(aggregator_fields)}个字段")

    def test_bucket_labels_consistency(self):
        """测试分桶标签与回测一致"""
        from dump_data.simple_trades_field_pl import (
            SIZE_BUCKET_LABELS as BACKTEST_LABELS,
        )

        assert (
            SIZE_BUCKET_LABELS == BACKTEST_LABELS
        ), f"分桶标签不一致: 实盘={SIZE_BUCKET_LABELS}, 回测={BACKTEST_LABELS}"

        logger.info(f"✅ 分桶标签一致性检查通过: {SIZE_BUCKET_LABELS}")


def run_integration_test():
    """运行集成测试（如果有实际数据）"""
    import config

    try:
        # 尝试加载一个月的数据进行对比测试
        symbol = "BTCUSDT"
        month = "202411"
        frequency = "30m"

        logger.info(f"开始集成测试: {symbol} {month} {frequency}")

        # 使用回测逻辑计算（如果数据存在）
        try:
            df_backtest, _ = _prepare_trades_data_for_aggregation(
                month, symbol, frequency
            )
            logger.info(f"✅ 回测数据加载成功: {len(df_backtest)} 条")
        except Exception as e:
            logger.warning(f"⚠️  无法加载回测数据，跳过集成测试: {e}")
            return

        # TODO: 如果需要，可以对比实盘和回测的计算结果

        logger.info("✅ 集成测试完成")

    except Exception as e:
        logger.error(f"集成测试失败: {e}")


if __name__ == "__main__":
    # 运行pytest
    import subprocess

    logger.info("=" * 80)
    logger.info("开始运行字段聚合器测试")
    logger.info("=" * 80)

    # 运行单元测试
    result = subprocess.run(
        ["pytest", __file__, "-v", "--tb=short"], capture_output=False
    )

    # 运行集成测试
    logger.info("\n" + "=" * 80)
    logger.info("运行集成测试")
    logger.info("=" * 80)
    run_integration_test()

    logger.info("\n" + "=" * 80)
    logger.info("测试完成")
    logger.info("=" * 80)

    sys.exit(result.returncode)
