"""集成测试 - 测试完整的数据流"""

import pytest
import tempfile
import json
from datetime import datetime, timedelta
import pytz

import sys
import os

# 添加项目根路径到 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from realtrade.core.data_types import Trade
from realtrade.core.bucket_threshold import BucketThresholdLoader
from realtrade.core.normalizer import CrossSectionNormalizer
from realtrade.modules.field_aggregator import FieldAggregator


class TestIntegration:
    """集成测试类"""

    @pytest.fixture
    def setup_environment(self):
        """设置测试环境"""
        # 创建临时阈值文件
        thresholds = {
            "BTCUSDT": [100.0, 5000.0, 50000.0, 500000.0],
            "ETHUSDT": [50.0, 3000.0, 30000.0, 300000.0],
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(thresholds, f)
            threshold_path = f.name

        threshold_loader = BucketThresholdLoader(threshold_path)
        aggregator = FieldAggregator(threshold_loader, frequency="30m")
        normalizer = CrossSectionNormalizer()

        yield {
            "threshold_loader": threshold_loader,
            "aggregator": aggregator,
            "normalizer": normalizer,
            "threshold_path": threshold_path,
        }

        # 清理
        if os.path.exists(threshold_path):
            os.unlink(threshold_path)

    def test_end_to_end_single_symbol(self, setup_environment):
        """测试单个symbol的端到端流程"""
        aggregator = setup_environment["aggregator"]

        # 1. 创建交易数据
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        trades = []

        for i in range(100):
            trades.append(
                Trade(
                    timestamp=base_time + timedelta(seconds=i),
                    price=100.0 + i * 0.1,
                    qty=1.0 + i * 0.01,
                    amount=(100.0 + i * 0.1) * (1.0 + i * 0.01),
                    is_buyer_maker=(i % 2 == 0),
                )
            )

        # 2. 聚合字段
        period_start = base_time
        fields_df = aggregator.aggregate_period("BTCUSDT", trades, period_start)

        assert fields_df is not None
        assert len(fields_df) == 1
        assert "close" in fields_df.columns
        assert "volume" in fields_df.columns

    def test_end_to_end_multi_symbol(self, setup_environment):
        """测试多个symbol的端到端流程"""
        aggregator = setup_environment["aggregator"]
        normalizer = setup_environment["normalizer"]

        # 1. 为两个symbol创建交易数据
        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        period_start = base_time

        symbols = ["BTCUSDT", "ETHUSDT"]
        all_fields = []

        for symbol in symbols:
            trades = []
            base_price = 100.0 if symbol == "BTCUSDT" else 50.0

            for i in range(50):
                trades.append(
                    Trade(
                        timestamp=base_time + timedelta(seconds=i * 2),
                        price=base_price + i * 0.1,
                        qty=1.0,
                        amount=(base_price + i * 0.1) * 1.0,
                        is_buyer_maker=(i % 2 == 0),
                    )
                )

            fields_df = aggregator.aggregate_period(symbol, trades, period_start)
            if fields_df is not None:
                all_fields.append(fields_df)

        # 2. 合并所有symbol的字段
        import polars as pl
        import numpy as np

        if all_fields:
            combined_fields = pl.concat(all_fields)

            # 3. 归一化因子（使用 numpy 接口）
            factor_columns = ["close", "volume"]
            factor_matrix = (
                combined_fields.select(factor_columns).to_numpy().T
            )  # shape (n_factors, n_symbols)
            normalized_matrix = normalizer.normalize_factors(factor_matrix)

            assert normalized_matrix is not None
            assert normalized_matrix.shape == (2, 2)  # 2个因子，2个symbol

            # 归一化后的值应该在 [-1, 1] 范围内
            assert np.all(normalized_matrix >= -1.0)
            assert np.all(normalized_matrix <= 1.0)

    def test_pipeline_with_empty_trades(self, setup_environment):
        """测试空交易数据的流程"""
        aggregator = setup_environment["aggregator"]

        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        result = aggregator.aggregate_period("BTCUSDT", [], base_time)

        assert result is None

    def test_pipeline_with_single_trade(self, setup_environment):
        """测试单笔交易的完整流程"""
        aggregator = setup_environment["aggregator"]

        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        trades = [Trade(base_time, 100.0, 1.0, 100.0, False)]

        result = aggregator.aggregate_period("BTCUSDT", trades, base_time)

        assert result is not None
        assert result["open"][0] == 100.0
        assert result["close"][0] == 100.0
        assert result["high"][0] == 100.0
        assert result["low"][0] == 100.0

    def test_data_quality_checks(self, setup_environment):
        """测试数据质量检查"""
        aggregator = setup_environment["aggregator"]

        base_time = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        trades = [
            Trade(base_time, 100.0, 1.0, 100.0, False),
            Trade(base_time + timedelta(seconds=30), 101.0, 2.0, 202.0, False),
        ]

        result = aggregator.aggregate_period("BTCUSDT", trades, base_time)

        # 检查基本数据质量
        assert result["count"][0] == 2
        assert result["volume"][0] == pytest.approx(3.0)
        assert result["amount"][0] == pytest.approx(302.0)
        assert result["vwap"][0] == pytest.approx(302.0 / 3.0, rel=1e-5)

    def test_time_alignment(self, setup_environment):
        """测试时间对齐"""
        from realtrade.core.time_aligner import TimeAligner

        # 测试不同时间点都对齐到同一周期
        base = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)

        times = [
            base + timedelta(minutes=5),
            base + timedelta(minutes=15),
            base + timedelta(minutes=25),
        ]

        aligned_times = [TimeAligner.get_current_period_timestamp(t, 30) for t in times]

        # 所有时间应该对齐到 10:00:00
        assert all(t == base for t in aligned_times)

    def test_normalization_preserves_ranking(self, setup_environment):
        """测试归一化保持排名不变"""
        normalizer = setup_environment["normalizer"]

        import numpy as np

        # 创建测试数据
        factor_values = np.array([5.0, 2.0, 8.0, 1.0, 6.0])

        # 原始排名
        original_ranks = np.argsort(np.argsort(factor_values))

        # 归一化（需要 reshape 为 (1, 5) 因为是单个因子）
        factor_matrix = factor_values.reshape(1, -1)
        normalized_matrix = normalizer.normalize_factors(factor_matrix)
        normalized_values = normalized_matrix[0, :]

        # 归一化后的排名
        normalized_ranks = np.argsort(np.argsort(normalized_values))

        # 排名应该保持不变
        assert np.array_equal(original_ranks, normalized_ranks)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
