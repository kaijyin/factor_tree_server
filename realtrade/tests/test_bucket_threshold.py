"""测试分桶阈值加载器"""

import pytest
import json
import tempfile
import os

import sys

# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

from realtrade.core.bucket_threshold import BucketThresholdLoader


class TestBucketThresholdLoader:
    """分桶阈值加载器测试类"""

    @pytest.fixture
    def temp_threshold_file(self):
        """创建临时阈值文件"""
        thresholds = {
            "BTCUSDT": [100.0, 5000.0, 50000.0, 500000.0],
            "ETHUSDT": [50.0, 3000.0, 30000.0, 300000.0],
            "SOLUSDT": [10.0, 500.0, 5000.0, 50000.0],
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(thresholds, f)
            temp_path = f.name

        yield temp_path

        # 清理
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    def test_load_thresholds(self, temp_threshold_file):
        """测试加载阈值"""
        loader = BucketThresholdLoader(temp_threshold_file)

        assert loader is not None
        assert len(loader.thresholds) == 3
        assert "BTCUSDT" in loader.thresholds
        assert "ETHUSDT" in loader.thresholds
        assert "SOLUSDT" in loader.thresholds

    def test_get_thresholds(self, temp_threshold_file):
        """测试获取特定symbol的阈值"""
        loader = BucketThresholdLoader(temp_threshold_file)

        btc_thresholds = loader.get_thresholds("BTCUSDT")
        assert btc_thresholds == (100.0, 5000.0, 50000.0, 500000.0)

        eth_thresholds = loader.get_thresholds("ETHUSDT")
        assert eth_thresholds == (50.0, 3000.0, 30000.0, 300000.0)

    def test_get_thresholds_missing_symbol(self, temp_threshold_file):
        """测试获取不存在的symbol"""
        loader = BucketThresholdLoader(temp_threshold_file)

        # 应该返回默认值
        result = loader.get_thresholds("NONEXISTENT")
        assert result == (100.0, 500.0, 5000.0, 50000.0)  # 默认值

    def test_file_not_found(self):
        """测试文件不存在的情况"""
        with pytest.raises(FileNotFoundError):
            BucketThresholdLoader("/nonexistent/path/to/file.json")

    def test_invalid_json(self):
        """测试无效的JSON文件"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("invalid json{{{")
            temp_path = f.name

        try:
            with pytest.raises(json.JSONDecodeError):
                BucketThresholdLoader(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_empty_file(self):
        """测试空文件"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({}, f)
            temp_path = f.name

        try:
            loader = BucketThresholdLoader(temp_path)
            assert len(loader.thresholds) == 0
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_threshold_order(self, temp_threshold_file):
        """测试阈值顺序"""
        loader = BucketThresholdLoader(temp_threshold_file)
        thresholds = loader.get_thresholds("BTCUSDT")

        # 阈值应该是升序
        for i in range(len(thresholds) - 1):
            assert thresholds[i] < thresholds[i + 1]

    def test_all_symbols(self, temp_threshold_file):
        """测试获取所有symbols"""
        loader = BucketThresholdLoader(temp_threshold_file)
        symbols = list(loader.thresholds.keys())

        assert len(symbols) == 3
        assert "BTCUSDT" in symbols
        assert "ETHUSDT" in symbols
        assert "SOLUSDT" in symbols


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
