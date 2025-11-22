"""测试时间对齐工具"""

import pytest
from datetime import datetime, timedelta
import pytz

import sys
import os

# 添加项目根路径到 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from realtrade.core.time_aligner import TimeAligner


class TestTimeAligner:
    """时间对齐工具测试类"""

    def test_align_to_30min_start(self):
        """测试对齐到30分钟开始"""
        # 10:00:00 应该对齐到 10:00:00
        dt = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        assert aligned.hour == 10
        assert aligned.minute == 0
        assert aligned.second == 0

    def test_align_to_30min_middle(self):
        """测试对齐到30分钟中间时刻"""
        # 10:15:30 应该对齐到 10:00:00
        dt = datetime(2025, 1, 20, 10, 15, 30, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        assert aligned.hour == 10
        assert aligned.minute == 0
        assert aligned.second == 0

    def test_align_to_30min_end(self):
        """测试对齐到30分钟结束前"""
        # 10:29:59 应该对齐到 10:00:00
        dt = datetime(2025, 1, 20, 10, 29, 59, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        assert aligned.hour == 10
        assert aligned.minute == 0
        assert aligned.second == 0

    def test_align_to_30min_next_period(self):
        """测试对齐到下一个30分钟周期"""
        # 10:30:00 应该对齐到 10:30:00
        dt = datetime(2025, 1, 20, 10, 30, 0, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        assert aligned.hour == 10
        assert aligned.minute == 30
        assert aligned.second == 0

    def test_get_next_period(self):
        """测试获取下一个周期时间戳"""
        dt = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)
        next_period = TimeAligner.get_next_period_timestamp(dt, period_minutes=30)

        assert next_period.hour == 10
        assert next_period.minute == 30
        assert next_period.second == 0

    def test_get_next_period_from_middle(self):
        """测试从周期中间获取下一个周期"""
        dt = datetime(2025, 1, 20, 10, 15, 30, tzinfo=pytz.UTC)
        next_period = TimeAligner.get_next_period_timestamp(dt, period_minutes=30)

        # 从 10:15:30 应该得到 10:30:00
        assert next_period.hour == 10
        assert next_period.minute == 30
        assert next_period.second == 0

    def test_hour_boundary(self):
        """测试小时边界"""
        # 10:45:00 应该对齐到 10:30:00
        dt = datetime(2025, 1, 20, 10, 45, 0, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        assert aligned.hour == 10
        assert aligned.minute == 30

        # 下一个周期应该是 11:00:00
        next_period = TimeAligner.get_next_period_timestamp(dt, period_minutes=30)
        assert next_period.hour == 11
        assert next_period.minute == 0

    def test_day_boundary(self):
        """测试日期边界"""
        # 23:45:00 应该对齐到 23:30:00
        dt = datetime(2025, 1, 20, 23, 45, 0, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        assert aligned.hour == 23
        assert aligned.minute == 30
        assert aligned.day == 20

        # 下一个周期应该是第二天 00:00:00
        next_period = TimeAligner.get_next_period_timestamp(dt, period_minutes=30)
        assert next_period.hour == 0
        assert next_period.minute == 0
        assert next_period.day == 21

    def test_different_period_lengths(self):
        """测试不同的周期长度"""
        dt = datetime(2025, 1, 20, 10, 37, 0, tzinfo=pytz.UTC)

        # 15分钟周期
        aligned_15 = TimeAligner.get_current_period_timestamp(dt, period_minutes=15)
        assert aligned_15.minute == 30  # 10:37 对齐到 10:30

        # 60分钟周期
        aligned_60 = TimeAligner.get_current_period_timestamp(dt, period_minutes=60)
        assert aligned_60.minute == 0  # 10:37 对齐到 10:00
        assert aligned_60.hour == 10

    def test_timezone_awareness(self):
        """测试时区感知"""
        dt = datetime(2025, 1, 20, 10, 15, 0, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        # 应该保持UTC时区
        assert aligned.tzinfo == pytz.UTC

    def test_millisecond_precision(self):
        """测试毫秒精度"""
        dt = datetime(2025, 1, 20, 10, 15, 30, 123456, tzinfo=pytz.UTC)
        aligned = TimeAligner.get_current_period_timestamp(dt, period_minutes=30)

        # 应该对齐到整秒
        assert aligned.microsecond == 0
        assert aligned.second == 0

    def test_consistency(self):
        """测试一致性：同一周期内的时间应该对齐到相同时间戳"""
        base = datetime(2025, 1, 20, 10, 0, 0, tzinfo=pytz.UTC)

        times = [
            base + timedelta(seconds=i) for i in range(0, 30 * 60)  # 30分钟内的每一秒
        ]

        aligned_times = [TimeAligner.get_current_period_timestamp(t, 30) for t in times]

        # 所有对齐后的时间应该相同
        assert all(t == aligned_times[0] for t in aligned_times)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
