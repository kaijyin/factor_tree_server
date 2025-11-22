"""时间对齐工具"""

from datetime import datetime, timedelta


class TimeAligner:
    """时间对齐工具，用于将时间对齐到指定周期的边界"""

    @staticmethod
    def get_current_period_timestamp(
        dt: datetime, period_minutes: int = 30
    ) -> datetime:
        """
        获取当前时间所属的周期开始时间

        Args:
            dt: 当前时间
            period_minutes: 周期长度（分钟）

        Returns:
            周期开始时间
        """
        dt = dt.replace(second=0, microsecond=0)
        minute = (dt.minute // period_minutes) * period_minutes
        return dt.replace(minute=minute)

    @staticmethod
    def get_next_period_timestamp(dt: datetime, period_minutes: int = 30) -> datetime:
        """
        获取下一个周期开始时间

        Args:
            dt: 当前时间
            period_minutes: 周期长度（分钟）

        Returns:
            下一个周期开始时间
        """
        current = TimeAligner.get_current_period_timestamp(dt, period_minutes)
        return current + timedelta(minutes=period_minutes)

    @staticmethod
    def is_period_boundary(
        dt: datetime, period_minutes: int = 30, tolerance_seconds: int = 5
    ) -> bool:
        """
        判断当前时间是否为周期边界（允许一定误差）

        Args:
            dt: 当前时间
            period_minutes: 周期长度（分钟）
            tolerance_seconds: 容忍误差（秒）

        Returns:
            是否为周期边界
        """
        period_start = TimeAligner.get_current_period_timestamp(dt, period_minutes)
        diff_seconds = abs((dt - period_start).total_seconds())
        return diff_seconds <= tolerance_seconds
