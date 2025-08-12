import pandas as pd
from datetime import datetime
import os


def get_month_range(start_month: str, end_month: str):
    """
    生成月份范围列表

    Args:
        start_month: 起始月份（格式：YYYYMM）
        end_month: 结束月份（格式：YYYYMM）

    Returns:
        list: 包含所有月份的列表
    """
    start = datetime.strptime(start_month, "%Y%m")
    end = datetime.strptime(end_month, "%Y%m")
    months = pd.date_range(start=start, end=end, freq="MS").strftime("%Y%m").tolist()
    return months


def get_previous_month(month: str) -> str:
    """
    获取给定月份的前一个月份

    Args:
        month: 当前月份（格式：YYYYMM）

    Returns:
        str: 前一个月份（格式：YYYYMM）
    """
    date = datetime.strptime(month, "%Y%m")
    previous_date = date - pd.DateOffset(months=1)
    return previous_date.strftime("%Y%m")


def path_exists(path: str) -> bool:
    """
    检查路径是否存在

    Args:
        path: 要检查的路径

    Returns:
        bool: 如果路径存在则返回True，否则返回False
    """
    return os.path.exists(path)


def create_directory(path: str):
    """
    创建目录，如果目录已存在则不做任何操作

    Args:
        path: 要创建的目录路径
    """
    os.makedirs(path, exist_ok=True)


def paths(*args) -> str:
    """
    连接多个路径组件

    Args:
        *args: 路径组件

    Returns:
        str: 连接后的完整路径
    """
    return os.path.join(*args)


if __name__ == "__main__":
    import pandas as pd

    # 月初序列
    months = (
        pd.date_range(start="2024-01-01", end="2024-12-31", freq="MS")
        .strftime("%Y%m")
        .tolist()
    )

    # 月末序列
    month_ends = pd.date_range(start="2024-01-01", end="2024-12-31", freq="M")
    print("Months:", months)
    print("Month Ends:", month_ends)
    prev_month = get_previous_month("202401")
    print("Previous Month of 202401:", prev_month)
