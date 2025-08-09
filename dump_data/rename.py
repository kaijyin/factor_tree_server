import os
import shutil
from pathlib import Path
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def reorganize_kline_structure(base_path: str):
    """
    重新组织K线数据文件结构
    从: kline/日期/1m/symbol.parquet
    到: kline/1m/日期/symbol.parquet

    Args:
        base_path: kline数据的基础路径
    """
    kline_path = Path(base_path)

    if not kline_path.exists():
        logger.error(f"路径不存在: {base_path}")
        return

    # 统计信息
    moved_files = 0
    errors = 0

    # 遍历日期目录
    for date_dir in kline_path.iterdir():
        if not date_dir.is_dir():
            continue

        date_name = date_dir.name
        logger.info(f"处理日期目录: {date_name}")

        # 遍历时间频率目录（1m, 5m等）
        for timeframe_dir in date_dir.iterdir():
            if not timeframe_dir.is_dir():
                continue

            timeframe_name = timeframe_dir.name
            logger.info(f"  处理时间频率: {timeframe_name}")

            # 创建新的目录结构 kline/1m/日期/
            new_timeframe_path = kline_path / timeframe_name / date_name
            new_timeframe_path.mkdir(parents=True, exist_ok=True)

            # 移动所有symbol文件
            for symbol_file in timeframe_dir.iterdir():
                if symbol_file.is_file():
                    old_file_path = symbol_file
                    new_file_path = new_timeframe_path / symbol_file.name

                    try:
                        # 如果目标文件已存在，跳过
                        if new_file_path.exists():
                            logger.warning(f"    目标文件已存在，跳过: {new_file_path}")
                            continue

                        # 移动文件
                        shutil.move(str(old_file_path), str(new_file_path))
                        logger.info(f"    移动文件: {old_file_path} -> {new_file_path}")
                        moved_files += 1

                    except Exception as e:
                        logger.error(
                            f"    移动文件失败: {old_file_path} -> {new_file_path}, 错误: {e}"
                        )
                        errors += 1

        # 检查原日期目录是否为空，如果为空则删除
        try:
            # 删除空的时间频率目录
            for timeframe_dir in date_dir.iterdir():
                if timeframe_dir.is_dir() and not any(timeframe_dir.iterdir()):
                    timeframe_dir.rmdir()
                    logger.info(f"  删除空目录: {timeframe_dir}")

            # 删除空的日期目录
            if not any(date_dir.iterdir()):
                date_dir.rmdir()
                logger.info(f"删除空目录: {date_dir}")

        except Exception as e:
            logger.error(f"删除空目录失败: {e}")

    logger.info(f"重组完成! 移动文件数: {moved_files}, 错误数: {errors}")


def preview_reorganization(base_path: str, max_preview: int = 10):
    """
    预览重组操作，不实际移动文件

    Args:
        base_path: kline数据的基础路径
        max_preview: 最大预览文件数
    """
    kline_path = Path(base_path)

    if not kline_path.exists():
        logger.error(f"路径不存在: {base_path}")
        return

    logger.info("=== 预览重组操作 ===")
    preview_count = 0

    for date_dir in kline_path.iterdir():
        if not date_dir.is_dir() or preview_count >= max_preview:
            break

        date_name = date_dir.name

        for timeframe_dir in date_dir.iterdir():
            if not timeframe_dir.is_dir() or preview_count >= max_preview:
                break

            timeframe_name = timeframe_dir.name

            for symbol_file in timeframe_dir.iterdir():
                if symbol_file.is_file() and preview_count < max_preview:
                    old_path = symbol_file
                    new_path = (
                        kline_path / timeframe_name / date_name / symbol_file.name
                    )

                    logger.info(f"将移动: {old_path}")
                    logger.info(f"    到: {new_path}")
                    logger.info("")

                    preview_count += 1

                if preview_count >= max_preview:
                    break

    logger.info(f"预览了 {preview_count} 个文件的移动操作")


if __name__ == "__main__":
    # 设置你的kline数据路径
    kline_base_path = config.datadir + "/futures/kline"  # 请修改为你的实际路径

    # 先预览操作
    preview_reorganization(kline_base_path)

    # 确认后执行重组
    confirm = input("确认执行重组操作? (y/N): ")
    if confirm.lower() == "y":
        reorganize_kline_structure(kline_base_path)
    else:
        logger.info("操作已取消")
