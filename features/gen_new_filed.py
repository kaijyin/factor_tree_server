#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
将CSV文件中的sharpe列全部设置为0
"""

import pandas as pd
import argparse
import os
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def set_sharpe_to_zero(file_path, backup=True):
    """
    将CSV文件中的sharpe列设置为0

    Args:
        file_path: 输入CSV文件路径
        backup: 是否创建备份文件

    Returns:
        bool: 操作是否成功
    """
    if not os.path.exists(file_path):
        logger.error(f"文件不存在: {file_path}")
        return False

    try:
        # 读取CSV文件
        logger.info(f"读取CSV文件: {file_path}")
        df = pd.read_csv(file_path)

        # 检查是否存在sharpe列
        if "sharpe" not in df.columns:
            logger.error(f"文件 {file_path} 中不存在sharpe列")
            return False

        # 如果需要备份，创建备份
        if backup:
            backup_file = f"{file_path}.bak"
            df.to_csv(backup_file, index=False)
            logger.info(f"已创建备份: {backup_file}")

        # 记录sharpe值的数量
        non_zero_count = (df["sharpe"] != 0).sum()

        # 将sharpe列设置为0
        df["sharpe"] = 0.0

        # 保存修改后的文件
        df.to_csv(file_path, index=False)
        logger.info(f"已将 {non_zero_count} 个sharpe值设置为0")
        return True

    except Exception as e:
        logger.error(f"处理文件 {file_path} 时出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="将CSV文件中的sharpe列设置为0")
    parser.add_argument("files", nargs="+", help="要处理的CSV文件路径")
    parser.add_argument("--no-backup", action="store_true", help="不创建备份文件")

    args = parser.parse_args()

    for file_path in args.files:
        success = set_sharpe_to_zero(file_path, not args.no_backup)
        status = "成功" if success else "失败"
        print(f"处理文件 {file_path}: {status}")


if __name__ == "__main__":
    main()
