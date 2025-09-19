#!/usr/bin/env python3
"""
筛选sharpe>0的JSON文件并保存到{symbol}/useful目录下
"""

import os
import json
import shutil
import logging
from pathlib import Path

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# params = {
#     "factor_name": "volume_mean",
#     "direction": "both",
#     "factor_quantile": 0.9,
#     "factor_wrap_func": "ts_autocorr",
#     "factor_window": 60,
#     "fast_window": 180,
#     "slow_window": 720,
#     "stop_loss_pct": 0.02,
#     "take_profit_pct": 0.02,
#     "trailing_stop_pct": 1,
#     "max_hold_periods": 1000000,
#     "output_dir": "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields/volume_mean",
#     "id": "volume_mean",
# }
def filter_positive_sharpe_files(base_dir):
    """
    筛选sharpe>0的JSON文件并保存到{symbol}/useful目录下

    Args:
        base_dir: 基础目录路径
    """
    base_path = Path(base_dir)

    if not base_path.exists():
        logger.error(f"基础目录不存在: {base_dir}")
        return

    # 统计信息
    total_processed = 0
    positive_sharpe_count = 0
    symbol_stats = {}

    # 遍历所有symbol目录
    for symbol_dir in base_path.iterdir():
        if not symbol_dir.is_dir():
            continue

        symbol = symbol_dir.name
        logger.info(f"处理symbol: {symbol}")

        # 创建useful目录
        useful_dir = symbol_dir / "useful"
        if useful_dir.exists():
            shutil.rmtree(useful_dir)
        useful_dir.mkdir(exist_ok=True)

        symbol_positive_count = 0
        symbol_total_count = 0

        # 遍历该symbol目录下的所有JSON文件
        for json_file in symbol_dir.glob("*.json"):
            symbol_total_count += 1
            total_processed += 1

            try:
                # 读取JSON文件
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # 检查sharpe ratio
                sharpe_ratio = (
                    data.get("result", {}).get("metrics", {}).get("Sharpe Ratio")
                )

                if sharpe_ratio is None:
                    logger.warning(f"文件 {json_file} 中没有找到Sharpe Ratio字段")
                    continue

                # 如果sharpe > 0，复制到useful目录
                if sharpe_ratio > 0:
                    symbol_positive_count += 1
                    positive_sharpe_count += 1

                    # 复制文件
                    dest_file = useful_dir / json_file.name
                    shutil.copy2(json_file, dest_file)

                    logger.info(
                        f"复制文件: {json_file.name} (Sharpe: {sharpe_ratio:.4f})"
                    )

            except json.JSONDecodeError as e:
                logger.error(f"解析JSON文件失败: {json_file}, 错误: {e}")
            except Exception as e:
                logger.error(f"处理文件失败: {json_file}, 错误: {e}")

        symbol_stats[symbol] = {
            "total": symbol_total_count,
            "positive_sharpe": symbol_positive_count,
            "rate": (
                symbol_positive_count / symbol_total_count
                if symbol_total_count > 0
                else 0
            ),
        }

        logger.info(
            f"{symbol}: {symbol_positive_count}/{symbol_total_count} 文件有正sharpe ({symbol_positive_count/symbol_total_count*100:.1f}%)"
        )

    # 输出总结
    logger.info("=" * 50)
    logger.info("筛选结果总结:")
    logger.info(f"总共处理文件数: {total_processed}")
    logger.info(f"正sharpe文件数: {positive_sharpe_count}")
    logger.info(f"总体正sharpe比例: {positive_sharpe_count/total_processed*100:.1f}%")
    logger.info("=" * 50)

    # 按symbol输出详细统计
    logger.info("各symbol详细统计:")
    for symbol, stats in sorted(symbol_stats.items()):
        logger.info(
            f"{symbol:>10}: {stats['positive_sharpe']:>3}/{stats['total']:>3} ({stats['rate']*100:>5.1f}%)"
        )


def main():
    """主函数"""
    # 默认目录
    default_dir = (
        "/home/yinqiang/code/factor_tree_server/output/optimize_origin_dual_ema_extend"
    )

    base_dir = default_dir

    logger.info(f"开始筛选目录: {base_dir}")
    filter_positive_sharpe_files(base_dir)
    logger.info("筛选完成!")


if __name__ == "__main__":
    main()
