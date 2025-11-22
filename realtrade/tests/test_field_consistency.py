"""字段计算一致性测试 - 实盘vs回测"""

import os
import sys
import logging
from datetime import datetime, timedelta
import polars as pl
import pytz
import numpy as np

# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

from realtrade.core.data_types import Trade
from realtrade.core.bucket_threshold import BucketThresholdLoader
from realtrade.modules.field_aggregator import FieldAggregator
from dump_data.simple_trades_field_pl import (
    _prepare_trades_data_for_aggregation,
    SIZE_BUCKET_LABELS,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_backtest_data(symbol: str, month: str, frequency: str = "30m"):
    """加载回测数据"""
    try:
        df_backtest, df_raw = _prepare_trades_data_for_aggregation(
            month, symbol, frequency
        )
        logger.info(f"✅ 回测数据加载成功: {len(df_backtest)} 条聚合数据")
        logger.info(f"✅ 原始交易数据: {len(df_raw)} 条")
        return df_backtest, df_raw
    except Exception as e:
        logger.error(f"❌ 回测数据加载失败: {e}")
        return None, None


def prepare_realtrade_data(df_raw: pl.DataFrame, threshold_loader, frequency: str):
    """使用实盘逻辑处理同样的原始数据"""
    aggregator = FieldAggregator(threshold_loader, frequency=frequency)

    # 按时间戳分组
    df_sorted = df_raw.sort("timestamp")

    # 转换为Trade对象列表，按period分组
    period_length_ms = 30 * 60 * 1000  # 30分钟
    trades_by_period = {}

    for row in df_sorted.iter_rows(named=True):
        # 计算period_timestamp
        ts_ms = int(row["timestamp"])
        period_ts_ms = (ts_ms // period_length_ms) * period_length_ms
        period_timestamp = datetime.fromtimestamp(period_ts_ms / 1000, tz=pytz.UTC)

        if period_timestamp not in trades_by_period:
            trades_by_period[period_timestamp] = []

        # 创建Trade对象
        trade = Trade(
            timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=pytz.UTC),
            price=float(row["price"]),
            qty=float(row["qty"]),
            amount=float(row["amount"]),
            is_buyer_maker=bool(row["is_buyer_maker"]),
        )
        trades_by_period[period_timestamp].append(trade)

    # 对每个period进行聚合
    results = []
    symbol = df_raw["symbol"][0]

    for period_timestamp in sorted(trades_by_period.keys()):
        trades = trades_by_period[period_timestamp]
        result = aggregator.aggregate_period(symbol, trades, period_timestamp)
        if result is not None:
            results.append(result)

    # 合并所有结果
    if results:
        df_realtrade = pl.concat(results)
        logger.info(f"✅ 实盘计算完成: {len(df_realtrade)} 条聚合数据")
        return df_realtrade
    else:
        logger.error("❌ 实盘计算失败: 无结果")
        return None


def compare_dataframes(df_backtest: pl.DataFrame, df_realtrade: pl.DataFrame):
    """比较两个DataFrame的差异"""
    logger.info("\n" + "=" * 80)
    logger.info("开始对比分析")
    logger.info("=" * 80)

    # 1. 检查行数
    logger.info(f"\n📊 行数对比:")
    logger.info(f"  回测: {len(df_backtest)}")
    logger.info(f"  实盘: {len(df_realtrade)}")

    if len(df_backtest) != len(df_realtrade):
        logger.warning(
            f"⚠️  行数不一致: 回测={len(df_backtest)}, 实盘={len(df_realtrade)}"
        )
        # 取最小行数进行对比
        min_len = min(len(df_backtest), len(df_realtrade))
        df_backtest = df_backtest.head(min_len)
        df_realtrade = df_realtrade.head(min_len)

    # 2. 检查列名
    backtest_cols = set(df_backtest.columns)
    realtrade_cols = set(df_realtrade.columns)

    logger.info(f"\n📋 列名对比:")
    logger.info(f"  回测: {len(backtest_cols)} 列")
    logger.info(f"  实盘: {len(realtrade_cols)} 列")

    missing_in_realtrade = backtest_cols - realtrade_cols
    extra_in_realtrade = realtrade_cols - backtest_cols

    if missing_in_realtrade:
        logger.warning(f"⚠️  实盘缺少的列: {missing_in_realtrade}")
    if extra_in_realtrade:
        logger.info(f"ℹ️  实盘额外的列: {extra_in_realtrade}")

    # 3. 对比公共列的数值
    common_cols = backtest_cols & realtrade_cols
    # 排除时间戳列
    numeric_cols = [
        col for col in common_cols if col not in ["timestamp", "symbol", "exchange"]
    ]

    logger.info(f"\n🔢 数值对比 (共{len(numeric_cols)}列):")

    discrepancies = []
    for col in sorted(numeric_cols):
        try:
            backtest_vals = df_backtest[col].to_numpy()
            realtrade_vals = df_realtrade[col].to_numpy()

            # 处理NaN和inf
            valid_mask = np.isfinite(backtest_vals) & np.isfinite(realtrade_vals)
            if not valid_mask.any():
                logger.warning(f"  ⚠️  {col}: 所有值都是NaN或inf")
                continue

            backtest_valid = backtest_vals[valid_mask]
            realtrade_valid = realtrade_vals[valid_mask]

            # 计算误差
            abs_diff = np.abs(backtest_valid - realtrade_valid)
            max_abs_diff = np.max(abs_diff)
            mean_abs_diff = np.mean(abs_diff)

            rel_diff = abs_diff / (np.abs(backtest_valid) + 1e-10)
            max_rel_diff = np.max(rel_diff)
            mean_rel_diff = np.mean(rel_diff)

            # 判断是否一致
            is_close = np.allclose(
                backtest_valid, realtrade_valid, rtol=1e-5, atol=1e-8
            )

            status = "✅" if is_close else "❌"
            logger.info(
                f"  {status} {col:30s} | max_abs_diff={max_abs_diff:12.6e} | mean_abs_diff={mean_abs_diff:12.6e} | max_rel_diff={max_rel_diff:8.4%}"
            )

            if not is_close:
                discrepancies.append(
                    {
                        "column": col,
                        "max_abs_diff": max_abs_diff,
                        "mean_abs_diff": mean_abs_diff,
                        "max_rel_diff": max_rel_diff,
                    }
                )

        except Exception as e:
            logger.error(f"  ❌ {col}: 对比失败 - {e}")

    # 4. 输出总结
    logger.info("\n" + "=" * 80)
    logger.info("对比总结")
    logger.info("=" * 80)

    if not discrepancies:
        logger.info("✅ 所有字段都一致！")
        return True
    else:
        logger.warning(f"⚠️  发现 {len(discrepancies)} 个不一致的字段:")
        for disc in discrepancies:
            logger.warning(
                f"  - {disc['column']}: max_abs_diff={disc['max_abs_diff']:.6e}, max_rel_diff={disc['max_rel_diff']:.4%}"
            )
        return False


def main():
    """主函数"""
    # 测试参数
    symbol = "BTCUSDT"
    month = "202411"
    frequency = "30m"

    logger.info("=" * 80)
    logger.info(f"字段计算一致性测试: {symbol} {month} {frequency}")
    logger.info("=" * 80)

    # 1. 加载回测数据
    df_backtest, df_raw = load_backtest_data(symbol, month, frequency)
    if df_backtest is None or df_raw is None:
        logger.error("❌ 无法加载回测数据，测试中止")
        return False

    # 2. 加载阈值文件
    threshold_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "config", "bucket_thresholds.json"
    )

    if not os.path.exists(threshold_path):
        logger.error(f"❌ 阈值文件不存在: {threshold_path}")
        logger.info("请先运行 scripts/precompute_bucket_thresholds.py 生成阈值文件")
        return False

    threshold_loader = BucketThresholdLoader(threshold_path)
    logger.info(f"✅ 阈值文件加载成功: {threshold_path}")

    # 3. 使用实盘逻辑计算
    df_realtrade = prepare_realtrade_data(df_raw, threshold_loader, frequency)
    if df_realtrade is None:
        logger.error("❌ 实盘计算失败，测试中止")
        return False

    # 4. 对比结果
    is_consistent = compare_dataframes(df_backtest, df_realtrade)

    logger.info("\n" + "=" * 80)
    if is_consistent:
        logger.info("✅ 一致性测试通过!")
    else:
        logger.warning("⚠️  一致性测试未通过，存在差异")
    logger.info("=" * 80)

    return is_consistent


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
