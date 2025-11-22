"""生成测试数据"""

import os
import sys
import json
import logging
from datetime import datetime, timedelta
import numpy as np
import polars as pl
import pytz

# 添加项目路径
# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_synthetic_trades(
    symbol: str,
    start_time: datetime,
    num_periods: int = 48,
    trades_per_period: int = 100,
):
    """
    生成合成的交易数据

    Args:
        symbol: 交易对
        start_time: 开始时间
        num_periods: 生成的时间段数量（默认48个30分钟=24小时）
        trades_per_period: 每个时间段的交易数量

    Returns:
        pl.DataFrame: 交易数据
    """
    logger.info(
        f"生成合成交易数据: {symbol}, {num_periods}个时间段, 每段{trades_per_period}条"
    )

    all_trades = []
    base_price = 100.0

    for period_idx in range(num_periods):
        period_start = start_time + timedelta(minutes=30 * period_idx)

        # 生成该时间段的价格趋势
        trend = np.random.choice([-1, 0, 1])  # 下跌、震荡、上涨
        volatility = np.random.uniform(0.001, 0.005)  # 波动率

        for trade_idx in range(trades_per_period):
            # 时间戳（随机分布在30分钟内）
            ts = period_start + timedelta(seconds=np.random.uniform(0, 30 * 60))
            ts_ms = int(ts.timestamp() * 1000)

            # 价格（随机游走）
            price_change = trend * volatility + np.random.normal(0, volatility)
            base_price *= 1 + price_change
            price = base_price

            # 数量（对数正态分布）
            qty = np.random.lognormal(mean=0, sigma=1.5)

            # 金额
            amount = price * qty

            # 买卖方向（60%买入，40%卖出，模拟上涨趋势）
            is_buyer_maker = np.random.random() < 0.4

            all_trades.append(
                {
                    "timestamp": ts_ms,
                    "symbol": symbol,
                    "exchange": "binance",
                    "price": price,
                    "qty": qty,
                    "amount": amount,
                    "is_buyer_maker": is_buyer_maker,
                }
            )

    # 创建DataFrame并排序
    df = pl.DataFrame(all_trades).sort("timestamp")

    logger.info(f"✅ 生成了 {len(df)} 条交易数据")
    logger.info(f"   时间范围: {df['timestamp'].min()} - {df['timestamp'].max()}")
    logger.info(f"   价格范围: {df['price'].min():.2f} - {df['price'].max():.2f}")
    logger.info(f"   金额范围: {df['amount'].min():.2f} - {df['amount'].max():.2f}")

    return df


def save_test_data(
    df: pl.DataFrame, output_dir: str, symbol: str, month: str, frequency: str
):
    """保存测试数据"""
    # 创建目录
    data_dir = os.path.join(output_dir, month, symbol, frequency)
    os.makedirs(data_dir, exist_ok=True)

    # 保存原始交易数据
    raw_trades_path = os.path.join(data_dir, "raw_trades.parquet")
    df.write_parquet(raw_trades_path)
    logger.info(f"✅ 原始交易数据已保存: {raw_trades_path}")

    return raw_trades_path


def generate_bucket_thresholds(df: pl.DataFrame, symbols: list, output_path: str):
    """生成分桶阈值文件"""
    thresholds = {}

    for symbol in symbols:
        # 计算分位数
        amounts = df.filter(pl.col("symbol") == symbol)["amount"].to_numpy()

        if len(amounts) == 0:
            logger.warning(f"⚠️  {symbol} 无数据，跳过")
            continue

        q10 = np.quantile(amounts, 0.10)
        q30 = np.quantile(amounts, 0.30)
        q80 = np.quantile(amounts, 0.80)
        q95 = np.quantile(amounts, 0.95)

        thresholds[symbol] = [float(q10), float(q30), float(q80), float(q95)]

        logger.info(f"  {symbol}: {thresholds[symbol]}")

    # 保存到JSON
    with open(output_path, "w") as f:
        json.dump(thresholds, f, indent=2)

    logger.info(f"✅ 阈值文件已保存: {output_path}")


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("生成测试数据")
    logger.info("=" * 80)

    # 配置
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "dump_data_test"
    )
    config_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config")

    symbols = ["BTCUSDT", "ETHUSDT"]
    month = "202411"
    frequency = "30m"
    start_time = datetime(2024, 11, 1, 0, 0, 0, tzinfo=pytz.UTC)

    # 生成每个交易对的数据
    all_data = []
    for symbol in symbols:
        logger.info(f"\n生成 {symbol} 数据...")
        df = generate_synthetic_trades(
            symbol, start_time, num_periods=48, trades_per_period=200
        )
        all_data.append(df)

        # 保存单个交易对的数据
        save_test_data(df, output_dir, symbol, month, frequency)

    # 合并所有数据
    df_all = pl.concat(all_data)

    # 生成分桶阈值
    logger.info("\n生成分桶阈值...")
    threshold_path = os.path.join(config_dir, "bucket_thresholds_test.json")
    generate_bucket_thresholds(df_all, symbols, threshold_path)

    logger.info("\n" + "=" * 80)
    logger.info("✅ 测试数据生成完成")
    logger.info("=" * 80)
    logger.info(f"数据目录: {output_dir}")
    logger.info(f"阈值文件: {threshold_path}")
    logger.info("\n使用方法:")
    logger.info("  1. 修改测试脚本中的数据路径")
    logger.info("  2. 运行测试: pytest tests/test_field_aggregator.py -v")


if __name__ == "__main__":
    main()
