"""
测试 trades.py (pandas) 和 trades_pl.py (polars) 的性能和结果一致性
"""

import os
import sys
import time
import logging
import pandas as pd
import polars as pl
from typing import Tuple, Dict
import tempfile
import shutil

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 导入两个版本的模块
import dump_data.trades as trades_pd
import dump_data.trades_pl as trades_pl

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def compare_dataframes(
    df_pd: pd.DataFrame, df_pl: pl.DataFrame, name: str = "DataFrame"
) -> bool:
    """
    对比 pandas DataFrame 和 polars DataFrame 是否一致

    Args:
        df_pd: pandas DataFrame
        df_pl: polars DataFrame
        name: 数据名称，用于日志

    Returns:
        bool: 是否一致
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"对比 {name}")
    logger.info(f"{'='*60}")

    # 转换 polars 为 pandas 以便对比
    df_pl_converted = df_pl.to_pandas()

    # 如果 pandas 有 timestamp 索引，将其转为列
    if df_pd.index.name == "timestamp":
        df_pd_compare = df_pd.reset_index()
    else:
        df_pd_compare = df_pd.copy()

    # 对比形状
    logger.info(f"Pandas 形状: {df_pd_compare.shape}")
    logger.info(f"Polars 形状: {df_pl_converted.shape}")

    if df_pd_compare.shape != df_pl_converted.shape:
        logger.error(f"❌ 形状不一致！")
        return False

    # 对比列名
    pd_cols = set(df_pd_compare.columns)
    pl_cols = set(df_pl_converted.columns)

    if pd_cols != pl_cols:
        logger.error(f"❌ 列名不一致！")
        logger.error(f"Pandas 独有列: {pd_cols - pl_cols}")
        logger.error(f"Polars 独有列: {pl_cols - pd_cols}")
        return False

    logger.info(f"列名: {list(df_pd_compare.columns)}")

    # 对比数据类型
    logger.info("\n数据类型对比:")
    for col in df_pd_compare.columns:
        pd_dtype = df_pd_compare[col].dtype
        pl_dtype = df_pl_converted[col].dtype
        match = (
            "✓"
            if str(pd_dtype) == str(pl_dtype) or (pd_dtype.kind == pl_dtype.kind)
            else "✗"
        )
        logger.info(f"  {col}: pandas={pd_dtype}, polars={pl_dtype} {match}")

    # 对比数据内容
    logger.info("\n数据内容对比:")

    # 排序两个 DataFrame 以确保顺序一致
    sort_col = (
        "timestamp"
        if "timestamp" in df_pd_compare.columns
        else df_pd_compare.columns[0]
    )
    df_pd_sorted = df_pd_compare.sort_values(sort_col).reset_index(drop=True)
    df_pl_sorted = df_pl_converted.sort_values(sort_col).reset_index(drop=True)

    all_match = True
    for col in df_pd_sorted.columns:
        try:
            if col in ["timestamp"]:
                # 时间列对比（考虑精度差异：ns vs ms）
                pd_ts = pd.to_datetime(df_pd_sorted[col])
                pl_ts = pd.to_datetime(df_pl_sorted[col])

                # 使用逐元素比较，允许微小的精度差异
                diff_count = (pd_ts != pl_ts).sum()

                if diff_count == 0:
                    logger.info(f"  {col}: ✓ 完全一致")
                else:
                    logger.warning(f"  {col}: ✗ 有 {diff_count} 个不同值")
                    all_match = False
            elif col in ["id"]:
                # ID 列对比
                is_equal = (
                    df_pd_sorted[col].astype(str).equals(df_pl_sorted[col].astype(str))
                )
                if is_equal:
                    logger.info(f"  {col}: ✓ 完全一致")
                else:
                    diff_count = (
                        df_pd_sorted[col].astype(str) != df_pl_sorted[col].astype(str)
                    ).sum()
                    logger.warning(f"  {col}: ✗ 有 {diff_count} 个不同值")
                    all_match = False
            elif col == "is_buyer_maker":
                # 布尔列对比
                is_equal = df_pd_sorted[col].equals(df_pl_sorted[col])
                if is_equal:
                    logger.info(f"  {col}: ✓ 完全一致")
                else:
                    diff_count = (df_pd_sorted[col] != df_pl_sorted[col]).sum()
                    logger.warning(f"  {col}: ✗ 有 {diff_count} 个不同值")
                    all_match = False
            else:
                # 数值列对比
                pd_val = df_pd_sorted[col].astype(float)
                pl_val = df_pl_sorted[col].astype(float)

                # 使用相对误差和绝对误差
                close = pd.Series(
                    [
                        abs(a - b) < 1e-6
                        or abs(a - b) / max(abs(a), abs(b), 1e-10) < 1e-6
                        for a, b in zip(pd_val, pl_val)
                    ]
                )

                if close.all():
                    logger.info(f"  {col}: ✓ 完全一致")
                else:
                    diff_count = (~close).sum()
                    max_diff = (pd_val - pl_val).abs().max()
                    logger.warning(
                        f"  {col}: ✗ 有 {diff_count} 个不同值，最大差异: {max_diff}"
                    )
                    all_match = False
        except Exception as e:
            logger.error(f"  {col}: ✗ 对比失败 - {e}")
            all_match = False

    if all_match:
        logger.info(f"\n✓ {name} 完全一致！")
    else:
        logger.warning(f"\n✗ {name} 存在差异")

    return all_match


def test_normalize_trades_dataframe():
    """测试数据标准化函数"""
    logger.info("\n" + "=" * 80)
    logger.info("测试 1: normalize_trades_dataframe - Binance 格式")
    logger.info("=" * 80)

    # 创建测试数据
    test_data = {
        "id": [1, 2, 3, 4, 5],
        "price": [50000.0, 50001.0, 50002.0, 50003.0, 50004.0],
        "qty": [0.1, 0.2, 0.15, 0.3, 0.25],
        "quote_qty": [5000.0, 10000.2, 7500.3, 15000.9, 12501.0],
        "time": [
            1704067200000,
            1704067201000,
            1704067202000,
            1704067203000,
            1704067204000,
        ],
        "is_buyer_maker": [True, False, True, False, True],
    }

    # Pandas 版本
    start_time = time.time()
    df_pd = pd.DataFrame(test_data)
    df_pd_normalized = trades_pd.normalize_trades_dataframe(df_pd.copy(), "binance")
    pd_time = time.time() - start_time

    # Polars 版本
    start_time = time.time()
    df_pl = pl.DataFrame(test_data)
    df_pl_normalized = trades_pl.normalize_trades_dataframe(df_pl.clone(), "binance")
    pl_time = time.time() - start_time

    logger.info(f"\nPandas 耗时: {pd_time:.6f} 秒")
    logger.info(f"Polars 耗时: {pl_time:.6f} 秒")
    logger.info(f"Polars 加速比: {pd_time/pl_time:.2f}x")

    # 对比结果
    is_match = compare_dataframes(
        df_pd_normalized, df_pl_normalized, "标准化数据 (Binance)"
    )

    return {
        "test_name": "normalize_trades_dataframe",
        "pd_time": pd_time,
        "pl_time": pl_time,
        "speedup": pd_time / pl_time,
        "match": is_match,
    }


def test_download_and_convert_single_month(
    test_symbol: str = "FILUSDT", test_month: str = "202401"
):
    """测试单个月份的下载和转换"""
    logger.info("\n" + "=" * 80)
    logger.info(f"测试 2: 下载并转换单月数据 - {test_symbol} {test_month}")
    logger.info("=" * 80)

    # 创建临时目录
    temp_dir_pd = tempfile.mkdtemp(prefix="trades_test_pd_")
    temp_dir_pl = tempfile.mkdtemp(prefix="trades_test_pl_")

    try:
        # Pandas 版本
        logger.info("\n执行 Pandas 版本下载...")
        start_time = time.time()
        try:
            trades_pd.download_and_convert_trades_for_month(
                base_path=temp_dir_pd,
                month=test_month,
                symbol=test_symbol,
                force_download=True,
            )
            pd_time = time.time() - start_time
            pd_success = True
        except Exception as e:
            logger.error(f"Pandas 版本失败: {e}")
            pd_time = 0
            pd_success = False

        # Polars 版本
        logger.info("\n执行 Polars 版本下载...")
        start_time = time.time()
        try:
            trades_pl.download_and_convert_trades_for_month(
                base_path=temp_dir_pl,
                month=test_month,
                symbol=test_symbol,
                force_download=True,
            )
            pl_time = time.time() - start_time
            pl_success = True
        except Exception as e:
            logger.error(f"Polars 版本失败: {e}")
            pl_time = 0
            pl_success = False

        if not (pd_success and pl_success):
            logger.warning("下载失败，跳过性能对比")
            return {
                "test_name": "download_single_month",
                "pd_time": pd_time,
                "pl_time": pl_time,
                "speedup": 0,
                "match": False,
            }

        logger.info(f"\nPandas 下载耗时: {pd_time:.2f} 秒")
        logger.info(f"Polars 下载耗时: {pl_time:.2f} 秒")
        logger.info(f"Polars 加速比: {pd_time/pl_time:.2f}x")

        # 读取并对比结果
        pd_file = os.path.join(temp_dir_pd, test_month, f"{test_symbol}.parquet")
        pl_file = os.path.join(temp_dir_pl, test_month, f"{test_symbol}.parquet")

        if os.path.exists(pd_file) and os.path.exists(pl_file):
            # 使用 pandas 读取两个文件（确保读取方式一致）
            df_pd_result = pd.read_parquet(pd_file)
            df_pl_result_as_pd = pd.read_parquet(pl_file)

            # 转换 polars DataFrame 为 polars 格式查看
            df_pl_result = pl.read_parquet(pl_file)

            logger.info(
                f"\nPandas 文件大小: {os.path.getsize(pd_file) / 1024 / 1024:.2f} MB"
            )
            logger.info(
                f"Polars 文件大小: {os.path.getsize(pl_file) / 1024 / 1024:.2f} MB"
            )

            # 记录文件结构信息
            logger.info(f"\nPandas 文件结构:")
            logger.info(f"  索引: {df_pd_result.index.name}")
            logger.info(f"  列: {list(df_pd_result.columns)}")
            logger.info(f"\nPolars 文件结构:")
            logger.info(f"  索引: {df_pl_result_as_pd.index.name}")
            logger.info(f"  列: {list(df_pl_result_as_pd.columns)}")

            is_match = compare_dataframes(
                df_pd_result, df_pl_result, f"下载数据 ({test_symbol} {test_month})"
            )
        else:
            logger.error("无法找到输出文件")
            is_match = False

        return {
            "test_name": "download_single_month",
            "pd_time": pd_time,
            "pl_time": pl_time,
            "speedup": pd_time / pl_time if pl_time > 0 else 0,
            "match": is_match,
        }

    finally:
        # 清理临时目录
        try:
            shutil.rmtree(temp_dir_pd)
            shutil.rmtree(temp_dir_pl)
            logger.info("\n临时目录已清理")
        except Exception as e:
            logger.warning(f"清理临时目录失败: {e}")


def test_data_loss_ratio():
    """测试数据丢失率计算"""
    logger.info("\n" + "=" * 80)
    logger.info("测试 3: trades_loss_ratio 函数")
    logger.info("=" * 80)

    # 创建测试数据（包含一些丢失的ID）
    test_data = {
        "id": [1, 2, 3, 5, 6, 10, 11, 12],  # 缺失 4, 7, 8, 9
        "price": [50000.0] * 8,
        "qty": [0.1] * 8,
        "quote_qty": [5000.0] * 8,
        "timestamp": pd.date_range("2024-01-01", periods=8, freq="1s"),
        "is_buyer_maker": [True, False] * 4,
    }

    from util.helper import trades_loss_ratio, trades_loss_ratio_pl

    # Pandas 版本
    df_pd = pd.DataFrame(test_data)
    start_time = time.time()
    loss_ratio_pd = trades_loss_ratio(df_pd)
    pd_time = time.time() - start_time

    # Polars 版本
    df_pl = pl.DataFrame(test_data)
    start_time = time.time()
    loss_ratio_pl = trades_loss_ratio_pl(df_pl)
    pl_time = time.time() - start_time

    logger.info(f"\nPandas loss_ratio: {loss_ratio_pd:.8f}, 耗时: {pd_time:.6f} 秒")
    logger.info(f"Polars loss_ratio: {loss_ratio_pl:.8f}, 耗时: {pl_time:.6f} 秒")

    is_match = abs(loss_ratio_pd - loss_ratio_pl) < 1e-8
    if is_match:
        logger.info("✓ 丢失率计算结果一致！")
    else:
        logger.error(
            f"✗ 丢失率计算结果不一致！差异: {abs(loss_ratio_pd - loss_ratio_pl)}"
        )

    return {
        "test_name": "trades_loss_ratio",
        "pd_time": pd_time,
        "pl_time": pl_time,
        "speedup": pd_time / pl_time if pl_time > 0 else 0,
        "match": is_match,
    }


def print_summary(results: list):
    """打印测试总结"""
    logger.info("\n" + "=" * 80)
    logger.info("测试总结")
    logger.info("=" * 80)

    logger.info(
        f"\n{'测试名称':<30} {'Pandas(秒)':<15} {'Polars(秒)':<15} {'加速比':<10} {'结果':<10}"
    )
    logger.info("-" * 80)

    for result in results:
        match_str = "✓ 一致" if result["match"] else "✗ 不一致"
        speedup_str = f"{result['speedup']:.2f}x" if result["speedup"] > 0 else "N/A"
        logger.info(
            f"{result['test_name']:<30} "
            f"{result['pd_time']:<15.6f} "
            f"{result['pl_time']:<15.6f} "
            f"{speedup_str:<10} "
            f"{match_str:<10}"
        )

    # 计算平均加速比
    speedups = [r["speedup"] for r in results if r["speedup"] > 0]
    if speedups:
        avg_speedup = sum(speedups) / len(speedups)
        logger.info(f"\n平均加速比: {avg_speedup:.2f}x")

    # 检查是否所有测试都通过
    all_match = all(r["match"] for r in results)
    if all_match:
        logger.info("\n✓ 所有测试通过！Polars 和 Pandas 版本结果一致。")
    else:
        logger.warning("\n✗ 部分测试未通过，存在结果不一致的情况。")


def main():
    """运行所有测试"""
    logger.info("=" * 80)
    logger.info("开始测试 trades.py (pandas) vs trades_pl.py (polars)")
    logger.info("=" * 80)

    results = []

    # 测试 1: 数据标准化
    try:
        result = test_normalize_trades_dataframe()
        results.append(result)
    except Exception as e:
        logger.error(f"测试 1 失败: {e}", exc_info=True)

    # 测试 2: 数据丢失率计算
    try:
        result = test_data_loss_ratio()
        results.append(result)
    except Exception as e:
        logger.error(f"测试 2 失败: {e}", exc_info=True)

    # 测试 3: 下载单月数据（可选，取决于是否有网络连接和API访问）
    # 默认不运行，因为需要下载真实数据
    run_download_test = (
        input("\n是否运行下载测试？(需要网络连接，耗时较长) [y/N]: ").lower() == "y"
    )

    if run_download_test:
        try:
            result = test_download_and_convert_single_month()
            results.append(result)
        except Exception as e:
            logger.error(f"测试 3 失败: {e}", exc_info=True)
    else:
        logger.info("\n跳过下载测试")

    # 打印总结
    print_summary(results)


if __name__ == "__main__":
    main()
