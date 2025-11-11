"""
性能测试: 比较 Pandas 和 Polars 版本的 simple_trades_field 聚合性能
"""

import os
import sys
import time
import tracemalloc
import logging
from typing import Dict, Tuple
import pandas as pd

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import (
    get_month_range,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
)

# 导入两个版本
import dump_data.simple_trades_field as pd_version
import dump_data.simple_trades_field_pl as pl_version

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def format_bytes(bytes_value: float) -> str:
    """格式化字节数为人类可读格式"""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} TB"


def measure_performance(
    func, month: str, symbol: str, frequency: str, version_name: str
) -> Tuple[float, float, float]:
    """
    测量函数执行的时间和内存占用

    Returns:
        (执行时间(秒), 峰值内存(字节), 内存增长(字节))
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"开始测试 {version_name} 版本")
    logger.info(f"测试参数: symbol={symbol}, month={month}, frequency={frequency}")
    logger.info(f"{'='*60}")

    # 强制垃圾回收
    import gc

    gc.collect()

    # 开始内存跟踪
    tracemalloc.start()

    # 记录开始时间和内存
    start_time = time.perf_counter()
    start_memory = tracemalloc.get_traced_memory()[0]

    try:
        # 执行聚合函数
        result = func(month=month, symbol=symbol, frequency=frequency)

        # 记录结束时间和内存
        end_time = time.perf_counter()
        current_memory, peak_memory = tracemalloc.get_traced_memory()

        # 计算指标
        execution_time = end_time - start_time
        memory_increase = current_memory - start_memory

        logger.info(f"✓ {version_name} 执行成功")
        logger.info(f"  - 执行时间: {execution_time:.3f} 秒")
        logger.info(f"  - 内存增长: {format_bytes(memory_increase)}")
        logger.info(f"  - 峰值内存: {format_bytes(peak_memory)}")
        logger.info(f"  - 结果行数: {len(result)}")

        return execution_time, peak_memory, memory_increase

    except Exception as e:
        logger.error(f"✗ {version_name} 执行失败: {e}")
        raise
    finally:
        tracemalloc.stop()


def validate_results_match(
    month: str, symbol: str, frequency: str, tolerance: float = 1e-6
) -> bool:
    """验证两个版本的结果是否一致"""
    logger.info(f"\n{'='*60}")
    logger.info("验证结果一致性")
    logger.info(f"{'='*60}")

    try:
        # 生成两个版本的结果
        pd_result = pd_version._aggregate_to_frequency(month, symbol, frequency)
        pl_result = pl_version._aggregate_to_frequency(month, symbol, frequency)

        # 将 polars 结果转换为 pandas 以便比较
        pl_result_pd = pl_result.to_pandas()
        pl_result_pd = pl_result_pd.set_index("timestamp")

        # 确保索引一致
        if not pd_result.index.equals(pl_result_pd.index):
            logger.warning("⚠ 索引不完全一致，尝试重新对齐...")
            pl_result_pd = pl_result_pd.reindex(pd_result.index)

        # 比较每一列
        all_match = True
        mismatches = []

        for col in pd_version.OUTPUT_COLUMNS:
            if col not in pd_result.columns or col not in pl_result_pd.columns:
                logger.warning(f"⚠ 列 {col} 在某个版本中不存在")
                all_match = False
                continue

            pd_col = pd_result[col]
            pl_col = pl_result_pd[col]

            # 处理 NaN 值
            pd_notna = pd_col.notna()
            pl_notna = pl_col.notna()

            # 检查 NaN 位置是否一致
            if not (pd_notna == pl_notna).all():
                nan_diff = (~(pd_notna == pl_notna)).sum()
                mismatches.append(f"  - {col}: NaN 位置不同 ({nan_diff} 处不同)")
                all_match = False
                continue

            # 检查非 NaN 值是否接近
            mask = pd_notna & pl_notna
            if mask.any():
                max_diff = (pd_col[mask] - pl_col[mask]).abs().max()
                if max_diff > tolerance:
                    mismatches.append(f"  - {col}: 最大差异 {max_diff:.2e}")
                    all_match = False

        if all_match:
            logger.info("✓ 所有列的结果一致！")
            return True
        else:
            logger.warning("⚠ 发现以下差异:")
            for mismatch in mismatches:
                logger.warning(mismatch)
            return False

    except Exception as e:
        logger.error(f"✗ 结果验证失败: {e}")
        return False


def print_comparison_report(
    pd_metrics: Tuple[float, float, float], pl_metrics: Tuple[float, float, float]
):
    """打印性能比较报告"""
    pd_time, pd_peak_mem, pd_mem_inc = pd_metrics
    pl_time, pl_peak_mem, pl_mem_inc = pl_metrics

    print("\n" + "=" * 80)
    print("性能比较报告".center(80))
    print("=" * 80)

    print("\n【执行时间】")
    print(f"  Pandas:  {pd_time:.3f} 秒")
    print(f"  Polars:  {pl_time:.3f} 秒")
    time_speedup = pd_time / pl_time if pl_time > 0 else float("inf")
    if time_speedup > 1:
        print(f"  ✓ Polars 快 {time_speedup:.2f}x ({(1-1/time_speedup)*100:.1f}% 提升)")
    else:
        print(f"  ⚠ Polars 慢 {1/time_speedup:.2f}x ({(1-time_speedup)*100:.1f}% 下降)")

    print("\n【峰值内存】")
    print(f"  Pandas:  {format_bytes(pd_peak_mem)}")
    print(f"  Polars:  {format_bytes(pl_peak_mem)}")
    mem_ratio = pd_peak_mem / pl_peak_mem if pl_peak_mem > 0 else float("inf")
    if mem_ratio > 1:
        print(f"  ✓ Polars 节省 {(1-1/mem_ratio)*100:.1f}% 内存")
    else:
        print(f"  ⚠ Polars 多用 {(1/mem_ratio-1)*100:.1f}% 内存")

    print("\n【内存增长】")
    print(f"  Pandas:  {format_bytes(pd_mem_inc)}")
    print(f"  Polars:  {format_bytes(pl_mem_inc)}")
    mem_inc_ratio = pd_mem_inc / pl_mem_inc if pl_mem_inc > 0 else float("inf")
    if mem_inc_ratio > 1:
        print(f"  ✓ Polars 减少 {(1-1/mem_inc_ratio)*100:.1f}% 内存增长")
    else:
        print(f"  ⚠ Polars 增加 {(1/mem_inc_ratio-1)*100:.1f}% 内存增长")

    print("\n" + "=" * 80)

    # 总结
    print("\n【总结】")
    improvements = []
    regressions = []

    if time_speedup > 1.1:
        improvements.append(f"执行时间提升 {(1-1/time_speedup)*100:.1f}%")
    elif time_speedup < 0.9:
        regressions.append(f"执行时间下降 {(1-time_speedup)*100:.1f}%")

    if mem_ratio > 1.1:
        improvements.append(f"峰值内存节省 {(1-1/mem_ratio)*100:.1f}%")
    elif mem_ratio < 0.9:
        regressions.append(f"峰值内存增加 {(1/mem_ratio-1)*100:.1f}%")

    if improvements:
        print("  ✓ 改进:")
        for imp in improvements:
            print(f"    - {imp}")

    if regressions:
        print("  ⚠ 退步:")
        for reg in regressions:
            print(f"    - {reg}")

    if not improvements and not regressions:
        print("  ≈ 性能相当")

    print("=" * 80 + "\n")


def run_single_test(
    month: str, symbol: str, frequency: str = "1m", validate: bool = True
):
    """运行单个测试用例"""
    print("\n" + "=" * 80)
    print(f"测试配置: {symbol} | {month} | {frequency}".center(80))
    print("=" * 80)

    # 测试 Pandas 版本
    pd_metrics = measure_performance(
        pd_version._aggregate_to_frequency, month, symbol, frequency, "Pandas"
    )

    # 测试 Polars 版本
    pl_metrics = measure_performance(
        pl_version._aggregate_to_frequency, month, symbol, frequency, "Polars"
    )

    # 打印比较报告
    print_comparison_report(pd_metrics, pl_metrics)

    # 验证结果
    if validate:
        results_match = validate_results_match(month, symbol, frequency, tolerance=1e-5)
        if results_match:
            print("✓ 结果验证通过：两个版本的输出一致\n")
        else:
            print("⚠ 结果验证失败：两个版本的输出存在差异\n")

    return pd_metrics, pl_metrics


def run_frequency_comparison_test(
    month: str, symbol: str, frequencies: list = ["1m", "30m"], validate: bool = False
):
    """
    对比不同频率下的 Polars 聚合性能

    Args:
        month: 测试月份
        symbol: 测试标的
        frequencies: 要测试的频率列表
        validate: 是否验证结果一致性（会增加额外时间）
    """
    print("\n" + "=" * 80)
    print(f"频率对比测试: {symbol} | {month}".center(80))
    print(f"测试频率: {', '.join(frequencies)}".center(80))
    print("=" * 80)

    results = {}

    # 对每个频率进行测试
    for freq in frequencies:
        logger.info(f"\n{'>'*60}")
        logger.info(f"测试频率: {freq}")
        logger.info(f"{'>'*60}")

        # 只测试 Polars 版本
        pl_metrics = measure_performance(
            pl_version._aggregate_to_frequency, month, symbol, freq, f"Polars-{freq}"
        )

        results[freq] = {
            "time": pl_metrics[0],
            "peak_memory": pl_metrics[1],
            "memory_increase": pl_metrics[2],
        }

        # 可选：验证结果
        if validate:
            validate_results_match(month, symbol, freq, tolerance=1e-5)

    # 打印频率对比报告
    print_frequency_comparison_report(results, symbol, month)

    return results


def print_frequency_comparison_report(results: Dict, symbol: str, month: str):
    """打印不同频率下的性能对比报告"""
    print("\n" + "=" * 80)
    print(f"Polars 频率性能对比报告 - {symbol} ({month})".center(80))
    print("=" * 80)

    frequencies = sorted(results.keys())

    # 表头
    print("\n【性能指标对比】")
    print(
        f"{'频率':<10} {'执行时间':<15} {'峰值内存':<15} {'内存增长':<15} {'相对速度':<15}"
    )
    print("-" * 80)

    # 以第一个频率作为基准
    base_freq = frequencies[0]
    base_time = results[base_freq]["time"]

    for freq in frequencies:
        time_val = results[freq]["time"]
        peak_mem = results[freq]["peak_memory"]
        mem_inc = results[freq]["memory_increase"]

        # 计算相对速度
        if freq == base_freq:
            relative_speed = "1.00x (基准)"
        else:
            speedup = base_time / time_val
            relative_speed = f"{speedup:.2f}x"

        print(
            f"{freq:<10} "
            f"{time_val:<15.3f} "
            f"{format_bytes(peak_mem):<15} "
            f"{format_bytes(mem_inc):<15} "
            f"{relative_speed:<15}"
        )

    # 详细分析
    print("\n【详细分析】")

    if len(frequencies) >= 2:
        # 比较相邻频率
        for i in range(len(frequencies) - 1):
            freq1 = frequencies[i]
            freq2 = frequencies[i + 1]

            time1 = results[freq1]["time"]
            time2 = results[freq2]["time"]
            mem1 = results[freq1]["peak_memory"]
            mem2 = results[freq2]["peak_memory"]

            print(f"\n  {freq1} vs {freq2}:")

            # 时间对比
            if time2 < time1:
                speedup = time1 / time2
                print(
                    f"    ✓ {freq2} 比 {freq1} 快 {speedup:.2f}x ({(1-1/speedup)*100:.1f}% 提升)"
                )
            else:
                slowdown = time2 / time1
                print(
                    f"    ⚠ {freq2} 比 {freq1} 慢 {slowdown:.2f}x ({(slowdown-1)*100:.1f}% 下降)"
                )

            # 内存对比
            if mem2 < mem1:
                mem_save = (1 - mem2 / mem1) * 100
                print(f"    ✓ {freq2} 节省 {mem_save:.1f}% 峰值内存")
            else:
                mem_increase = (mem2 / mem1 - 1) * 100
                print(f"    ⚠ {freq2} 增加 {mem_increase:.1f}% 峰值内存")

    # 洞察
    print("\n【性能洞察】")

    # 找出最快和最慢的频率
    fastest_freq = min(frequencies, key=lambda f: results[f]["time"])
    slowest_freq = max(frequencies, key=lambda f: results[f]["time"])

    print(f"  • 最快频率: {fastest_freq} ({results[fastest_freq]['time']:.3f} 秒)")
    print(f"  • 最慢频率: {slowest_freq} ({results[slowest_freq]['time']:.3f} 秒)")

    if fastest_freq != slowest_freq:
        speed_diff = results[slowest_freq]["time"] / results[fastest_freq]["time"]
        print(f"  • 速度差异: {speed_diff:.2f}x")

    # 内存效率
    mem_efficient_freq = min(frequencies, key=lambda f: results[f]["peak_memory"])
    print(
        f"  • 最省内存: {mem_efficient_freq} ({format_bytes(results[mem_efficient_freq]['peak_memory'])})"
    )

    # 推荐
    print("\n【推荐】")
    if fastest_freq == mem_efficient_freq:
        print(f"  ✓ 推荐使用 {fastest_freq} 频率，兼具速度和内存优势")
    else:
        print(f"  • 追求速度: 使用 {fastest_freq} 频率")
        print(f"  • 追求内存: 使用 {mem_efficient_freq} 频率")

    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    # ===== 测试配置 =====
    month = "202510"
    symbol = "FILUSDT"

    # 测试模式选择
    # 模式1: 单次测试 - 比较 Pandas vs Polars 在指定频率下的性能
    # 模式2: 频率对比 - 比较 Polars 在不同频率下的性能差异
    test_mode = "frequency_comparison"  # 可选: "single_test" 或 "frequency_comparison"

    if test_mode == "single_test":
        # ===== 模式1: 单次 Pandas vs Polars 对比测试 =====
        frequency = "30m"
        validate = True

        # 历史测试结果（30m频率）:
        # 【执行时间】
        #   Pandas:  179.361 秒
        #   Polars:  14.257 秒
        #   ✓ Polars 快 12.58x (92.1% 提升)
        #
        # 【峰值内存】
        #   Pandas:  58.82 GB
        #   Polars:  31.31 MB
        #   ✓ Polars 节省 99.9% 内存
        #
        # 【内存增长】
        #   Pandas:  1.93 MB
        #   Polars:  456.33 KB
        #   ✓ Polars 减少 76.9% 内存增长

        run_single_test(
            month=month,
            symbol=symbol,
            frequency=frequency,
            validate=validate,
        )

    elif test_mode == "frequency_comparison":
        # ===== 模式2: Polars 不同频率性能对比测试 =====
        frequencies = ["1m", "5m", "15m", "30m", "1h"]  # 要测试的频率列表
        validate = False  # 频率对比时通常不需要验证结果一致性
        # 频率         执行时间            峰值内存            内存增长            相对速度
        # --------------------------------------------------------------------------------
        # 15m        6.165           10.22 MB        253.64 KB       1.00x (基准)
        # 1h         2.257           12.07 MB        214.84 KB       2.73x
        # 1m         76.161          152.16 MB       1003.32 KB      0.08x
        # 30m        3.511           9.36 MB         213.88 KB       1.76x
        # 5m         16.386          30.26 MB        300.61 KB       0.38x
        print("\n" + "🚀" * 40)
        print("Polars 频率性能对比测试")
        print("🚀" * 40)
        print(f"\n测试标的: {symbol}")
        print(f"测试月份: {month}")
        print(f"测试频率: {', '.join(frequencies)}")
        print(f"结果验证: {'开启' if validate else '关闭'}")
        print("\n" + "=" * 80)

        # 运行频率对比测试
        results = run_frequency_comparison_test(
            month=month,
            symbol=symbol,
            frequencies=frequencies,
            validate=validate,
        )
    else:
        print(f"⚠ 未知的测试模式: {test_mode}")
        print("请设置 test_mode 为 'single_test' 或 'frequency_comparison'")
