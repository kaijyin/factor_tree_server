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
import polars as pl
import tempfile
import shutil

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

        # 两个版本的结果都需要设置 timestamp 为索引
        pd_result = pd_result.set_index("timestamp")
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


def test_incremental_correctness(
    month: str, symbol: str, frequency: str = "5m", tolerance: float = 1e-5
) -> bool:
    """
    测试增量计算的正确性

    测试流程：
    1. 使用 Pandas 版本生成完整结果（作为基准）
    2. 使用 Polars 版本生成一个只有部分字段的文件（模拟已有文件）
    3. 使用 Polars 版本进行增量计算，添加缺失字段
    4. 对比增量计算后的结果与 Pandas 全量计算的结果

    Returns:
        bool: 增量计算结果是否正确
    """
    print("\n" + "=" * 80)
    print("增量计算正确性测试".center(80))
    print("=" * 80)
    print(f"\n测试配置: {symbol} | {month} | {frequency}")
    print(f"基准: Pandas 全量计算")
    print(f"测试: Polars 增量计算")
    print("=" * 80)

    # 创建临时目录用于测试
    temp_dir = tempfile.mkdtemp()
    original_datadir = config.datadir
    original_market = config.market
    original_market_type = config.market_type

    try:
        # 在临时目录中创建目录结构，并链接源数据
        temp_datadir = os.path.join(temp_dir, "data")
        temp_market_dir = os.path.join(
            temp_datadir, config.market, config.market_type, "trades", "origin"
        )
        os.makedirs(temp_market_dir, exist_ok=True)

        # 链接源数据目录（如果存在）
        original_trades_dir = os.path.join(
            original_datadir,
            config.market,
            config.market_type,
            "trades",
            "origin",
            month,
        )
        if os.path.exists(original_trades_dir):
            # 创建符号链接指向原始源数据
            temp_month_dir = os.path.join(temp_market_dir, month)
            if not os.path.exists(temp_month_dir):
                os.symlink(original_trades_dir, temp_month_dir)

        # 临时修改配置，使用临时目录
        config.datadir = temp_datadir
        # 保持 market 和 market_type 不变，确保源数据路径正确

        # ===== 步骤1: 使用 Pandas 版本生成完整结果（基准）=====
        logger.info("\n【步骤1】使用 Pandas 版本生成完整结果（基准）...")
        pd_result = pd_version._aggregate_to_frequency(month, symbol, frequency)
        pd_result = pd_result.set_index("timestamp")
        logger.info(
            f"✓ Pandas 版本完成，共 {len(pd_result)} 行，{len(pd_result.columns)} 列"
        )

        # ===== 步骤2: 使用 Polars 版本生成只有部分字段的文件 =====
        logger.info(
            "\n【步骤2】使用 Polars 版本生成只有部分字段的文件（模拟已有文件）..."
        )

        # 选择部分字段（例如：只包含基础字段）
        partial_fields = (
            pl_version.BASE_FIELDS
            + pl_version.CORR_FIELDS
            + pl_version.VOLA_FIELDS
            + ["large_buy_amt", "large_sell_amt"]
        )  # 只取前5个基础字段
        logger.info(f"模拟已有文件包含字段: {partial_fields}")

        # 使用 Polars 计算这些字段
        pl_partial = pl_version._aggregate_to_frequency(
            month, symbol, frequency, fields_to_compute=set(partial_fields)
        )

        # 保存到文件（模拟已有文件）
        month_dir = os.path.join(
            config.datadir,
            config.market,
            config.market_type,
            "trades",
            "field",
            frequency,
            month,
        )
        os.makedirs(month_dir, exist_ok=True)
        output_file = os.path.join(month_dir, f"{symbol}.parquet")
        pl_partial.write_parquet(output_file, compression="zstd")
        logger.info(f"✓ 已保存部分字段文件: {output_file}")

        # ===== 步骤3: 使用 Polars 版本进行增量计算 =====
        logger.info("\n【步骤3】使用 Polars 版本进行增量计算（添加缺失字段）...")

        # 调用增量计算函数
        pl_version.aggregate_and_save_trades_field_for_month(
            month=month,
            symbol=symbol,
            frequency=frequency,
            force=False,  # 不强制重新计算，使用增量模式
        )

        # 读取增量计算后的结果
        pl_incremental_result = pl.read_parquet(output_file)
        pl_incremental_result = pl_incremental_result.to_pandas()
        pl_incremental_result = pl_incremental_result.set_index("timestamp")
        logger.info(
            f"✓ 增量计算完成，共 {len(pl_incremental_result)} 行，{len(pl_incremental_result.columns)} 列"
        )

        # ===== 步骤4: 对比结果 =====
        logger.info("\n【步骤4】对比增量计算结果与 Pandas 全量计算结果...")

        # 确保索引一致
        if not pd_result.index.equals(pl_incremental_result.index):
            logger.warning("⚠ 索引不完全一致，尝试重新对齐...")
            pl_incremental_result = pl_incremental_result.reindex(pd_result.index)

        # 比较每一列
        all_match = True
        mismatches = []
        missing_in_incremental = []
        extra_in_incremental = []

        # 检查列是否一致
        pd_cols = set(pd_result.columns)
        pl_cols = set(pl_incremental_result.columns)

        missing_in_incremental = pd_cols - pl_cols
        extra_in_incremental = pl_cols - pd_cols

        if missing_in_incremental:
            logger.error(f"❌ 增量结果缺少列: {sorted(missing_in_incremental)}")
            all_match = False

        if extra_in_incremental:
            logger.warning(f"⚠ 增量结果多出列: {sorted(extra_in_incremental)}")

        # 比较共同列的值
        common_cols = pd_cols & pl_cols
        logger.info(f"比较 {len(common_cols)} 个共同列...")

        for col in sorted(common_cols):
            if col not in pd_version.OUTPUT_COLUMNS:
                continue  # 跳过非输出列

            pd_col = pd_result[col]
            pl_col = pl_incremental_result[col]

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

        # 打印结果
        print("\n" + "=" * 80)
        if all_match and not missing_in_incremental:
            print("✓ 增量计算正确性测试通过！")
            print("  - 所有字段都存在")
            print("  - 所有字段的值与 Pandas 全量计算结果一致")
            logger.info("✓ 增量计算正确性验证通过")
        else:
            print("❌ 增量计算正确性测试失败！")
            if missing_in_incremental:
                print(f"  - 缺少字段: {sorted(missing_in_incremental)}")
            if mismatches:
                print("  - 值不匹配的字段:")
                for mismatch in mismatches:
                    print(mismatch)
            logger.error("❌ 增量计算正确性验证失败")
        print("=" * 80 + "\n")

        return all_match and not missing_in_incremental

    except Exception as e:
        logger.error(f"❌ 增量计算正确性测试失败: {e}")
        import traceback

        traceback.print_exc()
        return False

    finally:
        # 恢复原始配置
        config.datadir = original_datadir
        config.market = original_market
        config.market_type = original_market_type

        # 清理临时目录
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            logger.info(f"已清理临时目录: {temp_dir}")


def test_chunked_correctness(
    month: str,
    symbol: str,
    frequency: str = "5m",
    tolerance: float = 1e-5,
    chunk_days: int = 7,
) -> bool:
    """
    测试分块聚合 (chunked) 版本的正确性

    测试流程：
    1. 使用 Polars 普通版本生成完整结果（作为基准）
    2. 使用 Polars chunked 版本生成结果
    3. 对比两个版本的结果是否一致

    Args:
        month: 测试月份
        symbol: 测试标的
        frequency: 测试频率
        tolerance: 数值比较容差
        chunk_days: 分块天数

    Returns:
        bool: chunked 版本结果是否正确
    """
    print("\n" + "=" * 80)
    print("Chunked 版本正确性测试".center(80))
    print("=" * 80)
    print(f"\n测试配置: {symbol} | {month} | {frequency}")
    print(f"分块大小: {chunk_days} 天")
    print(f"基准: Polars 普通版本")
    print(f"测试: Polars Chunked 版本")
    print("=" * 80)

    try:
        # ===== 步骤1: 使用 Polars 普通版本生成完整结果（基准）=====
        logger.info("\n【步骤1】使用 Polars 普通版本生成完整结果（基准）...")
        import gc

        gc.collect()

        tracemalloc.start()
        start_time = time.perf_counter()

        normal_result = pl_version._aggregate_to_frequency(month, symbol, frequency)

        normal_time = time.perf_counter() - start_time
        _, normal_peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        normal_result_pd = normal_result.to_pandas()
        normal_result_pd = normal_result_pd.set_index("timestamp")
        logger.info(
            f"✓ 普通版本完成，共 {len(normal_result_pd)} 行，{len(normal_result_pd.columns)} 列"
        )
        logger.info(f"  - 执行时间: {normal_time:.3f} 秒")
        logger.info(f"  - 峰值内存: {format_bytes(normal_peak_mem)}")

        # ===== 步骤2: 使用 Polars chunked 版本生成结果 =====
        logger.info("\n【步骤2】使用 Polars Chunked 版本生成结果...")
        gc.collect()

        tracemalloc.start()
        start_time = time.perf_counter()

        chunked_result = pl_version._aggregate_to_frequency_chunked(
            month, symbol, frequency, chunk_days=chunk_days
        )

        chunked_time = time.perf_counter() - start_time
        _, chunked_peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        chunked_result_pd = chunked_result.to_pandas()
        chunked_result_pd = chunked_result_pd.set_index("timestamp")
        logger.info(
            f"✓ Chunked 版本完成，共 {len(chunked_result_pd)} 行，{len(chunked_result_pd.columns)} 列"
        )
        logger.info(f"  - 执行时间: {chunked_time:.3f} 秒")
        logger.info(f"  - 峰值内存: {format_bytes(chunked_peak_mem)}")

        # ===== 步骤3: 对比结果 =====
        logger.info("\n【步骤3】对比两个版本的结果...")

        # 确保索引一致
        if not normal_result_pd.index.equals(chunked_result_pd.index):
            logger.warning("⚠ 索引不完全一致，尝试重新对齐...")
            chunked_result_pd = chunked_result_pd.reindex(normal_result_pd.index)

        # 比较每一列
        all_match = True
        mismatches = []
        missing_in_chunked = []
        extra_in_chunked = []

        # 检查列是否一致
        normal_cols = set(normal_result_pd.columns)
        chunked_cols = set(chunked_result_pd.columns)

        missing_in_chunked = normal_cols - chunked_cols
        extra_in_chunked = chunked_cols - normal_cols

        if missing_in_chunked:
            logger.error(f"❌ Chunked 结果缺少列: {sorted(missing_in_chunked)}")
            all_match = False

        if extra_in_chunked:
            logger.warning(f"⚠ Chunked 结果多出列: {sorted(extra_in_chunked)}")

        # 比较共同列的值
        common_cols = normal_cols & chunked_cols
        logger.info(f"比较 {len(common_cols)} 个共同列...")

        for col in sorted(common_cols):
            if col not in pl_version.OUTPUT_COLUMNS:
                continue  # 跳过非输出列

            normal_col = normal_result_pd[col]
            chunked_col = chunked_result_pd[col]

            # 处理 NaN 值
            normal_notna = normal_col.notna()
            chunked_notna = chunked_col.notna()

            # 检查 NaN 位置是否一致
            if not (normal_notna == chunked_notna).all():
                nan_diff = (~(normal_notna == chunked_notna)).sum()
                mismatches.append(f"  - {col}: NaN 位置不同 ({nan_diff} 处不同)")
                all_match = False
                continue

            # 检查非 NaN 值是否接近
            mask = normal_notna & chunked_notna
            if mask.any():
                max_diff = (normal_col[mask] - chunked_col[mask]).abs().max()
                if max_diff > tolerance:
                    mismatches.append(f"  - {col}: 最大差异 {max_diff:.2e}")
                    all_match = False

        # 打印性能比较
        print("\n" + "=" * 80)
        print("性能比较".center(80))
        print("=" * 80)
        print(f"\n【执行时间】")
        print(f"  普通版本:  {normal_time:.3f} 秒")
        print(f"  Chunked:   {chunked_time:.3f} 秒")
        if chunked_time < normal_time:
            speedup = normal_time / chunked_time
            print(f"  ✓ Chunked 快 {speedup:.2f}x ({(1-1/speedup)*100:.1f}% 提升)")
        else:
            slowdown = chunked_time / normal_time
            print(f"  ⚠ Chunked 慢 {slowdown:.2f}x ({(slowdown-1)*100:.1f}% 下降)")

        print(f"\n【峰值内存】")
        print(f"  普通版本:  {format_bytes(normal_peak_mem)}")
        print(f"  Chunked:   {format_bytes(chunked_peak_mem)}")
        if chunked_peak_mem < normal_peak_mem:
            mem_save = (1 - chunked_peak_mem / normal_peak_mem) * 100
            print(f"  ✓ Chunked 节省 {mem_save:.1f}% 内存")
        else:
            mem_increase = (chunked_peak_mem / normal_peak_mem - 1) * 100
            print(f"  ⚠ Chunked 多用 {mem_increase:.1f}% 内存")

        # 打印正确性结果
        print("\n" + "=" * 80)
        if all_match and not missing_in_chunked:
            print("✓ Chunked 版本正确性测试通过！")
            print("  - 所有字段都存在")
            print("  - 所有字段的值与普通版本结果一致")
            logger.info("✓ Chunked 版本正确性验证通过")
        else:
            print("❌ Chunked 版本正确性测试失败！")
            if missing_in_chunked:
                print(f"  - 缺少字段: {sorted(missing_in_chunked)}")
            if mismatches:
                print("  - 值不匹配的字段:")
                for mismatch in mismatches:
                    print(mismatch)
            logger.error("❌ Chunked 版本正确性验证失败")
        print("=" * 80 + "\n")

        return all_match and not missing_in_chunked

    except Exception as e:
        logger.error(f"❌ Chunked 版本正确性测试失败: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    # ===== 测试配置 =====
    month = "202401"
    symbol = "DOGEUSDT"

    # 测试模式选择
    # 模式1: 单次测试 - 比较 Pandas vs Polars 在指定频率下的性能
    # 模式2: 频率对比 - 比较 Polars 在不同频率下的性能差异
    # 模式3: 增量计算正确性测试 - 验证 Polars 增量计算与 Pandas 全量计算结果一致
    # 模式4: Chunked版本测试 - 验证分块聚合版本的正确性和性能
    test_mode = "chunked_test"  # 可选: "single_test", "frequency_comparison", "incremental_test", "chunked_test"

    if test_mode == "single_test":
        # ===== 模式1: 单次 Pandas vs Polars 对比测试 =====
        frequency = "5m"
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

    elif test_mode == "incremental_test":
        # ===== 模式3: 增量计算正确性测试 =====
        frequency = "5m"
        tolerance = 1e-5

        print("\n" + "🚀" * 40)
        print("增量计算正确性测试")
        print("🚀" * 40)
        print(f"\n测试标的: {symbol}")
        print(f"测试月份: {month}")
        print(f"测试频率: {frequency}")
        print(f"容差: {tolerance}")
        print("\n测试流程:")
        print("  1. 使用 Pandas 版本生成完整结果（基准）")
        print("  2. 使用 Polars 版本生成只有部分字段的文件（模拟已有文件）")
        print("  3. 使用 Polars 版本进行增量计算，添加缺失字段")
        print("  4. 对比增量计算后的结果与 Pandas 全量计算的结果")
        print("\n" + "=" * 80)

        # 运行增量计算正确性测试
        success = test_incremental_correctness(
            month=month,
            symbol=symbol,
            frequency=frequency,
            tolerance=tolerance,
        )

        if success:
            print("\n✅ 所有测试通过！增量计算功能正确。")
        else:
            print("\n❌ 测试失败！请检查增量计算实现。")

    elif test_mode == "chunked_test":
        # ===== 模式4: Chunked 版本正确性测试 =====
        frequency = "5m"
        tolerance = 1e-5
        chunk_days = 7  # 每块处理的天数

        print("\n" + "🚀" * 40)
        print("Chunked 版本正确性测试")
        print("🚀" * 40)
        print(f"\n测试标的: {symbol}")
        print(f"测试月份: {month}")
        print(f"测试频率: {frequency}")
        print(f"分块大小: {chunk_days} 天")
        print(f"容差: {tolerance}")
        print("\n测试流程:")
        print("  1. 使用 Polars 普通版本生成完整结果（基准）")
        print("  2. 使用 Polars Chunked 版本生成结果")
        print("  3. 对比两个版本的结果是否一致")
        print("\n" + "=" * 80)

        # 运行 Chunked 版本正确性测试
        success = test_chunked_correctness(
            month=month,
            symbol=symbol,
            frequency=frequency,
            tolerance=tolerance,
            chunk_days=chunk_days,
        )

        if success:
            print("\n✅ 所有测试通过！Chunked 版本功能正确。")
        else:
            print("\n❌ 测试失败！请检查 Chunked 版本实现。")

    else:
        print(f"⚠ 未知的测试模式: {test_mode}")
        print(
            "请设置 test_mode 为 'single_test', 'frequency_comparison', 'incremental_test' 或 'chunked_test'"
        )
