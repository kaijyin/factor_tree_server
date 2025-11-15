import os
import sys
import logging
import polars as pl
import numpy as np

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from simple_trades_field_pl import (
    _aggregate_to_frequency,
    FREQUENCY_MAP,
    OUTPUT_COLUMNS,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def compare_dataframes(df1: pl.DataFrame, df2: pl.DataFrame, label1: str, label2: str):
    """
    详细比较两个DataFrame的差异 (Polars版本)

    Args:
        df1: 第一个DataFrame
        df2: 第二个DataFrame
        label1: 第一个DataFrame的标签
        label2: 第二个DataFrame的标签

    Returns:
        bool: 是否完全一致
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"开始比较 {label1} 和 {label2}")
    logger.info(f"{'='*80}")

    all_same = True

    # 1. 比较形状
    logger.info(f"\n1. 形状比较:")
    logger.info(f"  {label1} shape: {df1.shape}")
    logger.info(f"  {label2} shape: {df2.shape}")
    if df1.shape != df2.shape:
        logger.error(f"  ❌ 形状不一致!")
        all_same = False
    else:
        logger.info(f"  ✓ 形状一致")

    # 2. 比较时间戳列 (假设第一列是timestamp)
    logger.info(f"\n2. 时间戳比较:")
    time_col = df1.columns[0]  # 假设第一列是时间戳

    if time_col in df2.columns:
        timestamps1 = df1[time_col].to_list()
        timestamps2 = df2[time_col].to_list()

        if timestamps1 != timestamps2:
            logger.error(f"  ❌ 时间戳不一致!")
            logger.info(f"  {label1} 时间范围: {timestamps1[0]} ~ {timestamps1[-1]}")
            logger.info(f"  {label2} 时间范围: {timestamps2[0]} ~ {timestamps2[-1]}")

            # 找出差异的索引
            set1 = set(timestamps1)
            set2 = set(timestamps2)
            diff = set1.symmetric_difference(set2)
            if len(diff) > 0:
                logger.info(f"  差异时间戳数量: {len(diff)}")
            all_same = False
        else:
            logger.info(f"  ✓ 时间戳一致")
    else:
        logger.warning(f"  ⚠ 第二个DataFrame缺少时间戳列: {time_col}")
        all_same = False

    # 3. 比较列名
    logger.info(f"\n3. 列名比较:")
    if not set(df1.columns) == set(df2.columns):
        logger.error(f"  ❌ 列名不一致!")
        logger.info(f"  {label1} 独有列: {set(df1.columns) - set(df2.columns)}")
        logger.info(f"  {label2} 独有列: {set(df2.columns) - set(df1.columns)}")
        all_same = False
    else:
        logger.info(f"  ✓ 列名一致 (共 {len(df1.columns)} 列)")

    # 4. 比较每列的数据
    logger.info(f"\n4. 数据值比较:")
    common_cols = list(set(df1.columns) & set(df2.columns))

    col_diff_count = 0
    for col in common_cols:
        # 跳过时间戳列（已经比较过了）
        if col == time_col:
            continue

        # 获取列数据
        v1 = df1[col]
        v2 = df2[col]

        # 检查NaN位置是否一致
        null_mask1 = v1.is_null()
        null_mask2 = v2.is_null()

        if not null_mask1.equals(null_mask2):
            null_diff_count = (null_mask1 != null_mask2).sum()
            logger.warning(
                f"  列 '{col}': Null位置不一致 "
                f"({null_diff_count} 个位置, {null_diff_count/len(df1)*100:.2f}%)"
            )
            col_diff_count += 1
            all_same = False
            continue

        # 对于数值列，使用近似相等比较
        if v1.dtype.is_numeric():
            # 只比较非null的值
            valid_mask = ~v1.is_null()
            valid_count = valid_mask.sum()

            if valid_count > 0:
                v1_arr = v1.filter(valid_mask).to_numpy()
                v2_arr = v2.filter(valid_mask).to_numpy()

                # 使用相对和绝对容差
                close = np.allclose(
                    v1_arr,
                    v2_arr,
                    rtol=1e-9,
                    atol=1e-12,
                    equal_nan=True,
                )

                if not close:
                    # 找出差异
                    diff = np.abs(v1_arr - v2_arr)
                    max_diff = diff.max()
                    mean_diff = diff.mean()
                    diff_count = (diff > 1e-9).sum()

                    logger.warning(
                        f"  列 '{col}': 数值差异 - "
                        f"最大差异: {max_diff:.2e}, "
                        f"平均差异: {mean_diff:.2e}, "
                        f"差异数量: {diff_count}/{valid_count} "
                        f"({diff_count/valid_count*100:.2f}%)"
                    )

                    # 显示前几个差异样本
                    diff_indices = np.where(diff > 1e-9)[0][:5]
                    if len(diff_indices) > 0:
                        logger.info(
                            f"    前几个差异样本 (行号, {label1}值, {label2}值, 差异):"
                        )
                        for idx in diff_indices:
                            logger.info(
                                f"      Row {idx}: "
                                f"{v1_arr[idx]:.10f} vs "
                                f"{v2_arr[idx]:.10f} "
                                f"(diff: {diff[idx]:.2e})"
                            )

                    col_diff_count += 1
                    all_same = False
        else:
            # 对于非数值列，直接比较
            if not v1.equals(v2):
                diff_mask = v1 != v2
                diff_count = diff_mask.sum()
                logger.warning(
                    f"  列 '{col}': 值不一致 - "
                    f"差异数量: {diff_count}/{len(df1)} "
                    f"({diff_count/len(df1)*100:.2f}%)"
                )
                col_diff_count += 1
                all_same = False

    if col_diff_count == 0:
        logger.info(f"  ✓ 所有列的数据值一致")
    else:
        logger.error(f"  ❌ {col_diff_count}/{len(common_cols)} 列存在差异")

    # 5. 总结
    logger.info(f"\n{'='*80}")
    if all_same:
        logger.info(f"✓ 结论: {label1} 和 {label2} 完全一致!")
    else:
        logger.error(f"❌ 结论: {label1} 和 {label2} 存在差异!")
    logger.info(f"{'='*80}\n")

    return all_same


def test_aggregate_to_frequency(
    month: str,
    symbol: str,
    frequency: str = "30m",
):
    """
    测试 _aggregate_to_frequency 函数的正确性

    Args:
        month: 月份 (格式: YYYYMM)
        symbol: 交易对名称
        frequency: 聚合频率

    Returns:
        bool: 测试是否通过
    """
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    logger.info(f"\n{'#'*80}")
    logger.info(f"开始测试: {symbol} - {month} - {frequency}")
    logger.info(f"{'#'*80}\n")

    # 1. 读取已存在的聚合文件
    existing_file_path = os.path.join(
        config.datadir,
        config.market,
        config.market_type,
        "trades",
        "field",
        frequency,
        month,
        f"{symbol}.parquet",
    )

    if not os.path.exists(existing_file_path):
        logger.error(f"聚合文件不存在: {existing_file_path}")
        return False

    logger.info(f"读取已存在的聚合文件: {existing_file_path}")
    df_existing = pl.read_parquet(existing_file_path)
    logger.info(
        f"已存在文件: shape={df_existing.shape}, 列数={len(df_existing.columns)}"
    )
    logger.info(f"已存在文件列: {df_existing.columns}")

    # 2. 调用 _aggregate_to_frequency 重新聚合
    logger.info(f"\n调用 _aggregate_to_frequency 重新聚合...")
    try:
        df_new = _aggregate_to_frequency(
            month=month, symbol=symbol, frequency=frequency
        )
        logger.info(f"重新聚合完成: shape={df_new.shape}, 列数={len(df_new.columns)}")
        logger.info(f"重新聚合列: {df_new.columns}")
    except Exception as e:
        logger.error(f"重新聚合失败: {e}")
        import traceback

        traceback.print_exc()
        return False

    # 3. 比较两个DataFrame
    is_same = compare_dataframes(df_existing, df_new, "已存在文件", "重新聚合结果")

    # 4. 额外的统计信息
    logger.info(f"\n统计信息对比:")
    logger.info(
        f"{'列名':<30} {'已存在(均值)':<20} {'重新聚合(均值)':<20} {'差异':<15}"
    )
    logger.info(f"{'-'*85}")

    for col in OUTPUT_COLUMNS:
        if col in df_existing.columns and col in df_new.columns:
            dtype = df_existing[col].dtype
            if dtype.is_numeric():
                mean_existing = df_existing[col].mean()
                mean_new = df_new[col].mean()

                # 处理可能的 None 值
                if mean_existing is not None and mean_new is not None:
                    diff = abs(mean_existing - mean_new)
                    logger.info(
                        f"{col:<30} {mean_existing:<20.6f} {mean_new:<20.6f} {diff:<15.2e}"
                    )
                else:
                    logger.info(f"{col:<30} {'N/A':<20} {'N/A':<20} {'N/A':<15}")

    return is_same


if __name__ == "__main__":
    # 测试单个案例
    test_aggregate_to_frequency(
        month="202501",
        symbol="DOGEUSDT",
        frequency=config.field_frequency,
    )
