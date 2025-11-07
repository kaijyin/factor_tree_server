import os
import sys
import logging
import pandas as pd
import numpy as np

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from simple_trades_field import (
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


def compare_dataframes(df1: pd.DataFrame, df2: pd.DataFrame, label1: str, label2: str):
    """
    详细比较两个DataFrame的差异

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

    # 2. 比较索引
    logger.info(f"\n2. 索引比较:")
    if not df1.index.equals(df2.index):
        logger.error(f"  ❌ 索引不一致!")
        logger.info(f"  {label1} 索引范围: {df1.index.min()} ~ {df1.index.max()}")
        logger.info(f"  {label2} 索引范围: {df2.index.min()} ~ {df2.index.max()}")

        # 找出差异的索引
        diff_idx = df1.index.symmetric_difference(df2.index)
        if len(diff_idx) > 0:
            logger.info(f"  差异索引数量: {len(diff_idx)}")
            logger.info(f"  前10个差异索引: {diff_idx[:10].tolist()}")
        all_same = False
    else:
        logger.info(f"  ✓ 索引一致")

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
        # 处理NaN值
        v1 = df1[col]
        v2 = df2[col]

        # 计算非NaN值的差异
        mask = ~(pd.isna(v1) & pd.isna(v2))  # 两者都是NaN的位置不算差异

        # 检查NaN位置是否一致
        nan_mask1 = pd.isna(v1)
        nan_mask2 = pd.isna(v2)
        nan_diff = nan_mask1 != nan_mask2

        if nan_diff.any():
            logger.warning(
                f"  列 '{col}': NaN位置不一致 "
                f"({nan_diff.sum()} 个位置, {nan_diff.sum()/len(df1)*100:.2f}%)"
            )
            col_diff_count += 1
            all_same = False
            continue

        # 对于数值列，使用近似相等比较
        if pd.api.types.is_numeric_dtype(v1) and pd.api.types.is_numeric_dtype(v2):
            # 只比较非NaN的值
            valid_mask = ~pd.isna(v1)
            if valid_mask.any():
                # 使用相对和绝对容差
                close = np.allclose(
                    v1[valid_mask],
                    v2[valid_mask],
                    rtol=1e-9,
                    atol=1e-12,
                    equal_nan=True,
                )

                if not close:
                    # 找出差异
                    diff = np.abs(v1[valid_mask] - v2[valid_mask])
                    max_diff = diff.max()
                    mean_diff = diff.mean()
                    diff_count = (diff > 1e-9).sum()

                    logger.warning(
                        f"  列 '{col}': 数值差异 - "
                        f"最大差异: {max_diff:.2e}, "
                        f"平均差异: {mean_diff:.2e}, "
                        f"差异数量: {diff_count}/{valid_mask.sum()} "
                        f"({diff_count/valid_mask.sum()*100:.2f}%)"
                    )

                    # 显示前几个差异样本
                    diff_indices = np.where(diff > 1e-9)[0][:5]
                    if len(diff_indices) > 0:
                        logger.info(
                            f"    前几个差异样本 (索引位置, {label1}值, {label2}值, 差异):"
                        )
                        for idx in diff_indices:
                            actual_idx = v1[valid_mask].index[idx]
                            logger.info(
                                f"      {actual_idx}: "
                                f"{v1.loc[actual_idx]:.10f} vs "
                                f"{v2.loc[actual_idx]:.10f} "
                                f"(diff: {diff.iloc[idx]:.2e})"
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
    df_existing = pd.read_parquet(existing_file_path)
    logger.info(
        f"已存在文件: shape={df_existing.shape}, 列数={len(df_existing.columns)}"
    )
    logger.info(f"已存在文件列: {df_existing.columns.tolist()}")

    # 2. 调用 _aggregate_to_frequency 重新聚合
    logger.info(f"\n调用 _aggregate_to_frequency 重新聚合...")
    try:
        df_new = _aggregate_to_frequency(
            month=month, symbol=symbol, frequency=frequency
        )
        logger.info(f"重新聚合完成: shape={df_new.shape}, 列数={len(df_new.columns)}")
        logger.info(f"重新聚合列: {df_new.columns.tolist()}")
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
            if pd.api.types.is_numeric_dtype(df_existing[col]):
                mean_existing = df_existing[col].mean()
                mean_new = df_new[col].mean()
                diff = abs(mean_existing - mean_new)

                logger.info(
                    f"{col:<30} {mean_existing:<20.6f} {mean_new:<20.6f} {diff:<15.2e}"
                )

    return is_same


def test_multiple_cases():
    """测试多个案例"""
    test_cases = [
        # (month, symbol, frequency)
        ("202405", "DOGEUSDT", "30m"),
        # ("202406", "DOGEUSDT", "30m"),
    ]

    results = []
    for month, symbol, frequency in test_cases:
        logger.info(f"\n\n{'='*100}")
        logger.info(f"测试案例: {symbol} - {month} - {frequency}")
        logger.info(f"{'='*100}\n")

        try:
            result = test_aggregate_to_frequency(month, symbol, frequency)
            results.append((month, symbol, frequency, result))
        except Exception as e:
            logger.error(f"测试失败: {e}")
            import traceback

            traceback.print_exc()
            results.append((month, symbol, frequency, False))

    # 总结
    logger.info(f"\n\n{'='*100}")
    logger.info(f"测试总结")
    logger.info(f"{'='*100}")

    passed = sum(1 for _, _, _, result in results if result)
    total = len(results)

    logger.info(f"\n测试结果:")
    for month, symbol, frequency, result in results:
        status = "✓ PASS" if result else "❌ FAIL"
        logger.info(f"  {status}: {symbol} - {month} - {frequency}")

    logger.info(f"\n总计: {passed}/{total} 通过")
    logger.info(f"{'='*100}\n")


if __name__ == "__main__":
    # 测试单个案例
    test_aggregate_to_frequency(
        month="202508",
        symbol="FILUSDT",
        frequency=config.field_frequency,
    )

    # 测试多个案例（可选）
    # test_multiple_cases()
