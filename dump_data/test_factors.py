"""
测试因子计算的正确性

支持两种计算方式：
1. 截面计算方式（cs）: 所有 symbol 一起计算，类似 feature_bt_cs.py
2. 时序计算方式（ts）: 逐个 symbol 独立计算，类似 feature_bt_ts.py
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import factor_tree_py as ft

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from load_data.trades_field_loader import get_trade_field_by_month
from load_data.factor_loader import load_factor_mapping
from util.factor_helper import parse_expression

logger = logging.getLogger(__name__)


def calculate_factor_cs(
    symbols: list[str],
    expression: str,
    month: str,
    frequency: str,
) -> pd.DataFrame:
    """
    使用截面方式计算因子值（类似 feature_bt_cs.py）

    参数:
        symbols: 交易对列表，例如 ["BTCUSDT", "ETHUSDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 30)"
        month: 月份，例如 "202405"
        frequency: 时间频率，例如 "30m"

    返回:
        pd.DataFrame: 因子值，索引为时间戳，列为 symbols
    """
    logger.info(f"开始计算因子 {expression} 在 {month} 的值（截面方式）")
    logger.info(f"交易对数量: {len(symbols)}")

    # 解析因子表达式，获取所需的输入列
    parse_result = parse_expression(expression)
    if parse_result["parse_expression"] == "":
        raise ValueError(f"表达式解析失败: {parse_result['error']}")

    expression = parse_result["parse_expression"]
    input_columns = parse_result["input_columns"]
    logger.info(f"解析后的表达式: {expression}")
    logger.info(f"需要的输入列: {input_columns}")

    # 1. 加载所有 symbol 的数据
    data_frames = {}
    for symbol in symbols:
        try:
            df = get_trade_field_by_month(
                symbol=symbol,
                start_month=month,
                end_month=month,
                frequency=frequency,
                columns=input_columns,
                print_info=False,
            )
            if df.empty:
                logger.warning(f"Symbol {symbol} 的数据为空，跳过")
                continue
            data_frames[symbol] = df
        except Exception as e:
            logger.warning(f"加载 {symbol} 数据失败: {e}")
            continue

    if not data_frames:
        raise ValueError(f"没有成功加载任何交易对的数据")

    logger.info(f"成功加载 {len(data_frames)} 个交易对的数据")

    # 2. 将 data_frames 转化为每一个列单独一个 numpy 二维数组
    # 每个数组的 shape 为 (T, N)，T = 时间点数，N = symbol 数
    data = {}

    # 只保留成功加载的 symbol，但顺序与输入一致
    symbols_list = [s for s in symbols if s in data_frames]

    # 获取第一个 symbol 的时间索引作为基准
    base_index = data_frames[symbols_list[0]].index
    time_length = len(base_index)

    # 对齐所有 symbol 的数据到同一时间索引
    for symbol in symbols_list:
        df = data_frames[symbol]
        # 重新索引到基准时间，缺失值填充为 NaN
        data_frames[symbol] = df.reindex(base_index)

    for column in input_columns:
        # 以每个 symbol 的 df[column] 为一列，拼成二维数组
        # 重要：按照 symbols_list 的顺序（与输入 symbols 一致）
        col_arrays = [
            data_frames[symbol][column].values.astype(np.float64)
            for symbol in symbols_list
        ]
        # 按列堆叠，shape: (T, N)
        data[column] = np.stack(col_arrays, axis=1)

    # 3. 初始化因子树，stock_count = symbol 数量
    stock_count = len(symbols_list)
    factor_tree = ft.FactorTree(stock_count)
    factor_tree.create_tree(expression)
    logger.info(f"创建因子树成功，stock_count={stock_count}")

    # 4. 逐时刻计算因子值
    factor_values_list = []

    for t in range(time_length):
        # 提取当前时刻所有 symbol 的数据，shape: (N,) for each column
        current_data = {col: data[col][t, :] for col in input_columns}

        # 一次性计算所有 symbol 的因子值，返回 shape: (N,)
        factor_values = factor_tree.update(current_data)
        factor_values_list.append(factor_values)

    # 转换为 DataFrame
    factor_df = pd.DataFrame(
        factor_values_list,
        index=base_index,
        columns=symbols_list,
    )

    logger.info(f"因子计算完成，shape: {factor_df.shape}")
    logger.info(f"时间范围: {factor_df.index[0]} 到 {factor_df.index[-1]}")

    return factor_df


def calculate_factor_ts(
    symbols: list[str],
    expression: str,
    month: str,
    frequency: str,
) -> pd.DataFrame:
    """
    使用时序方式计算因子值（逐个 symbol 独立计算）

    参数:
        symbols: 交易对列表，例如 ["BTCUSDT", "ETHUSDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 30)"
        month: 月份，例如 "202405"
        frequency: 时间频率，例如 "30m"

    返回:
        pd.DataFrame: 因子值，索引为时间戳，列为 symbols
    """
    logger.info(f"开始计算因子 {expression} 在 {month} 的值（时序方式）")
    logger.info(f"交易对数量: {len(symbols)}")

    # 解析因子表达式，获取所需的输入列
    parse_result = parse_expression(expression)
    if parse_result["parse_expression"] == "":
        raise ValueError(f"表达式解析失败: {parse_result['error']}")

    expression = parse_result["parse_expression"]
    input_columns = parse_result["input_columns"]
    logger.info(f"解析后的表达式: {expression}")
    logger.info(f"需要的输入列: {input_columns}")

    # 1. 逐个 symbol 计算因子值
    factor_series_dict = {}
    base_index = None

    for symbol in symbols:
        try:
            # 加载单个 symbol 的数据
            df = get_trade_field_by_month(
                symbol=symbol,
                start_month=month,
                end_month=month,
                frequency=frequency,
                columns=input_columns,
                print_info=False,
            )

            if df.empty:
                logger.warning(f"Symbol {symbol} 的数据为空，跳过")
                continue

            # 设置基准时间索引（使用第一个成功加载的 symbol）
            if base_index is None:
                base_index = df.index

            # 2. 初始化因子树（stock_count=1，因为是逐个计算）
            factor_tree = ft.FactorTree(1)
            factor_tree.create_tree(expression)

            # 3. 逐时刻计算因子值
            factor_values_list = []
            time_length = len(df)

            for t in range(time_length):
                # 提取当前时刻的数据，shape: (1,) for each column
                current_data = {
                    col: np.array([df[col].iloc[t]], dtype=np.float64)
                    for col in input_columns
                }

                # 计算因子值，返回 shape: (1,)
                factor_values = factor_tree.update(current_data)
                factor_values_list.append(factor_values[0])

            # 将该 symbol 的因子值保存为 Series
            factor_series_dict[symbol] = pd.Series(
                factor_values_list, index=df.index, name=symbol
            )

            logger.info(f"✓ {symbol} 计算完成，数据点数: {len(factor_values_list)}")

        except Exception as e:
            logger.warning(f"计算 {symbol} 因子失败: {e}")
            continue

    if not factor_series_dict:
        raise ValueError(f"没有成功计算任何交易对的因子")

    logger.info(f"成功计算 {len(factor_series_dict)} 个交易对的因子")

    # 4. 将所有 symbol 的因子值合并为 DataFrame
    # 对齐到基准时间索引
    factor_df = pd.DataFrame(factor_series_dict)
    if base_index is not None:
        factor_df = factor_df.reindex(base_index)

    logger.info(f"因子计算完成，shape: {factor_df.shape}")
    logger.info(f"时间范围: {factor_df.index[0]} 到 {factor_df.index[-1]}")

    return factor_df


def test_factor_vs_saved(
    symbols: list[str],
    expression: str,
    month: str,
    frequency: str,
    factor_idx: int = None,
    tolerance: float = 1e-6,
    method: str = "cs",  # "cs" 为截面方式, "ts" 为时序方式
) -> dict:
    """
    测试计算的因子值与已保存的因子值是否一致

    参数:
        symbols: 交易对列表
        expression: 因子表达式
        month: 月份
        frequency: 频率
        factor_idx: 因子索引，如果为 None 则从 expression_mapping.json 中查找
        tolerance: 允许的误差范围
        method: 计算方式，"cs" 为截面方式（默认），"ts" 为时序方式

    返回:
        dict: 测试结果
    """
    logger.info(f"{'='*80}")
    logger.info(f"开始测试因子计算正确性")
    logger.info(f"表达式: {expression}")
    logger.info(f"月份: {month}")
    logger.info(f"频率: {frequency}")
    logger.info(f"交易对数量: {len(symbols)}")
    logger.info(f"计算方式: {method}")
    logger.info(f"{'='*80}")

    # 1. 根据指定方式计算因子（计算完整一个月的数据）
    if method == "cs":
        calculated_df = calculate_factor_cs(
            symbols=symbols,
            expression=expression,
            month=month,
            frequency=frequency,
        )
    elif method == "ts":
        calculated_df = calculate_factor_ts(
            symbols=symbols,
            expression=expression,
            month=month,
            frequency=frequency,
        )
    else:
        raise ValueError(f"不支持的计算方式: {method}，只支持 'cs' 或 'ts'")

    logger.info(
        f"完整计算结果 - 时间范围: {calculated_df.index[0]} 到 {calculated_df.index[-1]}"
    )
    logger.info(f"完整计算结果 - 数据点数: {len(calculated_df)}")

    # 1.5. 筛选最后7天的数据用于对比（避免初期缓存不足的误差）
    last_date = calculated_df.index[-1].date()
    days_7_ago = last_date - pd.Timedelta(days=7)
    mask = calculated_df.index >= pd.Timestamp(days_7_ago, tz="UTC")
    calculated_df_last_7days = calculated_df[mask]

    logger.info(
        f"筛选最后7天用于对比 - 时间范围: {calculated_df_last_7days.index[0]} 到 {calculated_df_last_7days.index[-1]}"
    )
    logger.info(f"筛选最后7天用于对比 - 数据点数: {len(calculated_df_last_7days)}")

    # 2. 如果指定了 factor_idx，则与保存的文件进行对比
    if factor_idx is None:
        # 从 expression_mapping.json 中查找
        mapping_file = os.path.join(
            config.datadir,
            config.market,
            config.market_type,
            "factors",
            "expression_mapping.json",
        )
        if os.path.exists(mapping_file):
            expression_mapping = load_factor_mapping()
            # 尝试查找精确匹配的表达式
            parse_result = parse_expression(expression)
            parsed_expr = parse_result["parse_expression"]
            factor_idx = expression_mapping.get(parsed_expr)
            if factor_idx:
                logger.info(f"从映射文件中找到因子索引: {factor_idx}")

        if factor_idx is None:
            logger.warning(
                "未指定 factor_idx 且未在映射文件中找到，跳过与保存文件的对比"
            )
            return {
                "success": True,
                "message": "因子计算完成（未进行对比）",
                "calculated_df": calculated_df,
                "calculated_df_last_7days": calculated_df_last_7days,
                "stats": {
                    "mean": calculated_df.mean().mean(),
                    "std": calculated_df.std().mean(),
                    "nan_ratio": calculated_df.isna().sum().sum() / calculated_df.size,
                },
            }

    # 3. 读取已保存的因子文件并对比
    base_dir = os.path.join(
        config.datadir, config.market, config.market_type, "factors"
    )

    comparison_results = []
    all_match = True

    for symbol in symbols:
        # 如果该 symbol 不在计算结果中（可能加载失败），跳过
        if symbol not in calculated_df_last_7days.columns:
            logger.warning(f"⚠️  {symbol} 未在计算结果中，跳过对比")
            continue

        factor_file = os.path.join(
            base_dir, frequency, month, symbol, f"factor_{factor_idx}.parquet"
        )

        if not os.path.exists(factor_file):
            logger.warning(f"未找到已保存的因子文件: {factor_file}")
            all_match = False
            continue

        # 读取已保存的因子值
        saved_df = pd.read_parquet(factor_file)
        # 筛选最后7天的数据（与计算结果保持一致）
        last_date = saved_df.index[-1].date()
        days_7_ago = last_date - pd.Timedelta(days=7)
        saved_df_last_7days = saved_df[
            saved_df.index >= pd.Timestamp(days_7_ago, tz="UTC")
        ]

        if symbol not in saved_df_last_7days.columns:
            logger.warning(f"已保存的文件中没有 {symbol} 列")
            all_match = False
            continue

        # 对比两者（只对比最后7天）
        calculated_values = calculated_df_last_7days[symbol].values
        saved_values = saved_df_last_7days[symbol].values

        # 确保长度一致
        if len(calculated_values) != len(saved_values):
            logger.error(
                f"{symbol}: 长度不一致 - "
                f"计算值长度={len(calculated_values)}, "
                f"保存值长度={len(saved_values)}"
            )
            all_match = False
            continue

        # 计算差异（考虑 NaN）
        diff = np.abs(calculated_values - saved_values)
        valid_mask = ~(np.isnan(calculated_values) | np.isnan(saved_values))

        if valid_mask.sum() == 0:
            logger.warning(f"{symbol}: 所有值都是 NaN")
            continue

        max_diff = np.max(diff[valid_mask])
        mean_diff = np.mean(diff[valid_mask])

        match = max_diff < tolerance

        comparison_results.append(
            {
                "symbol": symbol,
                "match": match,
                "max_diff": max_diff,
                "mean_diff": mean_diff,
                "valid_count": valid_mask.sum(),
            }
        )

        if not match:
            logger.error(
                f"{symbol}: 数值不匹配 - "
                f"最大差异={max_diff:.10f}, "
                f"平均差异={mean_diff:.10f}"
            )
            all_match = False
        else:
            logger.info(
                f"{symbol}: 数值匹配 ✓ - "
                f"最大差异={max_diff:.10f}, "
                f"平均差异={mean_diff:.10f}"
            )

    # 输出测试结果
    logger.info(f"{'='*80}")
    logger.info(f"对比结果总结（基于最后7天数据）:")
    if all_match:
        logger.info("✓ 所有交易对的因子值计算正确！")
    else:
        logger.error("✗ 部分交易对的因子值计算不一致！")
    logger.info(f"对比的交易对数量: {len(comparison_results)}")
    logger.info(f"{'='*80}")

    return {
        "success": all_match,
        "message": "因子计算正确" if all_match else "因子计算存在差异",
        "calculated_df": calculated_df,  # 完整一个月的数据
        "calculated_df_last_7days": calculated_df_last_7days,  # 最后7天的数据（用于对比）
        "comparison_results": comparison_results,
        "stats": {
            "mean": calculated_df.mean().mean(),
            "std": calculated_df.std().mean(),
            "nan_ratio": calculated_df.isna().sum().sum() / calculated_df.size,
        },
        "stats_last_7days": {
            "mean": calculated_df_last_7days.mean().mean(),
            "std": calculated_df_last_7days.std().mean(),
            "nan_ratio": calculated_df_last_7days.isna().sum().sum()
            / calculated_df_last_7days.size,
        },
    }


def display_factor_sample(
    factor_df: pd.DataFrame,
    num_timestamps: int = 5,
    num_symbols: int = 5,
):
    """
    显示因子值的样本数据

    参数:
        factor_df: 因子 DataFrame
        num_timestamps: 显示的时间戳数量
        num_symbols: 显示的交易对数量
    """
    logger.info(f"\n{'='*80}")
    logger.info(
        f"因子值样本数据（前 {num_timestamps} 个时间戳，前 {num_symbols} 个交易对）"
    )
    logger.info(f"{'='*80}")

    sample_df = factor_df.iloc[:num_timestamps, :num_symbols]
    logger.info(f"\n{sample_df.to_string()}")

    logger.info(f"\n{'='*80}")
    logger.info(f"因子值统计信息")
    logger.info(f"{'='*80}")
    logger.info(f"均值: {factor_df.mean().mean():.6f}")
    logger.info(f"标准差: {factor_df.std().mean():.6f}")
    logger.info(f"最小值: {factor_df.min().min():.6f}")
    logger.info(f"最大值: {factor_df.max().max():.6f}")
    logger.info(f"NaN 比例: {factor_df.isna().sum().sum() / factor_df.size:.2%}")
    logger.info(f"{'='*80}\n")


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    test_symbols = config.cs_symbols_240501_full
    test_expression = config.expression
    test_month = config.start_month
    test_frequency = config.frequency

    # 选择计算方式：
    # - "cs": 截面方式（所有 symbol 一起计算，适合截面因子）
    # - "ts": 时序方式（逐个 symbol 独立计算，适合纯时序因子）
    calc_method = "ts"  # 可以改为 "ts" 测试时序方式

    # 方式1: 只计算因子，不与保存的文件对比
    logger.info(f"测试: 计算因子值（不对比，使用 {calc_method} 方式）")

    result = test_factor_vs_saved(
        symbols=test_symbols,
        expression=test_expression,
        month=test_month,
        frequency=test_frequency,
        factor_idx=None,  # 不指定，跳过对比
        method=calc_method,  # 指定计算方式
    )

    if result["success"]:
        logger.info(f"✓ {result['message']}")
        display_factor_sample(result["calculated_df"])
    else:
        logger.error(f"✗ {result['message']}")
