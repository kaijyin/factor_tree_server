import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd
import factor_tree_py as ft

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from load_data.kline_loader import get_kline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/factor_verification.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def verify_factor_data(
    day: str,
    expression: str,
    symbols: list,
    frequency: str,
    data_format: str = "parquet",
):
    """
    验证已下载的因子数据是否与重新计算的结果一致

    Args:
        day: 日期（格式：YYYYMMDD）
        expression: 因子表达式
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        frequency: 时间频率，例如 "5m"
        data_format: 文件格式，支持 "csv" 或 "parquet"

    Returns:
        bool: 数据是否一致
        dict: 包含详细比较结果的字典
    """
    # 步骤1: 查找因子ID
    mapping_file = os.path.join(
        config.datadir, "future/kline", "expression_mapping.json"
    )
    with open(mapping_file, "r", encoding="utf-8") as f:
        expression_mapping = json.load(f)

    if expression not in expression_mapping:
        logger.error(f"因子表达式 '{expression}' 不在映射文件中")
        return False, {"error": "表达式不存在于映射文件"}

    factor_idx = expression_mapping[expression]

    # 步骤2: 读取已下载的因子数据
    factor_file = os.path.join(
        config.datadir,
        "future/kline",
        day,
        frequency,
        f"factor_{factor_idx}.{data_format}",
    )

    if not os.path.exists(factor_file):
        logger.error(f"因子文件不存在: {factor_file}")
        return False, {"error": "因子文件不存在"}

    if data_format == "parquet":
        saved_factor_df = pd.read_parquet(factor_file)
    else:
        saved_factor_df = pd.read_csv(factor_file, index_col="timestamp")
        saved_factor_df.index = pd.to_datetime(saved_factor_df.index)

    # 步骤3: 重新获取K线数据并计算因子值
    data_frames = []
    for symbol in symbols:
        df = get_kline(symbol, day, day, frequency)
        if df.empty:
            logger.warning(f"无法获取K线数据: {symbol} on {day}")
            continue
        df["symbol"] = symbol
        data_frames.append(df)

    if not data_frames:
        logger.error(f"所有品种的K线数据都不可用: {day}")
        return False, {"error": "K线数据不可用"}

    # 合并K线数据
    combined_df = (
        pd.concat(data_frames).sort_values(by=["timestamp", "symbol"]).reset_index()
    )

    # 初始化因子树并重新计算因子
    stock_count = len(symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    factor_values = []
    timestamps = []

    for timestamp, group in combined_df.groupby("timestamp"):
        timestamps.append(timestamp)
        data = {
            "open": group["open"].values.astype(np.float64),
            "high": group["high"].values.astype(np.float64),
            "low": group["low"].values.astype(np.float64),
            "close": group["close"].values.astype(np.float64),
            "volume": group["volume"].values.astype(np.float64),
        }
        factor_values.append(factor_tree.update(data))

    # 创建重新计算的因子DataFrame
    recalculated_df = pd.DataFrame(
        {
            symbol.replace("/", "_").lower(): [
                factor_values[i][j] for i in range(len(factor_values))
            ]
            for j, symbol in enumerate(symbols)
        },
        index=timestamps,
    )
    recalculated_df.index.name = "timestamp"

    # 步骤4: 比较两个DataFrame
    # 确保索引格式相同
    if not isinstance(recalculated_df.index, pd.DatetimeIndex):
        recalculated_df.index = pd.to_datetime(recalculated_df.index)

    if not isinstance(saved_factor_df.index, pd.DatetimeIndex):
        saved_factor_df.index = pd.to_datetime(saved_factor_df.index)

    # 确保两个DataFrame具有相同的列
    common_columns = list(set(recalculated_df.columns) & set(saved_factor_df.columns))

    # 比较结果
    comparison_results = {}
    all_match = True
    mismatch_count = 0
    total_count = 0

    for col in common_columns:
        col_match = True
        col_mismatches = []

        # 获取两个DataFrame中共有的索引
        common_indices = saved_factor_df.index.intersection(recalculated_df.index)

        for idx in common_indices:
            saved_val = saved_factor_df.loc[idx, col]
            recalc_val = recalculated_df.loc[idx, col]

            total_count += 1

            # 特殊处理NaN值: 两者都是NaN视为一致
            if pd.isna(saved_val) and pd.isna(recalc_val):
                continue
            elif pd.isna(saved_val) or pd.isna(recalc_val):
                all_match = False
                col_match = False
                mismatch_count += 1
                col_mismatches.append(
                    f"在时间{idx}: 保存值={saved_val}, 重计算值={recalc_val}"
                )
            # 对于非NaN值，检查是否近似相等(处理浮点数精度问题)
            elif not np.isclose(
                saved_val, recalc_val, rtol=1e-10, atol=1e-10, equal_nan=True
            ):
                all_match = False
                col_match = False
                mismatch_count += 1
                col_mismatches.append(
                    f"在时间{idx}: 保存值={saved_val}, 重计算值={recalc_val}"
                )

        # 检查是否有缺失的时间戳
        missing_in_saved = set(recalculated_df.index) - set(saved_factor_df.index)
        missing_in_recalc = set(saved_factor_df.index) - set(recalculated_df.index)

        if missing_in_saved or missing_in_recalc:
            all_match = False
            col_match = False
            if missing_in_saved:
                col_mismatches.append(f"保存数据缺少{len(missing_in_saved)}个时间戳")
            if missing_in_recalc:
                col_mismatches.append(f"重计算数据缺少{len(missing_in_recalc)}个时间戳")

        comparison_results[col] = {"match": col_match, "mismatches": col_mismatches}

    result_summary = {
        "match": all_match,
        "mismatch_count": mismatch_count,
        "total_count": total_count,
        "mismatch_percentage": (
            (mismatch_count / total_count * 100) if total_count > 0 else 0
        ),
        "details": comparison_results,
    }

    logger.info(f"因子'{expression}'验证结果: {'一致✓' if all_match else '不一致✗'}")
    if not all_match:
        logger.warning(
            f"不一致比例: {result_summary['mismatch_percentage']:.2f}% ({mismatch_count}/{total_count})"
        )

    return all_match, result_summary


def verify_all_factors_for_day(
    day: str,
    symbols: list,
    frequency: str,
    data_format: str = "parquet",
    expression_filter: list = None,
):
    """
    验证一天内所有因子的数据一致性
    """
    # 读取表达式映射
    mapping_file = os.path.join(
        config.datadir, "future/kline", "expression_mapping.json"
    )
    with open(mapping_file, "r", encoding="utf-8") as f:
        expression_mapping = json.load(f)

    # 确定要验证的表达式
    if expression_filter:
        expressions_to_verify = [
            expr for expr in expression_filter if expr in expression_mapping
        ]
    else:
        expressions_to_verify = list(expression_mapping.keys())

    logger.info(f"开始验证{day}日期的{len(expressions_to_verify)}个因子数据")

    results = {}
    all_match = True
    matched_factors = 0

    for i, expression in enumerate(expressions_to_verify):
        logger.info(f"验证因子[{i+1}/{len(expressions_to_verify)}]: {expression}")
        match, details = verify_factor_data(
            day=day,
            expression=expression,
            symbols=symbols,
            frequency=frequency,
            data_format=data_format,
        )

        results[expression] = {"match": match, "details": details}

        if match:
            matched_factors += 1
        else:
            all_match = False

    logger.info(
        f"验证完成: {matched_factors}/{len(expressions_to_verify)}个因子数据一致"
    )

    return {
        "all_match": all_match,
        "matched_factors": matched_factors,
        "total_factors": len(expressions_to_verify),
        "details": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="验证因子数据一致性")
    parser.add_argument(
        "--day", type=str, required=True, help="要验证的日期 (YYYYMMDD)"
    )
    parser.add_argument(
        "--symbols", nargs="+", default=config.symbols, help="交易对列表"
    )
    parser.add_argument(
        "--frequency", type=str, default=config.frequency, help="数据频率"
    )
    parser.add_argument(
        "--format",
        type=str,
        default=config.data_format,
        choices=["parquet", "csv"],
        help="数据格式",
    )
    parser.add_argument("--expression", type=str, help="指定验证单个表达式")
    parser.add_argument("--csv-file", type=str, help="从CSV文件读取要验证的表达式列表")

    args = parser.parse_args()

    # 确定要验证的表达式
    expression_filter = None
    if args.expression:
        expression_filter = [args.expression]
    elif args.csv_file:
        df = pd.read_csv(args.csv_file)
        if "expression" in df.columns:
            expression_filter = df["expression"].dropna().tolist()

    # 执行验证
    results = verify_all_factors_for_day(
        day=args.day,
        symbols=args.symbols,
        frequency=args.frequency,
        data_format=args.format,
        expression_filter=expression_filter,
    )

    # 输出结果摘要
    print("\n========== 验证结果摘要 ==========")
    print(f"总体一致性: {'通过✓' if results['all_match'] else '失败✗'}")
    print(
        f"一致因子数: {results['matched_factors']}/{results['total_factors']} ({results['matched_factors']/results['total_factors']*100:.1f}%)"
    )

    # 输出不一致的因子
    if not results["all_match"]:
        print("\n不一致因子列表:")
        for expr, result in results["details"].items():
            if not result["match"]:
                print(f"- {expr}")
