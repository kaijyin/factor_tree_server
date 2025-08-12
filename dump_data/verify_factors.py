import os
import sys
import json
import numpy as np
import datetime
import logging
import pandas as pd
import factor_tree_py as ft

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from load_data.kline_loader import get_kline_by_month
from load_data.factor_loader import get_factor_data_by_month, load_factor_mapping
from util.helper import get_month_range, get_previous_month

logger = logging.getLogger(__name__)


def verify_factor_data(
    start_month: str,
    end_month: str,
    factor_idx: int,
    expression: str,
    symbol: str,
    frequency: str,
    data_format: str = "parquet",
):
    """
    验证已下载的因子数据是否与重新计算的结果一致
    返回:
        (bool, dict): (是否一致, 详情)
    """
    base_dir = os.path.join(config.datadir, config.market_type, "factors")
    months = get_month_range(start_month, end_month)

    # 初始化因子树
    factor_tree = ft.FactorTree(1)
    factor_tree.create_tree(expression)
    input_cols = ft.FactorTree.get_input_names(expression)
    prev_month = get_previous_month(start_month)
    prev_state_file = os.path.join(
        base_dir, frequency, prev_month, symbol, f"factor_{factor_idx}.state"
    )
    if os.path.exists(prev_state_file):
        logger.info(f"Loading state from {prev_state_file}")
        factor_tree.load_checkpoint(prev_state_file)

    def factor_file_path(month: str) -> str:
        # 路径规范：factors/<freq>/<YYYYMM>/<symbol>/factor_<idx>.<fmt>
        return os.path.join(
            base_dir, frequency, month, symbol, f"factor_{factor_idx}.{data_format}"
        )

    def ensure_datetime_index(idx) -> pd.DatetimeIndex:
        # 尝试按毫秒Epoch解析，否则回退为常规解析
        try:
            dt = pd.to_datetime(idx, unit="ms", errors="coerce")
            if not dt.isna().any():
                return pd.DatetimeIndex(dt)
        except Exception:
            pass
        return pd.to_datetime(idx, errors="coerce")

    def read_stored_series(fpath: str) -> pd.Series:
        if data_format == "parquet":
            df = pd.read_parquet(fpath)
        elif data_format == "csv":
            df = pd.read_csv(fpath)
        else:
            raise ValueError("Unsupported data format. Use 'csv' or 'parquet'.")

        # 设定时间索引
        if isinstance(df.index, pd.RangeIndex) or not isinstance(
            df.index, pd.DatetimeIndex
        ):
            df.index = ensure_datetime_index(df.index)

        s = df[symbol]
        if not s.index.is_monotonic_increasing:
            raise ValueError(f"时间索引在文件 {fpath} 中不是单调递增的，请检查数据。")
        return s

    tol = 1e-8
    overall_ok = True
    details = {
        "factor_idx": factor_idx,
        "expression": expression,
        "symbol": symbol,
        "frequency": frequency,
        "data_format": data_format,
        "start_month": start_month,
        "end_month": end_month,
        "months": {},
        "summary": {
            "months_total": len(months),
            "months_missing_files": 0,
            "points_compared": 0,
            "points_mismatch": 0,
            "max_abs_diff": 0.0,
        },
    }

    for month in months:
        month_info = {
            "file": None,
            "status": "ok",
            "missing_file": False,
            "points": 0,
            "mismatch": 0,
            "max_abs_diff": 0.0,
            "samples": [],
        }

        fpath = factor_file_path(month)
        month_info["file"] = fpath

        # 取该月K线以推进/对比
        k_df = get_kline_by_month(
            symbol=symbol,
            start_month=month,
            end_month=month,
            frequency=frequency,
            columns=input_cols,
        )

        # 重算该月（保持跨月状态连续）
        recomputed_vals = []
        for ts, row in k_df.iterrows():
            data = {c: np.array([row[c]], dtype=np.float64) for c in input_cols}
            val = factor_tree.update(data)[0]
            recomputed_vals.append(val)
        recomputed_s = pd.Series(recomputed_vals, index=k_df.index)
        if not recomputed_s.index.is_monotonic_increasing:
            raise ValueError(
                f"重新计算的时间索引在月份 {month} 中不是单调递增的，请检查数据。"
            )

        stored_s = read_stored_series(fpath)

        joined = pd.concat(
            {"stored": stored_s, "recomputed": recomputed_s}, axis=1, join="outer"
        ).dropna()

        if not joined.index.is_monotonic_increasing:
            raise ValueError(
                f"合并后的时间索引在月份 {month} 中不是单调递增的，请检查数据。"
            )

        print(joined.head())

        diff = (joined["stored"] - joined["recomputed"]).abs()
        mismatch_mask = diff > tol

        month_info["points"] = int(len(joined))
        month_info["mismatch"] = int(mismatch_mask.sum())
        month_info["max_abs_diff"] = float(diff.max(skipna=True) or 0.0)

        if month_info["mismatch"] > 0:
            overall_ok = False
            mismatches = joined[mismatch_mask]
            for ts, row in mismatches.head(3).iterrows():
                month_info["samples"].append(
                    {
                        "timestamp": (
                            ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                        ),
                        "stored": float(row["stored"]),
                        "recomputed": float(row["recomputed"]),
                        "abs_diff": float(abs(row["stored"] - row["recomputed"])),
                    }
                )
            logger.warning(
                f"月份 {month} 的因子 {factor_idx} 存在不一致: {month_info['samples']}"
            )

        details["summary"]["points_compared"] += month_info["points"]
        details["summary"]["points_mismatch"] += month_info["mismatch"]
        details["summary"]["max_abs_diff"] = max(
            details["summary"]["max_abs_diff"], month_info["max_abs_diff"]
        )
        details["months"][month] = month_info

    return overall_ok, details


if __name__ == "__main__":

    check_symbols = ["DOGEUSDT"]
    start_month = "202110"
    end_month = "202506"
    frequency = "1m"

    expressions = [
        "ts_rank(multiply(negative(subtract(ts_min(@low,20),multiply(@close,0.98))),positive(subtract(ts_mean(@volume,5),ts_mean(@volume,30)))),10000)"
    ]
    factor_mapping = load_factor_mapping()
    for symbol in check_symbols:
        for expression in expressions:
            if expression not in factor_mapping:
                logger.error(f"因子表达式 {expression} 不在映射中")
                continue

            # 验证因子数据
            is_consistent, details = verify_factor_data(
                start_month=start_month,
                end_month=end_month,
                factor_idx=factor_mapping[expression],
                symbol=symbol,
                expression=expression,
                frequency=frequency,
            )

            if is_consistent:
                logger.info(f"因子数据验证通过: {expression} for {symbol}")
            else:
                logger.error(
                    f"因子数据验证失败: {expression} for {symbol}, 详情: {details}"
                )
