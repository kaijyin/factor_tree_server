import os
import sys
import logging
import pandas as pd
import numpy as np
from typing import Dict, Tuple, List

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from load_data.kline_loader import get_kline_by_month
from load_data.trades_field_loader import get_trade_field_by_month
from util.helper import get_month_range

logger = logging.getLogger(__name__)

# 需要验证的OHLCV字段
KLINE_FIELDS = ["open", "high", "low", "close", "volume"]


def verify_trades_field_vs_kline(
    symbol: str,
    start_month: str,
    end_month: str,
    frequency: str,
    tolerance: float = 1e-8,
    max_samples: int = 5,
) -> Tuple[bool, Dict]:
    """
    验证trades_field数据与kline数据的一致性

    参数:
        symbol: 交易对
        start_month: 起始月份 YYYYMM
        end_month: 截止月份 YYYYMM
        frequency: 数据频率
        tolerance: 数值比较容差
        max_samples: 最多记录的不一致样本数

    返回:
        (bool, dict): (是否一致, 详情)
    """
    logger.info(f"开始验证 {symbol} 的 trades_field 与 kline 数据一致性")

    details = {
        "symbol": symbol,
        "frequency": frequency,
        "start_month": start_month,
        "end_month": end_month,
        "tolerance": tolerance,
        "fields": {},
        "summary": {
            "total_points": 0,
            "mismatch_points": 0,
            "fields_verified": len(KLINE_FIELDS),
            "fields_passed": 0,
            "overall_consistent": True,
        },
    }

    try:
        trades_field_df = get_trade_field_by_month(
            symbol=symbol,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            columns=KLINE_FIELDS,
        )

        kline_df = get_kline_by_month(
            symbol=symbol,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            columns=KLINE_FIELDS,
        )

        # 按时间戳对齐数据
        logger.info("对齐时间戳并合并数据...")
        aligned_df = pd.concat(
            {
                "trades_field": trades_field_df[KLINE_FIELDS],
                "kline": kline_df[KLINE_FIELDS],
            },
            axis=1,
            join="inner",
        )

        details["summary"]["total_points"] = len(aligned_df)

        if len(aligned_df) == 0:
            logger.warning("没有找到时间戳对齐的数据点")
            details["summary"]["overall_consistent"] = False
            return False, details

        logger.info(f"成功对齐 {len(aligned_df)} 个数据点")

        # 逐字段验证
        overall_consistent = True

        for field in KLINE_FIELDS:
            field_info = {
                "field": field,
                "points": len(aligned_df),
                "mismatch": 0,
                "max_abs_diff": 0.0,
                "max_rel_diff": 0.0,
                "consistent": True,
                "samples": [],
            }

            # 提取对应字段的数据
            trades_values = aligned_df[("trades_field", field)]
            kline_values = aligned_df[("kline", field)]

            # 计算绝对差异
            abs_diff = np.abs(trades_values - kline_values)

            # 计算相对差异（避免除零）
            rel_diff = np.where(
                kline_values != 0,
                abs_diff / np.abs(kline_values),
                np.where(abs_diff == 0, 0, np.inf),
            )

            # 找出不一致的点
            mismatch_mask = abs_diff > tolerance
            mismatch_count = mismatch_mask.sum()

            field_info["mismatch"] = int(mismatch_count)
            field_info["max_abs_diff"] = float(abs_diff.max())
            field_info["max_rel_diff"] = (
                float(rel_diff[rel_diff != np.inf].max())
                if len(rel_diff[rel_diff != np.inf]) > 0
                else 0.0
            )

            if mismatch_count > 0:
                field_info["consistent"] = False
                overall_consistent = False

                # 记录不一致样本
                mismatch_data = aligned_df[mismatch_mask]
                for i, (ts, row) in enumerate(
                    mismatch_data.head(max_samples).iterrows()
                ):
                    trades_val = row[("trades_field", field)]
                    kline_val = row[("kline", field)]
                    abs_diff_val = abs(trades_val - kline_val)
                    rel_diff_val = (
                        abs_diff_val / abs(kline_val)
                        if kline_val != 0
                        else float("inf")
                    )

                    field_info["samples"].append(
                        {
                            "timestamp": (
                                ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                            ),
                            "trades_field_value": float(trades_val),
                            "kline_value": float(kline_val),
                            "abs_diff": float(abs_diff_val),
                            "rel_diff": (
                                float(rel_diff_val)
                                if rel_diff_val != float("inf")
                                else "inf"
                            ),
                        }
                    )

                logger.warning(
                    f"字段 {field} 验证失败: {mismatch_count}/{len(aligned_df)} 个点不一致, "
                    f"最大绝对差异: {field_info['max_abs_diff']:.2e}, "
                    f"最大相对差异: {field_info['max_rel_diff']:.2e}"
                )
            else:
                logger.info(f"字段 {field} 验证通过")
                details["summary"]["fields_passed"] += 1

            details["fields"][field] = field_info
            details["summary"]["mismatch_points"] += mismatch_count

        details["summary"]["overall_consistent"] = overall_consistent

        # 输出总结
        if overall_consistent:
            logger.info(f"验证成功: {symbol} 的所有字段都一致")
        else:
            logger.error(
                f"验证失败: {symbol} 存在不一致, "
                f"{details['summary']['mismatch_points']}/{details['summary']['total_points']} 个数据点不匹配"
            )

        return overall_consistent, details

    except Exception as e:
        logger.error(f"验证过程中发生错误: {e}")
        details["summary"]["overall_consistent"] = False
        details["error"] = str(e)
        return False, details


def verify_multiple_symbols(
    symbols: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    tolerance: float = 1e-8,
    max_samples: int = 5,
) -> Dict[str, Tuple[bool, Dict]]:
    """
    批量验证多个交易对的trades_field与kline数据一致性

    参数:
        symbols: 交易对列表
        start_month: 起始月份
        end_month: 截止月份
        frequency: 数据频率
        tolerance: 数值比较容差
        max_samples: 最多记录的不一致样本数

    返回:
        Dict[symbol, (is_consistent, details)]
    """
    results = {}

    for symbol in symbols:
        logger.info(f"验证交易对: {symbol}")
        try:
            is_consistent, details = verify_trades_field_vs_kline(
                symbol=symbol,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                tolerance=tolerance,
                max_samples=max_samples,
            )
            results[symbol] = (is_consistent, details)
        except Exception as e:
            logger.error(f"验证 {symbol} 时发生错误: {e}")
            results[symbol] = (False, {"error": str(e)})

    # 输出总体结果统计
    total_symbols = len(symbols)
    passed_symbols = sum(1 for is_consistent, _ in results.values() if is_consistent)

    logger.info(f"批量验证完成: {passed_symbols}/{total_symbols} 个交易对通过验证")

    return results


if __name__ == "__main__":
    # 示例验证
    symbols = ["BTCUSDT", "ETHUSDT", "DOGEUSDT"]
    start_month = "202301"
    end_month = "202501"
    frequency = "1m"

    # 批量验证
    batch_results = verify_multiple_symbols(
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        tolerance=1e-6,
    )

    for symbol, (consistent, detail) in batch_results.items():
        print(f"{symbol}: {'通过' if consistent else '失败'}")
