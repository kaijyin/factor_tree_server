#!/usr/bin/env python3
"""
基于筛选结果的trades因子策略回测脚本
接受筛选出来的参数，计算仓位并评估收益指标
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import logging

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from technical_strategy.mom_correlation.trades_factor_strategy import (
    TradesFactorStrategy,
)
from util.evaluate import draw_curve
from util.helper import norm_signals
import config

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_filtered_params(json_file_path: str) -> dict:
    """
    从筛选结果JSON文件中加载参数

    参数:
        json_file_path: JSON文件路径

    返回:
        参数字典
    """
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    params = data["params"]
    result = data["result"]

    return {
        "factor_name": params["factor_name"],
        "direction": params["direction"],
        "factor_quantile": params["factor_quantile"],
        "factor_wrap_func": params["factor_wrap_func"],
        "factor_window": params["factor_window"],
        "mom_window": params["mom_window"],
        "return_window": params["return_window"],
        "symbols": result["symbols"],
        "frequency": result["frequency"],
        "factor_expression": result["factor_expression"],
        "ic_metrics": result["metrics"]["ic"],
        "original_ic_metrics": result["metrics"]["original_ic"],
    }


def calculate_positions(
    factor_values_df: pd.DataFrame,
    mom_values_df: pd.DataFrame,
    params: dict,
    frequency: str,
) -> pd.DataFrame:
    """
    计算每个时刻的仓位

    参数:
        factor_values_df: 因子值DataFrame
        mom_values_df: 动量值DataFrame
        params: 参数字典
        frequency: 数据频率

    返回:
        仓位DataFrame
    """
    positions_df = pd.DataFrame(
        index=factor_values_df.index, columns=factor_values_df.columns
    )

    # 计算滚动窗口
    rolling_window = int(60 * 24 * 30 / int(frequency.replace("m", "")))

    for symbol in factor_values_df.columns:
        factor_values = factor_values_df[symbol]
        mom_values = mom_values_df[symbol]

        # 计算滚动分位数阈值
        rolling_high = factor_values.rolling(window=rolling_window).quantile(
            min(params["factor_quantile"] + 0.25, 1)
        )
        rolling_low = factor_values.rolling(window=rolling_window).quantile(
            params["factor_quantile"]
        )

        # 因子筛选条件
        valid_mask = (factor_values <= rolling_high) & (factor_values >= rolling_low)

        # 根据direction进一步筛选
        if params["direction"] == "buy":
            direction_mask = valid_mask & (mom_values > 0)
        elif params["direction"] == "sell":
            direction_mask = valid_mask & (mom_values < 0)
        else:  # "both"
            direction_mask = valid_mask

        # 计算仓位：如果IC为负，则以过去mom_window收益率的负数作为仓位
        ic_value = params["ic_metrics"][symbol]

        if ic_value < 0:
            # IC为负时，使用负动量作为仓位
            positions = np.where(direction_mask, -mom_values, 0)
        else:
            # IC为正时，使用正动量作为仓位
            positions = np.where(direction_mask, mom_values, 0)

        positions_df[symbol] = positions

    return positions_df


def run_strategy_with_filtered_params(json_file_path: str):
    """
    使用筛选出的参数运行策略

    参数:
        json_file_path: 筛选结果JSON文件路径
    """
    logger.info(f"加载筛选参数: {json_file_path}")

    # 加载参数
    params = load_filtered_params(json_file_path)
    logger.info(f"参数: {params}")

    # 创建策略实例
    strategy = TradesFactorStrategy(
        factor_name=params["factor_name"],
        direction=params["direction"],
        factor_quantile=params["factor_quantile"],
        factor_wrap_func=params["factor_wrap_func"],
        factor_window=params["factor_window"],
        mom_window=params["mom_window"],
        return_window=params["return_window"],
        output_dir=config.outputdir,
        id="filtered_trades_strategy",
    )

    # 设置时间范围
    start_month = "202401"
    end_month = "202507"
    frequency = params["frequency"]
    symbols = params["symbols"]

    logger.info(f"开始回测: {start_month}-{end_month}, 标的: {symbols}")

    # 加载数据
    data = strategy.load_data(
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        expression=params["factor_expression"],
    )

    factor_values_df = data["factor_values"]
    mom_values_df = data["mom_values"]
    close_df = data["close"]

    # 计算仓位
    positions_df = calculate_positions(
        factor_values_df, mom_values_df, params, frequency
    )
    rolling_window = int(60 * 24 * 30 / int(frequency.replace("m", "")))
    positions_df = norm_signals(
        signals=positions_df, window=rolling_window, norm_func="zscore"
    )
    ret_step = int((60 * params["return_window"]) / (int(frequency.replace("m", ""))))
    positions_df = positions_df.ewm(span=ret_step, adjust=False).mean().fillna(0)
    # positions_df = positions_df.rolling(window=ret_step).mean().fillna(0)

    # 计算收益指标
    results = {}

    for symbol in symbols:
        logger.info(f"计算 {symbol} 的收益指标")

        # 获取该标的的数据
        close_prices = close_df[symbol]
        positions = positions_df[symbol]

        # 使用draw_curve计算收益指标
        try:
            # 准备数据
            close = pd.DataFrame({symbol: close_prices})
            positions = pd.DataFrame({symbol: positions})

            # 计算收益指标
            result = draw_curve(
                df_close=close,
                sig=positions,
                fee=0.0003,  # 交易手续费
                if_draw=config.draw,
                plot_path=f"{config.outputdir}/{params['factor_name']}_{params['factor_wrap_func']}_{symbol}.png",
                factor_name=params["factor_name"],
            )

            results[symbol] = result["metrics"]
            logger.info(f"{symbol} 收益指标计算完成")
        except Exception as e:
            logger.error(f"计算 {symbol} 收益指标失败: {e}")
            results[symbol] = None

    # 保存结果
    output_file = f"{config.outputdir}/filtered_strategy_results_{params['factor_name']}_{params['factor_wrap_func']}.json"

    result_data = {
        "params": params,
        "results": results,
        "positions_summary": {
            "total_positions": positions_df.sum().sum(),
            "non_zero_positions": (positions_df != 0).sum().sum(),
            "position_stats": positions_df.describe().to_dict(),
        },
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"结果已保存到: {output_file}")

    # 打印关键指标
    print("\n=== 策略回测结果 ===")
    print(f"因子: {params['factor_name']}")
    print(f"表达式: {params['factor_expression']}")
    print(f"方向: {params['direction']}")
    print(f"IC值: {params['ic_metrics']}")
    print(f"原始IC值: {params['original_ic_metrics']}")

    for symbol in symbols:
        if results[symbol] is not None:
            print(f"\n{symbol} 收益指标:")
            for key, value in results[symbol].items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
        else:
            print(f"\n{symbol}: 计算失败")

    return result_data


def main():
    """主函数"""
    json_file_path = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr/usefull_both/large_order_amount_imbalance/return_window_30_func_ts_mean_max_ic_33048.json"

    if not os.path.exists(json_file_path):
        logger.error(f"文件不存在: {json_file_path}")
        return

    try:
        result = run_strategy_with_filtered_params(json_file_path)
        logger.info("策略回测完成")
    except Exception as e:
        logger.error(f"策略回测失败: {e}")
        raise


if __name__ == "__main__":
    main()
