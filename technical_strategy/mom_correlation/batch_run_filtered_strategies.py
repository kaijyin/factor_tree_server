#!/usr/bin/env python3
"""
批量运行筛选出来的因子策略
处理usefull目录下所有JSON文件，重新跑回测并画图保存
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import logging

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from technical_strategy.mom_correlation.trades_factor_strategy import (
    TradesFactorStrategy,
)
from util.evaluate import draw_curve, draw_pos_neg_curve
from util.helper import norm_signals
import config

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_filtered_params(json_file_path: str) -> dict:
    """
    从筛选结果JSON文件中加载参数
    """
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    params = data["params"]
    result = data["result"]

    return {
        "factor_name": params.get("factor_name", ""),
        "direction": params.get("direction", "both"),
        "factor_quantile": params.get("factor_quantile", 0.8),
        "factor_wrap_func": params.get("factor_wrap_func", ""),
        "factor_window": params.get("factor_window", 60),
        "mom_window": params.get("mom_window", 60),
        "return_window": params.get("return_window", 60),
        "symbols": result.get("symbols", []),
        "frequency": result.get("frequency", "60m"),
        "factor_expression": result.get("factor_expression", ""),
        "ic_metrics": result.get("metrics", {}).get("ic", {}),
        "original_ic_metrics": result.get("metrics", {}).get("original_ic", {}),
    }


def calculate_positions(
    factor_values_df: pd.DataFrame,
    mom_values_df: pd.DataFrame,
    params: dict,
    frequency: str,
) -> pd.DataFrame:
    """
    计算每个时刻的仓位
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


def run_single_strategy(json_file_path: str):
    """
    运行单个策略
    """
    logger.info(f"处理文件: {json_file_path}")

    file_dir = os.path.dirname(json_file_path)

    try:
        # 加载参数
        params = load_filtered_params(json_file_path)

        # 创建策略实例
        strategy = TradesFactorStrategy(
            factor_name=params.get("factor_name", "default_factor"),
            direction=params.get("direction", "both"),
            factor_quantile=params.get("factor_quantile", 0.5),
            factor_wrap_func=params.get("factor_wrap_func", None),
            factor_window=params.get("factor_window", 60),
            mom_window=params.get("mom_window", 60),
            return_window=params.get("return_window", 60),
            output_dir=file_dir,
            id="filtered_trades_strategy",
        )

        # 设置时间范围
        start_month = "202405"
        end_month = "202507"
        frequency = params["frequency"]
        symbols = params["symbols"]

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
        # 没啥区别
        positions_df = positions_df.clip(lower=-5, upper=5)
        ret_step = int(
            (60 * params["return_window"]) / (int(frequency.replace("m", "")))
        )
        positions_df = positions_df.ewm(span=ret_step, adjust=False).mean().fillna(0)

        # 计算收益指标并画图
        results = {}

        for symbol in symbols:
            logger.info(f"计算 {symbol} 的收益指标和画图")

            # 获取该标的的数据
            close_prices = close_df[symbol]
            positions = positions_df[symbol]

            # 准备数据
            close_df_single = pd.DataFrame({symbol: close_prices})
            sig_df = pd.DataFrame({symbol: positions})

            # 生成输出文件名
            base_name = os.path.splitext(os.path.basename(json_file_path))[0]
            plot_path = os.path.join(file_dir, f"{base_name}_{symbol}.png")
            pos_neg_plot_path = os.path.join(
                file_dir, f"{base_name}_{symbol}_pos_neg.png"
            )
            metrics_path = os.path.join(file_dir, f"{base_name}_{symbol}_metrics.json")
            pnl_path = os.path.join(file_dir, f"{base_name}_{symbol}_pnl.csv")

            # 计算收益指标并画图
            try:
                result = draw_curve(
                    df_close=close_df_single,
                    sig=sig_df,
                    fee=0.0003,  # 交易手续费
                    if_draw=True,  # 画图
                    plot_path=plot_path,  # 保存图片
                    factor_name=params["factor_name"],
                )

                draw_pos_neg_curve(
                    df_close=close_df_single,
                    sig=sig_df,
                    fee=0.000,
                    plot_path=pos_neg_plot_path,
                    factor_name=params["factor_name"],
                )

                results[symbol] = result["metrics"]
                logger.info(f"{symbol} 收益指标计算完成，图片保存到: {plot_path}")

                # 保存指标到JSON文件
                metrics_data = {
                    "params": params,
                    "symbol": symbol,
                    "metrics": result["metrics"],
                }

                with open(metrics_path, "w", encoding="utf-8") as f:
                    json.dump(
                        metrics_data, f, indent=2, ensure_ascii=False, default=str
                    )
                pnl = result["pnl"]
                pnl.to_csv(pnl_path, index=True)

                logger.info(f"指标保存到: {metrics_path}")
                logger.info(f"pnl保存到: {pnl_path}")

            except Exception as e:
                logger.error(f"计算 {symbol} 收益指标失败: {e}")
                results[symbol] = None

        return results

    except Exception as e:
        logger.error(f"处理文件 {json_file_path} 失败: {e}")
        return None


def batch_run_strategies():
    """
    批量运行所有筛选出来的策略
    """
    # 设置路径
    usefull_dir = (
        "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr_30m"
    )

    # 查找所有JSON文件
    json_files = []
    for root, dirs, files in os.walk(usefull_dir):
        for file in files:
            if file.endswith(".json") and not file.endswith("_metrics.json"):
                json_files.append(os.path.join(root, file))

    logger.info(f"找到 {len(json_files)} 个JSON文件需要处理")

    # 处理每个文件
    success_count = 0
    failed_count = 0

    from concurrent.futures import ProcessPoolExecutor, as_completed

    max_workers = config.max_workers

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_file = {
            executor.submit(run_single_strategy, json_file): json_file
            for json_file in json_files
        }

        # 处理完成的任务
        for i, future in enumerate(as_completed(future_to_file), 1):
            json_file = future_to_file[future]
            logger.info(f"处理进度: {i}/{len(json_files)}")

            try:
                results = future.result()
                if results is not None:
                    success_count += 1
                    logger.info(f"成功处理: {json_file}")
                else:
                    failed_count += 1
                    logger.error(f"处理失败: {json_file}")
            except Exception as e:
                failed_count += 1
                logger.error(f"处理文件 {json_file} 时出错: {e}")

    logger.info(f"批量处理完成！成功: {success_count}, 失败: {failed_count}")


def main():
    """主函数"""
    logger.info("开始批量运行筛选出来的策略")
    batch_run_strategies()
    logger.info("批量运行完成")


if __name__ == "__main__":
    main()
