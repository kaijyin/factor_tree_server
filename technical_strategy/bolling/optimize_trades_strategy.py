#!/usr/bin/env python3
"""
优化trades因子策略参数
"""

import os
import sys
import pandas as pd
import numpy as np
import logging
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
import json

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from trades_factor_strategy import TradesFactorStrategy
from util.helper import serialize_for_json
import config


logger = logging.getLogger(__name__)


def run_single_param_optimization(
    param_combo: list[float],
    param_names: list[str],
    symbols: list[str],
    start_month: str,
    end_month: str,
    frequency: str,
    output_dir: str,
):
    """运行单个参数组合的优化（独立函数，可被多进程序列化）"""
    params = dict(zip(param_names, param_combo))
    params["output_dir"] = output_dir
    try:
        strategy = TradesFactorStrategy(**params)
        result = strategy.run_combined_strategy(
            symbols=symbols,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
        )
        if result:
            result_record = {
                "params": params,
                "result": result,
            }
            return result_record
        else:
            return None

    except Exception as e:
        logger.error(f"参数组合 {params} 运行失败: {e}")
        return None


class StrategyOptimizer:
    """策略参数优化器"""

    def __init__(self):
        self.results = []

    def optimize_origin_dual_ema_strategy(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str = "1m",
    ):
        """优化原始双均线策略的参数"""

        param_grid = {
            "factor_name": ["origin_donchian_breakout"],
            "factor_quantile": [1],
            "entry_window": [720, 1440, 2880, 1440 * 3, 1440 * 7],  # 突破通道周期
            "exit_window": [100000],  # 退出通道周期
            "stop_loss_pct": [0.003, 0.005, 0.01],  # 止损百分比
            "take_profit_pct": [0.1],  # 止盈百分比
            "trailing_stop_pct": [0.01, 0.02, 0.03],  # 追踪止损百分比
            "max_hold_periods": [10000],  # 最大持仓周期
            "use_ma_filter": [False, True],  # 是否使用均线过滤
            "ma_window": [30, 60, 120, 180, 360, 720],  # 均线窗口
        }

        output_path = os.path.join(
            config.outputdir,
            "optimize_origin_donchian_breakout_upgrade",
        )
        os.makedirs(output_path, exist_ok=True)

        # 生成参数组合
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))

        logger.info(f"开始优化 all，共 {len(param_combinations)} 个参数组合")

        # 使用多进程处理，提高运行速度
        with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
            # 提交所有任务
            future_to_param = {
                executor.submit(
                    run_single_param_optimization,
                    combo,
                    param_names,
                    symbols,
                    start_month,
                    end_month,
                    frequency,
                    output_path,
                ): combo
                for combo in param_combinations
            }

            # 处理完成的任务
            for idx, future in enumerate(as_completed(future_to_param)):
                res = future.result()
                if res is not None:
                    result_js = serialize_for_json(res)
                    result_path = os.path.join(output_path, f"{idx}.json")
                    with open(result_path, "w", encoding="utf-8") as f:
                        json.dump(result_js, f, indent=2, ensure_ascii=False)
                    logger.info(
                        f"第{idx}个参数组合 {res['params']} 运行成功，结果已保存到: {result_path}"
                    )
                else:
                    logger.warning(f"第{idx}个参数组合运行失败：无有效结果")

    def optimize_factors(
        self,
        symbols: list[str],
        start_month: str = "202404",
        end_month: str = "202504",
        frequency: str = "1m",
    ):
        """优化单个因子的参数"""
        strategy = TradesFactorStrategy()
        factor_names = list(strategy.factor_expressions.keys())
        # 定义参数搜索空间
        param_grid = {
            "factor_name": factor_names,
            "direction": ["both", "buy", "sell"],
            "factor_quantile": [0.1, 0.3, 0.5, 0.7, 0.9],
            "factor_wrap_func": [
                "ts_mean",  # 均值平稳化，反映因子在窗口内的平均水平
                "ts_autocorr",  # 自相关，autocorr越大趋势越明显
                "ts_squaremean",  # 平方均值，反映因子波动的能量
                "ts_std",  # 标准差，衡量因子的波动性
            ],
            "entry_window": [1440, 2880, 5760],  # 突破通道周期
            "exit_window": 10000,  # 退出通道周期
            "stop_loss_pct": [0.003, 0.005, 0.01],  # 止损百分比
            "take_profit_pct": [0.1],  # 止盈百分比
            "trailing_stop_pct": [0.01, 0.02, 0.03],  # 追踪止损百分比
            "max_hold_periods": 10000,  # 最大持仓周期
            "use_ma_filter": False,  # 是否使用均线过滤
            "ma_window": 24,  # 均线窗口
            "output_dir": config.outputdir,
            "id": "donchian_breakout",
        }

        output_path = os.path.join(config.outputdir, "optimize_trades_fields_upgrade")
        os.makedirs(output_path, exist_ok=True)

        # 生成参数组合
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))

        logger.info(f"开始优化因子，共 {len(param_combinations)} 个参数组合")

        # 使用多进程处理，提高运行速度
        with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
            # 提交所有任务
            future_to_param = {
                executor.submit(
                    run_single_param_optimization,
                    combo,
                    param_names,
                    symbols,
                    start_month,
                    end_month,
                    frequency,
                    output_path,
                ): combo
                for combo in param_combinations
            }

            # 处理完成的任务
            for idx, future in enumerate(as_completed(future_to_param)):
                res = future.result()
                if res is not None:
                    result_js = serialize_for_json(res)
                    factor_name = res["params"]["factor_name"]
                    result_dir = os.path.join(
                        output_path,
                        f"{factor_name}",
                    )
                    os.makedirs(result_dir, exist_ok=True)
                    result_path = os.path.join(result_dir, f"{idx}.json")
                    with open(result_path, "w", encoding="utf-8") as f:
                        json.dump(result_js, f, indent=2, ensure_ascii=False)
                    logger.info(
                        f"第{idx}个参数组合 {res['params']} 运行成功，结果已保存到: {result_path}"
                    )
                else:
                    logger.warning(f"第{idx}个参数组合运行失败：无有效结果")


def run_optimization():
    """运行优化"""
    optimizer = StrategyOptimizer()

    optimizer.optimize_origin_dual_ema_strategy(
        symbols=config.symbols, start_month="202405", end_month="202504", frequency="1m"
    )
    # optimizer.optimize_single_factor(
    #     factor_name="size_imbalance_240",
    #     symbols=config.symbols,
    #     start_month="202404",
    #     end_month="202504",
    #     frequency="1m",
    # )
    # 优化所有因子
    # optimizer.optimize_factors(
    #     symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"],
    #     start_month="202404",
    #     end_month="202504",
    #     frequency="1m",
    # )


if __name__ == "__main__":

    run_optimization()
