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
from datetime import datetime

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from trades_factor_strategy import TradesFactorStrategy
from util.helper import serialize_for_json
import config


logger = logging.getLogger(__name__)


def run_single_param_optimization(param_combo, param_names, factor_name, symbol, start_month, end_month, frequency):
    """运行单个参数组合的优化（独立函数，可被多进程序列化）"""
    params = dict(zip(param_names, param_combo))
    try:
        strategy = TradesFactorStrategy(**params)
        result = strategy.run_combined_strategy(
            symbol=symbol,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            factor_name=factor_name
        )
        if result :
            result_record = {
                'factor_name': factor_name,
                'params': params,
                'result': result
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

    def optimize_single_factor(self,
                              factor_name: str,
                              symbol: str = "BTCUSDT",
                              start_month: str = "202401",
                              end_month: str = "202402",
                              frequency: str = "1m"):
        """优化单个因子的参数"""

        # 定义参数搜索空间
        param_grid = {
            'factor_quantile': [0.1, 0.3, 0.5, 0.7, 1.0],
            'fast_window': [5, 10, 30,60,120],
            'slow_window': [20, 50, 100, 200,500],
            'stop_loss_pct': [0.001, 0.005, 0.01, 0.02],
            'take_profit_pct': [0.001, 0.005, 0.01, 0.02,0.05],
            'trailing_stop_pct': [0.001, 0.005, 0.01, 0.02,0.05]
            # 'factor_quantile': [0.1, ],
            # 'fast_window': [5, ],
            # 'slow_window': [20, ],
            # 'stop_loss_pct': [0.001, ],
            # 'take_profit_pct': [0.001, ],
            # 'trailing_stop_pct': [0.001, ]
        }

        output_path = os.path.join(config.outputdir,"optimize_trades_strategy", f"{factor_name}")
        os.makedirs(output_path, exist_ok=True)

        # 生成参数组合
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))

        logger.info(f"开始优化因子 {factor_name}，共 {len(param_combinations)} 个参数组合")

        # 使用多进程处理，提高运行速度
        with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
            # 提交所有任务
            future_to_param = {
                executor.submit(
                    run_single_param_optimization,
                    combo,
                    param_names,
                    factor_name,
                    symbol,
                    start_month,
                    end_month,
                    frequency
                ): combo for combo in param_combinations
            }

            # 处理完成的任务
            for idx, future in enumerate(as_completed(future_to_param)):
                res = future.result()
                if res is not None:
                    result_js = serialize_for_json(res)
                    result_path = os.path.join(output_path, f"{factor_name}_{idx}.json")
                    with open(result_path, 'w', encoding='utf-8') as f:
                        json.dump(result_js, f, indent=2, ensure_ascii=False)
                    logger.info(f"第{idx}个参数组合 {res['params']} 运行成功，结果已保存到: {result_path}")
                else:
                    logger.warning(f"第{idx}个参数组合运行失败：无有效结果")

    def optimize_all_factors(self,
                           symbol: str,
                           start_month: str,
                           end_month: str,
                           frequency: str):
        """优化所有因子"""

        strategy = TradesFactorStrategy()
        factor_names = list(strategy.factor_expressions.keys())

        logger.info(f"开始优化所有因子: {factor_names}")


        for factor_name in factor_names:
            try:
                logger.info(f"优化因子: {factor_name}")
                self.optimize_single_factor(
                    factor_name=factor_name,
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency
                )

            except Exception as e:
                logger.error(f"因子 {factor_name} 优化失败: {e}")
                continue



def run_optimization():
    """运行优化"""
    optimizer = StrategyOptimizer()

    # 优化所有因子
    optimizer.optimize_all_factors(
        symbol="DOGEUSDT",
        start_month="202401",
        end_month="202407",
        frequency="1m"
    )




if __name__ == "__main__":

    run_optimization()

