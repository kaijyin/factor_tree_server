import numpy as np
import pandas as pd
import logging
import os
import json
import time
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from gplearn.genetic import SymbolicTransformer
from gplearn.functions import make_function
from gplearn.fitness import make_fitness

import factor_tree_py as ft

from feature_bt_ts import evaluate_timeseries_factor
import config

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FactorTreeGPLearn:
    """
    结合 factor_tree 和 gp-learn 的自动因子生成器
    """

    def __init__(
        self,
        population_size=50,  # 种群大小：每一代中个体的数量，越大越能保持多样性但计算成本更高
        generations=3,  # 进化代数：算法运行的总代数，越多越能找到更优解但耗时更长
        tournament_size=7,  # 锦标赛选择大小：每次选择时参与竞争的个体数量，影响选择压力
        stopping_criteria=0.01,  # 停止准则：适应度改善小于此阈值时提前停止进化
        const_range=None,  # 常量取值范围：GP生成的常量在此范围内随机取值
        init_depth=(1, 3),  # 初始深度范围：初始种群中表达式树的深度范围，控制复杂度
        init_method="half and half",  # 初始化方法：种群初始化策略，"half and half"混合生成完整和增长树
        parsimony_coefficient=0.001,  # 简约系数：惩罚复杂表达式的权重，越大越偏向简单表达式
        random_state=42,  # 随机种子：确保实验可重复性
    ):

        self.population_size = population_size  # 存储种群大小参数
        self.generations = generations  # 存储进化代数参数
        self.tournament_size = tournament_size  # 存储锦标赛大小参数
        self.stopping_criteria = stopping_criteria  # 存储停止准则参数
        self.const_range = const_range  # 存储常量范围参数
        self.init_depth = init_depth  # 存储初始深度范围参数
        self.init_method = init_method  # 存储初始化方法参数
        self.parsimony_coefficient = parsimony_coefficient  # 存储简约系数参数
        self.random_state = random_state  # 存储随机种子参数

        # CTA专用窗口参数 - 符合要求的时间窗口
        self.cta_windows = [1, 5, 10, 20, 30, 60, 240, 1440]
        self.function_set = (
            [
                "add",
                "sub",
                "mul",
                "div",
                "neg",
                "abs",
                "sqrt",
            ],
        )  # 可用的函数集合
        self.feature_names = [
            "close",
            "volume",
            "amount",
            "vwap",
            "buy_vol",
            "sell_vol",
            "buy_amt",
            "sell_amt",
            "vol_imb",
            "amt_imb",
            "large_amt_imb",
            "mid_amt_imb",
            "small_amt_imb",
            "hl_spread_pct",
            "ret_rv",
            "bkt_vol_entropy",
        ]

        # 缓存挖掘过程中的因子回测结果，避免重复计算
        self.backtest_cache = {}

        # 存储回测参数，供适应度函数使用
        self.backtest_params = {
            "symbol": "BTCUSDT",
            "start_month": config.start_month,
            "end_month": config.end_month,
            "frequency": config.frequency,
            "ret_frequency": config.ret_frequency,
        }

        # 创建自定义适应度函数
        self.custom_fitness = self._create_custom_fitness()

        # 初始化符号回归器，使用自定义适应度
        self.est_gp = SymbolicTransformer(
            population_size=self.population_size,  # 每代种群中的个体数量
            generations=self.generations,  # 算法运行的最大代数
            stopping_criteria=self.stopping_criteria,  # 提前停止的适应度改善阈值
            p_crossover=0.7,  # 交叉概率：两个父代个体交换子树的概率
            p_subtree_mutation=0,  # 子树变异概率：随机替换子树的概率
            p_hoist_mutation=0.2,  # 提升变异概率：用子树替换整个树的概率
            p_point_mutation=0.05,  # 点变异概率：随机改变单个节点的概率
            p_point_replace=0.1,  # 点替换概率：点变异时替换节点的概率
            max_samples=1.0,  # 使用全部数据进行评估,目前没有分测试集和验证集
            verbose=1,  # 详细程度：控制训练过程中的输出信息量
            parsimony_coefficient=self.parsimony_coefficient,  # 复杂度惩罚系数
            random_state=self.random_state,  # 随机数生成器的种子
            const_range=self.const_range,  # 随机常量的取值范围
            init_depth=self.init_depth,  # 初始表达式树的深度范围
            init_method=self.init_method,  # 初始种群的生成方法
            tournament_size=self.tournament_size,  # 锦标赛选择中的竞争者数量
            function_set=self.function_set,  # 可用的函数集合
            feature_names=self.feature_names,  # 特征名称列表
            metric=self.custom_fitness,  # 使用自定义适应度函数
            low_memory=True,
        )

    def _create_custom_fitness(self):
        """创建自定义适应度函数，直接调用回测框架"""

        def factor_fitness(expression: str):
            """自定义适应度函数
            通过evaluate_factor回测获取指标作为适应度
            """
            try:

                if expression in self.backtest_cache:
                    return self.backtest_cache[expression]

                # 验证表达式
                is_valid, parsed_expr = self.validate_factor_expression(expression)
                if not is_valid:
                    fitness = -999.0
                else:
                    result = evaluate_timeseries_factor(
                        symbols=[self.backtest_params["symbol"]],
                        expression=parsed_expr,
                        reason=f"GP进化因子 - 自动生成",
                        start_month=self.backtest_params["start_month"],
                        end_month=self.backtest_params["end_month"],
                        frequency=self.backtest_params["frequency"],
                        ret_frequency=self.backtest_params["ret_frequency"],
                        parallel=False,
                    )

                    sharpe = result.get("sharpe_ratio", -999)
                    # 将Sharpe ratio转换为适应度（越大越好）
                    fitness = float(abs(sharpe))

                # 缓存结果
                self.backtest_cache[expression] = fitness

                logger.debug(f"Factor: {expression}... -> Fitness: {fitness:.4f}")
                return fitness

            except Exception as e:
                logger.error(f"Error in fitness evaluation: {e}")
                return -999.0

        return make_fitness(
            function=factor_fitness,
            greater_is_better=True,  # Sharpe ratio越大越好
        )

    def evolve_factors_with_custom_fitness(
        self,
    ):
        """使用自定义评价函数进行因子挖掘"""
        logger.info(f"Starting factor evolution with custom fitness")

        try:
            self.est_gp.fit()
            logger.info("GP evolution completed")
            # 获取最佳个体
            successful_factors = self._extract_best_factors()

            return successful_factors

        except Exception as e:
            logger.error(f"Error in evolve_factors_with_custom_fitness: {e}")
            return []

    def _extract_best_factors(self):
        """从GP结果中提取最佳因子"""
        logger.info("Extracting best factors from GP evolution")

        successful_factors = []

        all_factors = []
        generation_mean_fitness = []
        for generation in self.est_gp._programs:
            gen_fitness = []
            for factor in generation:
                if factor is not None:
                    # fitness = factor.fitness_
                    fitness = factor.raw_fitness_
                    if fitness:
                        gen_fitness.append(fitness)
                        all_factors.append((factor, fitness))
            if gen_fitness:
                generation_mean_fitness.append(sum(gen_fitness) / len(gen_fitness))
                logger.info(
                    f"Generation:{generation} mean fitness: {generation_mean_fitness[-1]:.4f}"
                )

            # 按适应度排序
            all_factors.sort(key=lambda x: x[1], reverse=True)

            logger.info(f"Found {len(all_factors)} high-quality factors")

            for factor, fitness in all_factors:
                # 转换为factor表达式
                factor_expr = str(factor)
                sharpe_ratio = fitness
                if abs(sharpe_ratio) > 1.0:  # 质量筛选
                    successful_factors.append((factor_expr, sharpe_ratio))
                    logger.info(
                        f"HIGH QUALITY GP FACTOR: Fitness={fitness:.4f}, Sharpe={sharpe_ratio:.4f}"
                    )

        return successful_factors

    def validate_factor_expression(self, expression):
        """验证factor表达式是否有效"""
        try:
            # 使用factor_tree验证
            init_args = ft.InitArgs(1)
            factor_tree = ft.FactorTree(init_args)
            expression = factor_tree.parse_expression(expression)
            return True, expression
        except Exception as e:
            logger.debug(f"Invalid expression {expression}: {e}")
            return False, None

    def run_custom_fitness_evolution(self, symbol="BTCUSDT"):
        """运行基于自定义适应度的因子进化"""
        logger.info("🚀 Starting CTA Factor Evolution with Custom Fitness")

        # 运行自定义适应度进化
        factors = self.evolve_factors_with_custom_fitness(
            symbol=symbol, start_month=config.start_month, end_month=config.end_month
        )

        # 报告结果
        high_quality = [f for f in factors if abs(f["sharpe_ratio"]) > 2.0]
        logger.info(f"🎉 Custom Fitness Evolution completed!")
        logger.info(f"Total successful factors: {len(factors)}")
        logger.info(f"High quality factors (|Sharpe|>2): {len(high_quality)}")

        return factors


def run_cta_custom_fitness_evolution():
    """
    运行CTA因子进化主程序 - 使用自定义适应度函数
    """
    logger.info("🚀 Starting CTA Factor Evolution with Custom Fitness Function")

    # 创建进化器
    gp_evolver = FactorTreeGPLearn(
        population_size=30,  # 较小的种群，因为每次评估都需要回测
        generations=5,  # 较少的代数，因为计算成本高
        tournament_size=5,  # 适中的竞争强度
        parsimony_coefficient=0.01,  # 偏向简单表达式
        random_state=42,
    )

    # 运行自定义适应度进化
    factors = gp_evolver.run_custom_fitness_evolution(symbol="BTCUSDT")

    logger.info("🎉 CTA Custom Fitness Evolution completed!")
    return factors


if __name__ == "__main__":
    # 运行自定义适应度方法
    run_cta_custom_fitness_evolution()
