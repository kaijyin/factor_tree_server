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

from feature_bt_ts import evaluate_factor
from load_data.trades_field_loader import get_trade_field_by_month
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

        # 缓存回测结果，避免重复计算
        self.backtest_cache = {}

        # 存储回测参数，供适应度函数使用
        self.backtest_params = {
            "symbol": "BTCUSDT",
            "start_month": config.start_month,
            "end_month": config.end_month,
            "frequency": config.frequency,
            "ret_frequency": "30m",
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
            max_samples=1.0,  # 使用全部数据进行评估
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

        def factor_sharpe_fitness(y_true, y_pred, sample_weight):
            """
            自定义适应度函数：将GP表达式转换为factor表达式，
            通过evaluate_factor回测获取Sharpe ratio作为适应度
            """
            try:
                # 获取当前正在评估的GP程序
                # 这里需要通过全局变量或其他方式获取当前程序
                current_program = getattr(
                    factor_sharpe_fitness, "current_program", None
                )

                if current_program is None:
                    return -999.0  # 返回很低的适应度

                # 将GP程序转换为factor表达式
                factor_expr = self._convert_program_to_factor(current_program)

                # 检查缓存
                cache_key = str(factor_expr)
                if cache_key in self.backtest_cache:
                    return self.backtest_cache[cache_key]

                # 验证表达式
                is_valid, parsed_expr, _ = self.validate_factor_expression(factor_expr)

                if not is_valid:
                    fitness = -999.0
                else:
                    # 进行回测
                    result = evaluate_factor(
                        symbols=[self.backtest_params["symbol"]],
                        expression=parsed_expr,
                        reason=f"GP进化因子 - 自动生成",
                        start_month=self.backtest_params["start_month"],
                        end_month=self.backtest_params["end_month"],
                        frequency=self.backtest_params["frequency"],
                        ret_frequency=self.backtest_params["ret_frequency"],
                        parallel=False,
                    )

                    if isinstance(result, dict) and "sharpe_ratio" in result:
                        sharpe = result.get("sharpe_ratio", -999)
                        # 对Sharpe ratio进行适当处理
                        if np.isnan(sharpe) or np.isinf(sharpe):
                            fitness = -999.0
                        else:
                            # 将Sharpe ratio转换为适应度（越大越好）
                            fitness = float(sharpe)
                    else:
                        fitness = -999.0

                # 缓存结果
                self.backtest_cache[cache_key] = fitness

                logger.debug(f"Factor: {factor_expr[:50]}... -> Fitness: {fitness:.4f}")
                return fitness

            except Exception as e:
                logger.error(f"Error in fitness evaluation: {e}")
                return -999.0

        # 创建gplearn的适应度对象
        custom_fitness = make_fitness(
            function=factor_sharpe_fitness,
            greater_is_better=True,  # Sharpe ratio越大越好
            wrap=False,
        )

        return custom_fitness

    def _convert_program_to_factor(self, program):
        """将GP程序转换为factor表达式"""

        program_str = str(program)

        # 函数名映射到factor_tree算子
        func_map = {
            "add": "add",
            "sub": "subtract",
            "mul": "multiply",
            "div": "divide",
            "neg": "minus",
            "abs": "abs",
            "sqrt": "sqrt",
        }

        # 执行替换
        factor_expr = program_str

        # 替换函数名
        for old_func, new_func in func_map.items():
            factor_expr = factor_expr.replace(old_func, new_func)

        return factor_expr

    def load_data(self, symbol, start_month, end_month, frequency):
        """加载训练数据"""
        logger.info(f"Loading data for {symbol} from {start_month} to {end_month}")

        df = get_trade_field_by_month(
            symbol=symbol,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
            columns=(
                self.feature_names + ["close"]
                if "close" not in self.feature_names
                else self.feature_names
            ),
        )

        # 数据预处理
        df = df.ffill().dropna()
        logger.info(f"Loaded {len(df)} rows of data")

        return df

    def prepare_features_and_targets(self, df, lookforward=1):
        """准备特征和目标变量"""
        logger.info("Preparing features and targets")

        # 保证顺序一致
        available_features = [col for col in self.feature_names]

        X = df[available_features].values

        returns = df["close"].shift(-lookforward) / df["close"] - 1
        y = returns.values

        logger.info(f"Final dataset shape: X={X.shape}, y={y.shape}")
        return X, y

    def evolve_factors_with_custom_fitness(
        self, symbol="BTCUSDT", start_month="202301", end_month="202312"
    ):
        """使用自定义适应度函数进行因子进化"""
        logger.info(f"Starting factor evolution with custom fitness for {symbol}")

        try:
            # 更新回测参数
            self.backtest_params.update(
                {"symbol": symbol, "start_month": start_month, "end_month": end_month}
            )

            # 加载数据
            df = self.load_data(symbol, start_month, end_month, config.frequency)

            # 准备特征和目标
            X, y = self.prepare_features_and_targets(df, lookforward=5)

            if len(X) == 0:
                logger.error("No valid data after preprocessing")
                return []

            def custom_fitness_map(individual, X, y, sample_weight):
                """自定义适应度映射函数"""
                # 设置当前程序
                setattr(self.custom_fitness.function, "current_program", individual)
                # 调用自定义适应度函数
                return self.custom_fitness.function(y, None, sample_weight)

            # 替换适应度函数
            self.est_gp._fitness_map = custom_fitness_map

            logger.info(f"Starting GP evolution with {len(X)} samples")

            # 训练GP模型，使用自定义适应度
            self.est_gp.fit(X, y)

            logger.info("GP evolution completed")

            # 获取最佳个体
            successful_factors = self._extract_best_factors(
                symbol, start_month, end_month
            )

            return successful_factors

        except Exception as e:
            logger.error(f"Error in evolve_factors_with_custom_fitness: {e}")
            return []

    def _extract_best_factors(self, symbol, start_month, end_month):
        """从GP结果中提取最佳因子"""
        logger.info("Extracting best factors from GP evolution")

        successful_factors = []

        # 从hall of fame中获取最佳个体
        if hasattr(self.est_gp, "_programs") and self.est_gp._programs:

            # 收集所有个体及其适应度
            all_individuals = []

            for generation in self.est_gp._programs:
                for individual in generation:
                    if individual is not None:
                        # 获取适应度
                        if hasattr(individual, "fitness_"):
                            fitness = individual.fitness_
                            if fitness:
                                all_individuals.append((individual, fitness))

            # 按适应度排序
            all_individuals.sort(key=lambda x: x[1], reverse=True)

            # 选择前10个最佳个体
            best_individuals = all_individuals[:10]

            logger.info(f"Found {len(best_individuals)} high-quality individuals")

            for i, (individual, fitness) in enumerate(best_individuals):
                try:
                    # 转换为factor表达式
                    factor_expr = self._convert_program_to_factor(individual)

                    # 验证表达式
                    is_valid, parsed_expr, _ = self.validate_factor_expression(
                        factor_expr
                    )

                    if is_valid:
                        logger.info(
                            f"Best factor {i+1}: Fitness={fitness:.4f}, Expr: {parsed_expr[:50]}..."
                        )

                        # 进行完整回测以获取详细结果
                        result = evaluate_factor(
                            symbols=[symbol],
                            expression=parsed_expr,
                            reason=f"GP进化最佳因子 #{i+1} - 适应度={fitness:.4f}",
                            start_month=start_month,
                            end_month=end_month,
                            frequency=config.frequency,
                            ret_frequency="30m",
                            parallel=False,
                        )

                        if isinstance(result, dict) and "sharpe_ratio" in result:
                            sharpe = result.get("sharpe_ratio", 0)
                            sortino = result.get("sortino_ratio", 0)
                            bps_return = result.get("bps_return", 0)

                            logger.info(
                                f"Factor {i+1} - Fitness: {fitness:.4f}, Sharpe: {sharpe:.4f}, BPS: {bps_return:.4f}"
                            )

                            if abs(sharpe) > 1.0:  # 质量筛选
                                successful_factors.append(
                                    {
                                        "expression": parsed_expr,
                                        "fitness": fitness,
                                        "sharpe_ratio": sharpe,
                                        "sortino_ratio": sortino,
                                        "bps_return": bps_return,
                                        "result": result,
                                    }
                                )
                                logger.info(
                                    f"✅ HIGH QUALITY GP FACTOR: Fitness={fitness:.4f}, Sharpe={sharpe:.4f}"
                                )

                except Exception as e:
                    logger.error(f"Error processing individual {i+1}: {e}")
                    continue

        return successful_factors

    def validate_factor_expression(self, expression):
        """验证factor表达式是否有效"""
        try:
            # 使用factor_tree验证
            init_args = ft.InitArgs(1)
            factor_tree = ft.FactorTree(init_args)
            factor_tree.create_tree(expression)
            return True, expression, []
        except Exception as e:
            logger.debug(f"Invalid expression {expression}: {e}")
            return False, None, None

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
