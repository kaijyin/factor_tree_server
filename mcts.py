#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCTS自动因子挖掘程序
使用蒙特卡洛树搜索自动生成和优化CTA因子表达式
评价指标：sharpe_ratio
"""

from __future__ import annotations

import random
import math
import time
import json
import logging
from dataclasses import dataclass
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
from feature_bt_ts import evaluate_timeseries_factor
from util.helper import parse_expression
import config


logger = logging.getLogger(__name__)


@dataclass
class FactorNode:
    """因子表达式节点"""

    expression: str  # 因子表达式字符串
    sharpe_ratio: float | None = None  # 该节点对应因子的夏普比率
    visits: int = 0  # 该节点被访问的次数
    total_reward: float = 0.0  # 该节点累计获得的奖励（如夏普比率之和）
    children: list["FactorNode"] | None = None  # 子节点列表
    parent: "FactorNode" | None = None  # 父节点引用

    def __post_init__(self):
        if self.children is None:
            self.children = []

    def ucb_score(self, exploration_weight: float = 1.414) -> float:
        """计算UCB分数"""
        if self.visits == 0:
            return float("inf")

        exploitation = self.total_reward / self.visits
        exploration = exploration_weight * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration

    def add_child(self, child: "FactorNode") -> None:
        """添加子节点"""
        child.parent = self
        self.children.append(child)

    def is_fully_expanded(self, max_children: int = 10) -> bool:
        """判断节点是否已完全扩展"""
        return len(self.children) >= max_children

    def best_child(self) -> "FactorNode":
        """选择最佳子节点"""
        if not self.children:
            return None
        return max(self.children, key=lambda c: c.ucb_score())

    def update(self, reward: float) -> None:
        """更新节点统计信息"""
        self.visits += 1
        self.total_reward += reward


class FactorGenerator:
    """因子表达式生成器"""

    def __init__(self):
        # TODO:把其他的算子和字段都添加进来
        # 基础字段
        self.base_fields = [
            # "@open",
            # "@high",
            # "@low",
            "@close",
            "@volume",
            "@amount",
            "@count",
            # "@buy_cnt",
            # "@sell_cnt",
            # "@buy_vol",
            # "@sell_vol",
            # "@buy_amt",
            # "@sell_amt",
            # "@vwap",
            # "@twap",
            # "@vol_mean",
            # "@vol_std",
            # "@vol_cv",
            "@pv_corr",
            "@p_acorr",
            "@amt_imb",
            "@vol_imb",
            "@cnt_imb",
            # "@pin",
            # "@hl_spread_pct",
            "@ret_oc",
            "@ret_rv",
            # "@itv_mean",
            # "@itv_std",
            # "@tps",
            # "@amihud_illq",
            # "@p_impact",
            # "@large_amt_imb",
            # "@huge_amt_imb",
            # "@large_cnt_imb",
            # "@huge_cnt_imb",
            # "@large_vol_imb",
            # "@huge_vol_imb",
            # "@small_cnt_imb",
            # "@small_vol_imb",
        ]
        field_map = {
            "@vwap_ret_5": "ts_ret(ts_wmean(@close,@volume,5),5)",
            "@vwap_ret_10": "ts_ret(ts_wmean(@close,@volume,10),10)",
            "@vwap_ret_30": "ts_ret(ts_wmean(@close,@volume,30),30)",
            "@vwap_ret_60": "ts_ret(ts_wmean(@close,@volume,60),60)",
            "@vwap_ret_120": "ts_ret(ts_wmean(@close,@volume,120),120)",
            "@vwap_pos_5": "@close/ts_wmean(@close,@volume,5)-1",
            "@vwap_pos_10": "@close/ts_wmean(@close,@volume,10)-1",
            "@vwap_pos_30": "@close/ts_wmean(@close,@volume,30)-1",
            "@vwap_pos_60": "@close/ts_wmean(@close,@volume,60)-1",
            "@vwap_pos_120": "@close/ts_wmean(@close,@volume,120)-1",
            "@maxp_pos_5": "@close/ts_max(@high,5)",
            "@maxp_pos_10": "@close/ts_max(@high,10)",
            "@maxp_pos_30": "@close/ts_max(@high,30)",
            "@maxp_pos_60": "@close/ts_max(@high,60)",
            "@maxp_pos_120": "@close/ts_max(@high,120)",
            "@minp_pos_5": "ts_min(@low,5)/@close",
            "@minp_pos_10": "ts_min(@low,10)/@close",
            "@minp_pos_30": "ts_min(@low,30)/@close",
            "@minp_pos_60": "ts_min(@low,60)/@close",
            "@minp_pos_120": "ts_min(@low,120)/@close",
            "@price_ret_5": "ts_ret(@close,5)",
            "@price_ret_10": "ts_ret(@close,10)",
            "@price_ret_30": "ts_ret(@close,30)",
            "@price_ret_60": "ts_ret(@close,60)",
            "@price_ret_120": "ts_ret(@close,120)",
            "@price_mom_5": "@close/ts_mean(@close,5) -1",
            "@price_mom_10": "ts_mean(@close,5)/ts_mean(@close,10) -1",
            "@price_mom_30": "ts_mean(@close,10)/ts_mean(@close,30) -1",
            "@price_mom_60": "ts_mean(@close,30)/ts_mean(@close,60) -1",
            "@price_mom_120": "ts_mean(@close,60)/ts_mean(@close,120) -1",
            "@cnt_imb_5": "imbalance(ts_sum(@buy_cnt,5),ts_sum(@sell_cnt,5))",
            "@cnt_imb_10": "imbalance(ts_sum(@buy_cnt,10),ts_sum(@sell_cnt,10))",
            "@cnt_imb_30": "imbalance(ts_sum(@buy_cnt,30),ts_sum(@sell_cnt,30))",
            "@cnt_imb_60": "imbalance(ts_sum(@buy_cnt,60),ts_sum(@sell_cnt,60))",
            "@cnt_imb_120": "imbalance(ts_sum(@buy_cnt,120),ts_sum(@sell_cnt,120))",
            "@amt_imb_5": "imbalance(ts_sum(@buy_amt,5),ts_sum(@sell_amt,5))",
            "@amt_imb_10": "imbalance(ts_sum(@buy_amt,10),ts_sum(@sell_amt,10))",
            "@amt_imb_30": "imbalance(ts_sum(@buy_amt,30),ts_sum(@sell_amt,30))",
            "@amt_imb_60": "imbalance(ts_sum(@buy_amt,60),ts_sum(@sell_amt,60))",
            "@amt_imb_120": "imbalance(ts_sum(@buy_amt,120),ts_sum(@sell_amt,120))",
            "@large_amt_imb_5": "imbalance(ts_sum(@large_buy_amt,5),ts_sum(@large_sell_amt,5))",
            "@large_amt_imb_10": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,10),ts_sum(@large_sell_amt+@huge_sell_amt,10))",
            "@large_amt_imb_30": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,30),ts_sum(@large_sell_amt+@huge_sell_amt,30))",
            "@large_amt_imb_60": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,60),ts_sum(@large_sell_amt+@huge_sell_amt,60))",
            "@large_amt_imb_120": "imbalance(ts_sum(@large_buy_amt+@huge_buy_amt,120),ts_sum(@large_sell_amt+@huge_sell_amt,120))",
            "@huge_amt_imb_5": "imbalance(ts_sum(@huge_buy_amt,5),ts_sum(@huge_sell_amt,5))",
            "@huge_amt_imb_10": "imbalance(ts_sum(@huge_buy_amt,10),ts_sum(@huge_sell_amt,10))",
            "@huge_amt_imb_30": "imbalance(ts_sum(@huge_buy_amt,30),ts_sum(@huge_sell_amt,30))",
            "@huge_amt_imb_60": "imbalance(ts_sum(@huge_buy_amt,60),ts_sum(@huge_sell_amt,60))",
            "@huge_amt_imb_120": "imbalance(ts_sum(@huge_buy_amt,120),ts_sum(@huge_sell_amt,120))",
            "@large_cnt_rt_5": "ts_sum(@large_cnt+@huge_cnt,5)/ts_sum(@count,5)",
            "@large_cnt_rt_10": "ts_sum(@large_cnt+@huge_cnt,10)/ts_sum(@count,10)",
            "@large_cnt_rt_30": "ts_sum(@large_cnt+@huge_cnt,30)/ts_sum(@count,30)",
            "@large_cnt_rt_60": "ts_sum(@large_cnt+@huge_cnt,60)/ts_sum(@count,60)",
            "@large_cnt_rt_120": "ts_sum(@large_cnt+@huge_cnt,120)/ts_sum(@count,120)",
            "@large_cnt_rt_mom_5": "@large_cnt_rt/@large_cnt_rt_5 -1",
            "@large_cnt_rt_mom_10": "@large_cnt_rt_5/@large_cnt_rt_10 -1",
            "@large_cnt_rt_mom_30": "@large_cnt_rt_10/@large_cnt_rt_30 -1",
            "@large_cnt_rt_mom_60": "@large_cnt_rt_30/@large_cnt_rt_60 -1",
            "@large_small_cnt_imbb_5": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),5)",
            "@large_small_cnt_imbb_10": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),10)",
            "@large_small_cnt_imbb_30": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),30)",
            "@large_small_cnt_imbb_60": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),60)",
            "@large_small_cnt_imbb_120": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),120)",
            "@large_small_vol_imbb_5": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),5)",
            "@large_small_vol_imbb_10": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),10)",
            "@large_small_vol_imbb_30": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),30)",
            "@large_small_vol_imbb_60": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),60)",
            "@large_small_vol_imbb_120": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),120)",
            "@amt_cnt_imbb_5": "ts_mean(imbalance(@amt_imb,cnt_imb),5)",
            "@amt_cnt_imbb_10": "ts_mean(imbalance(@amt_imb,cnt_imb),10)",
            "@amt_cnt_imbb_30": "ts_mean(imbalance(@amt_imb,cnt_imb),30)",
            "@amt_cnt_imbb_60": "ts_mean(imbalance(@amt_imb,cnt_imb),60)",
            "@amt_cnt_imbb_120": "ts_mean(imbalance(@amt_imb,cnt_imb),120)",
            "@ret_rv_5": "ts_mean(@ret_rv,5)",
            "@ret_rv_10": "ts_mean(@ret_rv,10)",
            "@ret_rv_30": "ts_mean(@ret_rv,30)",
            "@ret_rv_60": "ts_mean(@ret_rv,60)",
            "@ret_rv_120": "ts_mean(@ret_rv,120)",
            "@ret_rv_mom_5": "@ret_rv/@ret_rv_5-1",
            "@ret_rv_mom_10": "@ret_rv_5/@ret_rv_10-1",
            "@ret_rv_mom_30": "@ret_rv_10/@ret_rv_30-1",
            "@ret_rv_mom_60": "@ret_rv_30/@ret_rv_60-1",
            "@ret_rv_mom_120": "@ret_rv_60/@ret_rv_120-1",
        }

        self.base_fields.extend(list(field_map.keys()))

        # 时序算子（单参数）
        self.ts_operators_1 = [
            "ts_mean",
            "ts_ema",
            "ts_std",
            "ts_sum",
            "ts_max",
            "ts_min",
            "ts_rank",
            "ts_zscore",
            "ts_mom",
            "ts_ret",
            "ts_delay",
            "ts_rsi",
            "ts_skew",
            "ts_kurt",
            "ts_accelerate",
            "ts_demean",
            "ts_minmax",
            "ts_rms",
            "ts_concent",
            "ts_autocorr",
        ]

        # 时序算子（双参数）
        self.ts_operators_2 = [
            "ts_corr",
            "ts_wmean",
            "ts_wstd",
            # "ts_rankcorr",
        ]

        # 元素级操作
        self.element_ops = [
            # "+", "-",不需要加减，会导致量纲的不一致
            "*",
            "/",
        ]
        self.unary_ops = ["sign", "log1p", "minus", "relu"]
        self.conditional_ops = [
            "if",
            "greater",
            # "less"
        ]

        # 允许的窗口大小
        self.windows = [5, 10, 20, 30, 60, 120, 240]

        # 预测周期
        self.ret_frequencies = ["5m", "10m", "20m", "30m"]

    def generate_random_factor(self, complexity: int = 2) -> str:
        """生成随机因子表达式"""
        if complexity == 0 or random.random() < 0.1:
            return random.choice(self.base_fields)

        choice_weight = {
            "ts_single": 6,
            "ts_double": 2,
            "element": 1,
            "unary": 1,
            #  "conditional"
        }
        operation_type = random.choices(
            list(choice_weight.keys()),
            weights=list(choice_weight.values()),
            k=1,
        )

        if operation_type == "ts_single":
            operator = random.choice(self.ts_operators_1)
            field = self.generate_random_factor(complexity - 1)
            window = random.choice(self.windows)
            return f"{operator}({field}, {window})"

        elif operation_type == "ts_double":
            operator = random.choice(self.ts_operators_2)
            field1 = self.generate_random_factor(complexity - 1)
            field2 = self.generate_random_factor(complexity - 1)
            window = random.choice(self.windows)
            return f"{operator}({field1}, {field2}, {window})"

        elif operation_type == "element":
            op = random.choice(self.element_ops)
            left = self.generate_random_factor(complexity - 1)
            right = self.generate_random_factor(complexity - 1)
            return f"({left} {op} {right})"

        elif operation_type == "unary":
            op = random.choice(self.unary_ops)
            operand = self.generate_random_factor(complexity - 1)
            return f"{op}({operand})"

        elif operation_type == "conditional":
            if random.choice(["if", "compare"]) == "if":
                condition = self.generate_random_factor(complexity - 1)
                true_val = self.generate_random_factor(complexity - 1)
                false_val = self.generate_random_factor(complexity - 1)
                return f"if({condition} > 0, {true_val}, {false_val})"
            else:
                op = random.choice(["greater", "less"])
                left = self.generate_random_factor(complexity - 1)
                right = self.generate_random_factor(complexity - 1)
                return f"{op}({left}, {right})"

        return random.choice(self.base_fields)

    def mutate_factor(self, expression: str) -> str:
        """对因子表达式进行变异"""
        choice_weight = {
            "field": 1,
            "window": 2,
            "operator": 1,
            "structure": 4,
        }
        mutation_type = random.choices(
            list(choice_weight.keys()),
            weights=list(choice_weight.values()),
            k=1,
        )

        if mutation_type == "field":
            # 替换基础字段
            for field in self.base_fields:
                if field in expression:
                    new_field = random.choice(self.base_fields)
                    if field != new_field:
                        return expression.replace(field, new_field, 1)

        elif mutation_type == "window":
            # 替换窗口参数
            import re

            window_pattern = r", (\d+)\)"
            matches = re.findall(window_pattern, expression)
            if matches:
                old_window = random.choice(matches)
                new_window = random.choice(self.windows)
                return expression.replace(f", {old_window})", f", {new_window})", 1)

        elif mutation_type == "operator":
            # 替换算子
            for op in self.ts_operators_1:
                if op in expression:
                    new_op = random.choice(self.ts_operators_1)
                    if op != new_op:
                        return expression.replace(op, new_op, 1)

        elif mutation_type == "structure":
            # 结构性变异：添加运算
            if random.random() < 0.5:
                # 包装在时序算子中
                operator = random.choice(self.ts_operators_1)
                window = random.choice(self.windows)
                return f"{operator}({expression}, {window})"
            else:
                # 与另一个表达式组合
                other = self.generate_random_factor(1)
                op = random.choice(self.element_ops)
                return f"({expression} {op} {other})"

        return expression

    def crossover_factors(self, expr1: str, expr2: str) -> str:
        """因子表达式交叉"""
        # 简单的子表达式交换
        if random.random() < 0.5:
            # 从expr1中随机选择一个子表达式
            parts1 = self._extract_subexpressions(expr1)
            parts2 = self._extract_subexpressions(expr2)

            if parts1 and parts2:
                part1 = random.choice(parts1)
                part2 = random.choice(parts2)
                return expr1.replace(part1, part2, 1)

        # 算术组合
        op = random.choice(self.element_ops)
        return f"({expr1} {op} {expr2})"

    def _extract_subexpressions(self, expression: str) -> list[str]:
        """提取子表达式"""
        subexpressions = []

        # 提取基础字段
        for field in self.base_fields:
            if field in expression:
                subexpressions.append(field)

        # 提取函数调用
        import re

        func_pattern = r"[a-zA-Z_]+\([^)]+\)"
        matches = re.findall(func_pattern, expression)
        subexpressions.extend(matches)

        return subexpressions


class FactorEvaluator:
    """因子评估器"""

    def __init__(self, use_real_evaluation: bool = False):
        self.evaluation_cache = {}
        self.use_real_evaluation = use_real_evaluation

    def evaluate_factor(self, expression: str, ret_frequency: str = "30m") -> float:
        """评估因子表达式，返回sharpe_ratio"""
        logger.info(f"评估因子: {expression}")
        cache_key = f"{expression}_{ret_frequency}"

        if cache_key in self.evaluation_cache:
            return self.evaluation_cache[cache_key]
        origin_expression = expression
        parse_result = parse_expression(expression)
        expression = parse_result["parse_expression"]
        if expression == "":
            logger.error(f"parse_expression failed. error:{parse_result['error']}")
            return 0.0
        try:

            if self.use_real_evaluation:
                sharpe_ratio = self._real_evaluate(origin_expression, ret_frequency)
            else:
                sharpe_ratio = self._mock_evaluate(origin_expression)

            abs_sharpe_ratio = abs(sharpe_ratio)

            self.evaluation_cache[cache_key] = abs_sharpe_ratio
            logger.info(
                f"因子评估结果 - 表达式: {expression}, Sharpe: {sharpe_ratio:.4f}"
            )

            return abs_sharpe_ratio

        except Exception as e:
            logger.error(f"评估因子失败: {expression}, 错误: {str(e)}")
            return 0.0  # 给予惩罚分数

    def _real_evaluate(self, expression: str, ret_frequency: str) -> float:
        """真实因子评估（集成MCP工具）"""
        try:
            logger.info(f"开始真实评估因子: {expression}")

            result = evaluate_timeseries_factor(
                symbols=config.symbols,
                expression=expression,
                reason=f"MCTS",
                start_month=config.factor_start_month,
                end_month=config.factor_end_month,
                frequency=config.frequency,
                reb_frequency=config.reb_frequency,
                ret_frequency=ret_frequency,
                parallel=False,
            )

            sharpe_ratio = result.get("sharpe_ratio", 0.0)

            return float(sharpe_ratio)

        except Exception as e:
            logger.error(f"真实评估失败: {str(e)}")
            return self._mock_evaluate(expression)

    def _mock_evaluate(self, expression: str) -> float:
        """模拟评估函数（用于快速测试和算法开发）

        这个函数基于一些启发式规则来估计因子的可能表现，
        主要用于快速迭代和算法调试，不能替代真实回测。
        """

        score = 0.0

        # 1. 复杂度评分 - 鼓励适中复杂度
        complexity = expression.count("(") + expression.count("ts_")
        if 2 <= complexity <= 5:
            score += 2.0  # 最佳复杂度
        elif complexity == 1:
            score += 0.5  # 太简单
        elif complexity > 8:
            score -= 3.0  # 过于复杂，可能过拟合

        # 2. 高价值字段评分 - 奖励使用信息量大的字段
        high_value_fields = {
            "@amt_imb": 1.5,  # 资金流不平衡
            "@vol_imb": 1.5,  # 成交量不平衡
            "@cnt_imb": 1.2,  # 笔数不平衡
            "@large_amt_imb": 2.0,  # 大单不平衡
            "@huge_amt_imb": 2.0,  # 超大单不平衡
            "@pin": 1.8,  # 知情交易概率
            "@pv_corr": 1.3,  # 量价相关性
            "@p_acorr": 1.1,  # 价格自相关
        }

        for field, weight in high_value_fields.items():
            if field in expression:
                score += weight

        # 3. 优质算子评分 - 奖励使用有效的技术分析算子
        good_operators = {
            "ts_corr": 1.5,  # 相关系数
            "ts_autocorr": 1.2,  # 自相关
            "ts_rsi": 1.0,  # RSI指标
            "ts_zscore": 1.1,  # Z分数标准化
            "ts_rank": 1.0,  # 排名
            "ts_mom": 0.8,  # 动量
            "ts_ema": 0.7,  # 指数移动平均
        }

        for op, weight in good_operators.items():
            if op in expression:
                score += weight

        # 4. 组合因子奖励 - 鼓励多因子融合
        operators = ["+", "-", "*", "/"]
        combo_count = sum(1 for op in operators if op in expression)
        if combo_count >= 1:
            score += 0.8
        if combo_count >= 2:
            score += 0.5  # 额外奖励

        # 5. 惩罚过于简单的因子
        if expression.count("@") == 1 and expression.count("ts_") == 0:
            score -= 2.0  # 纯字段因子通常效果不好

        # 6. 奖励使用不同窗口的组合
        import re

        windows = re.findall(r", (\d+)\)", expression)
        if len(set(windows)) > 1:
            score += 0.6  # 多窗口组合

        # 7. 添加随机性模拟市场噪音和未知因素
        noise = random.normalvariate(0, 0.8)
        score += noise

        return score


class MCTSFactorMiner:
    """基于MCTS的因子挖掘器"""

    def __init__(
        self,
        exploration_weight: float = 1.414,  # 探索权重，数值越大越偏向探索新分支，越小越偏向利用已知高分支
        max_iterations: int = 1000,  # 最大迭代次数，数值越大搜索越充分但耗时越长
        use_real_evaluation: bool = False,  # 是否使用真实回测评估因子，True为真实评估，False为快速近似
    ):
        self.exploration_weight = exploration_weight
        self.max_iterations = max_iterations
        self.generator = FactorGenerator()
        self.evaluator = FactorEvaluator(use_real_evaluation=use_real_evaluation)
        self.root = None
        self.best_factors = []

    def search(self, initial_expression: str = None) -> list[dict]:
        """执行MCTS搜索"""
        logger.info("开始MCTS因子挖掘...")

        # 初始化根节点
        if initial_expression is None:
            initial_expression = self.generator.generate_random_factor(2)

        self.root = FactorNode(expression=initial_expression)
        self.root.sharpe_ratio = self.evaluator.evaluate_factor(initial_expression)

        start_time = time.time()

        for iteration in range(self.max_iterations):
            if iteration % 50 == 0:
                logger.info(f"MCTS迭代进度: {iteration}/{self.max_iterations}")

            # MCTS四个步骤
            leaf = self._select(self.root)
            child = self._expand(leaf)
            reward = self._simulate(child)
            self._backpropagate(child, reward)

            # 更新最佳因子列表
            self._update_best_factors(child)

        end_time = time.time()
        logger.info(f"MCTS搜索完成，用时: {end_time - start_time:.2f}秒")

        return self._get_results()

    def _select(self, node: FactorNode) -> FactorNode:
        """选择阶段：从根节点到叶节点"""
        while not self._is_terminal(node) and node.is_fully_expanded():
            node = node.best_child()
        return node

    def _expand(self, node: FactorNode) -> FactorNode:
        """扩展阶段：添加新的子节点"""
        if self._is_terminal(node):
            return node
        # TODO:添加生成新的因子表达式的方式
        # 生成新的因子表达式
        expansion_type = random.choice(["mutate", "crossover", "random"])

        if expansion_type == "mutate":
            new_expression = self.generator.mutate_factor(node.expression)
        elif expansion_type == "crossover" and len(self.best_factors) > 0:
            partner = random.choice(self.best_factors)
            new_expression = self.generator.crossover_factors(
                node.expression, partner["expression"]
            )
        else:
            new_expression = self.generator.generate_random_factor(random.randint(1, 3))

        # 创建新子节点
        child = FactorNode(expression=new_expression)
        node.add_child(child)

        return child

    def _simulate(self, node: FactorNode) -> float:
        """模拟阶段：评估节点"""
        if node.sharpe_ratio is None:
            ret_frequency_weight = {
                "5m": 1,
                "10m": 2,
                "20m": 2,
                "30m": 4,
            }
            ret_frequency = random.choices(
                list(ret_frequency_weight.keys()),
                weights=list(ret_frequency_weight.values()),
                k=1,
            )
            node.sharpe_ratio = self.evaluator.evaluate_factor(
                node.expression, ret_frequency
            )

        # 将sharpe_ratio转换为奖励信号
        # 使用sigmoid函数将sharpe映射到[0,1]区间
        reward = 1 / (1 + math.exp(-node.sharpe_ratio))

        return reward

    def _backpropagate(self, node: FactorNode, reward: float) -> None:
        """反向传播阶段：更新路径上所有节点"""
        while node is not None:
            node.update(reward)
            node = node.parent

    def _is_terminal(self, node: FactorNode) -> bool:
        """判断是否为终端节点"""
        # 限制表达式复杂度
        complexity = node.expression.count("(") + node.expression.count("ts_")
        return complexity > 8

    def _update_best_factors(self, node: FactorNode) -> None:
        """更新最佳因子列表"""
        if (
            node.sharpe_ratio is not None and node.sharpe_ratio > 1.0
        ):  # sharpe > 1.0的因子
            factor_info = {
                "expression": node.expression,
                "sharpe_ratio": node.sharpe_ratio,
                "visits": node.visits,
                "avg_reward": node.total_reward / max(node.visits, 1),
            }
            # 检查是否已存在
            exists = any(f["expression"] == node.expression for f in self.best_factors)
            if not exists:
                self.best_factors.append(factor_info)

                # 保持最佳因子列表大小
                self.best_factors.sort(key=lambda x: x["sharpe_ratio"], reverse=True)
                if len(self.best_factors) > 20:
                    self.best_factors = self.best_factors[:20]

    def _get_results(self) -> list[dict]:
        """获取搜索结果"""
        # 收集所有评估过的因子
        all_factors = []
        self._collect_factors(self.root, all_factors)

        # 按sharpe_ratio排序
        all_factors.sort(
            key=lambda x: x.get("sharpe_ratio", -float("inf")), reverse=True
        )

        logger.info(f"总共评估了 {len(all_factors)} 个因子")
        logger.info(f"发现 {len(self.best_factors)} 个优质因子 (sharpe > 1.0)")

        return all_factors[:50]  # 返回前50个因子

    def _collect_factors(self, node: FactorNode, factors: list[dict]) -> None:
        """递归收集所有因子"""
        if node.sharpe_ratio is not None:
            factors.append(
                {
                    "expression": node.expression,
                    "sharpe_ratio": node.sharpe_ratio,
                    "visits": node.visits,
                    "avg_reward": node.total_reward / max(node.visits, 1),
                }
            )

        for child in node.children:
            self._collect_factors(child, factors)


def save_results(results: list[dict], filename: str = "mcts_factors.json") -> None:
    """保存结果到文件"""
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"结果已保存到 {filename}")


def search_single_seed(seed_info: tuple) -> list[dict]:
    """搜索单个种子因子的函数，用于并行处理"""
    seed, seed_index, total_seeds = seed_info

    try:
        logger.info(f"开始搜索种子 {seed_index+1}/{total_seeds}: {seed}")

        # 创建MCTS挖掘器
        miner = MCTSFactorMiner(
            exploration_weight=1.414,
            max_iterations=100,
            use_real_evaluation=True,
        )

        # 执行搜索
        results = miner.search(initial_expression=seed)

        # 为每个结果添加种子信息
        for result in results:
            result["seed_expression"] = seed
            result["seed_index"] = seed_index

        logger.info(
            f"完成搜索种子 {seed_index+1}/{total_seeds}: {seed}, 找到 {len(results)} 个因子"
        )
        return results

    except Exception as e:
        logger.error(f"搜索种子 {seed} 时出错: {str(e)}")
        return []


def filter_factors(factors: list[str], factor_info: dict) -> list[str]:
    from model.util.model_dataloader import FactorDataLoader

    # 加载数据
    data_loader = FactorDataLoader(
        start_month=config.train_start_month,
        end_month=config.train_end_month,
        frequency=config.frequency,
        train_symbols=config.train_symbols,
    )

    factors_to_use = data_loader.filter_factors(
        factors_to_use=factors,
        factor_info=factor_info,
        normalize_features=True,
        filter_method="hierarchical_clustering",
        filter_params={"n_clusters": 30, "linkage_method": "average"},
    )

    return factors_to_use


def run_mcts_example():
    """运行MCTS因子挖掘示例"""
    start_time = time.time()
    logger.info("开始并行MCTS因子挖掘")

    saved_factors_df = pd.read_csv(config.saved_factors)

    seed_factors = saved_factors_df["expression"].tolist()
    # sharpe在3到5之间的因子
    sharpe_down = 2
    sharpe_up = 5
    seed_factors = [
        factor
        for factor in seed_factors
        if saved_factors_df[saved_factors_df["expression"] == factor][
            "sharpe_ratio"
        ].iloc[0]
        > sharpe_down
    ]
    seed_factors = [
        factor
        for factor in seed_factors
        if saved_factors_df[saved_factors_df["expression"] == factor][
            "sharpe_ratio"
        ].iloc[0]
        < sharpe_up
    ]
    factor_info = {
        factor: {
            "sharpe_ratio": saved_factors_df[saved_factors_df["expression"] == factor][
                "sharpe_ratio"
            ].iloc[0]
        }
        for factor in seed_factors
    }
    # seed_factors = filter_factors(seed_factors, factor_info)

    logger.info(f"过滤后种子因子数量: {len(seed_factors)}, 因子: {seed_factors}")

    all_results = []

    # 准备并行处理的参数
    seed_tasks = [(seed, i, len(seed_factors)) for i, seed in enumerate(seed_factors)]

    logger.info(
        f"使用 {config.max_workers} 个进程并行搜索 {len(seed_factors)} 个种子因子"
    )

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有任务
        future_to_seed = {
            executor.submit(search_single_seed, task): task[0] for task in seed_tasks
        }

        # 收集结果
        for future in as_completed(future_to_seed):
            seed = future_to_seed[future]
            try:
                results = future.result()
                all_results.extend(results)
                logger.info(f"种子 {seed} 搜索完成，获得 {len(results)} 个结果")
            except Exception as e:
                logger.error(f"种子 {seed} 搜索失败: {str(e)}")

    # 去重并排序，保留种子信息
    unique_results = {}
    for result in all_results:
        expr = result["expression"]
        if expr not in unique_results or result.get(
            "sharpe_ratio", -float("inf")
        ) > unique_results[expr].get("sharpe_ratio", -float("inf")):
            unique_results[expr] = result

    final_results = list(unique_results.values())
    final_results.sort(key=lambda x: x.get("sharpe_ratio", -float("inf")), reverse=True)

    # 统计种子贡献分布
    seed_contribution = {}
    for result in final_results:
        seed_expr = result.get("seed_expression", "Unknown")
        if seed_expr not in seed_contribution:
            seed_contribution[seed_expr] = []
        seed_contribution[seed_expr].append(result)

    # 统计执行时间
    end_time = time.time()
    total_time = end_time - start_time

    # 保存结果，包含种子信息汇总
    result_with_summary = {
        "summary": {
            "total_seeds": len(seed_factors),
            "total_factors_found": len(all_results),
            "unique_factors": len(final_results),
            "execution_time_seconds": total_time,
            "seed_contribution": {
                seed: len(contribs) for seed, contribs in seed_contribution.items()
            },
        },
        "factors": final_results,
    }
    save_results(result_with_summary, "mcts_mcp_factors.json")

    logger.info(f"并行MCTS因子挖掘完成!")
    logger.info(f"总执行时间: {total_time:.2f}秒")
    logger.info(f"处理了 {len(seed_factors)} 个种子因子")
    logger.info(f"找到 {len(all_results)} 个原始因子")
    logger.info(f"去重后保留 {len(final_results)} 个唯一因子")

    # 显示种子贡献统计
    logger.info("\n=== 种子贡献统计 ===")
    for seed_expr, contributions in sorted(
        seed_contribution.items(), key=lambda x: len(x[1]), reverse=True
    ):
        count = len(contributions)
        best_sharpe = max(c.get("sharpe_ratio", -float("inf")) for c in contributions)
        # 截取种子表达式显示（避免过长）
        display_seed = seed_expr[:50] + "..." if len(seed_expr) > 50 else seed_expr
        logger.info(f"  {display_seed}: {count} 个因子, 最佳Sharpe={best_sharpe:.4f}")

    if len(final_results) > 0:
        best_sharpe = final_results[0].get("sharpe_ratio", "N/A")
        best_seed = final_results[0].get("seed_expression", "Unknown")
        logger.info(f"\n最佳因子Sharpe: {best_sharpe}")
        logger.info(
            f"最佳因子来源种子: {best_seed[:50]}{'...' if len(best_seed) > 50 else ''}"
        )

    return final_results


if __name__ == "__main__":
    run_mcts_example()
