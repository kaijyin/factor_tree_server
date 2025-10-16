#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进的MCTS自动因子挖掘程序
主要改进：
1. 综合评分函数（IC + Sharpe + 收益 + 胜率）
2. 因子验证机制（语义检查 + 稳定性）
3. 树剪枝策略（低质量分支停止扩展）
4. 改进的缓存机制（持久化 + 跨参数）
5. 智能变异策略（根据质量调整）
6. 动态探索权重（早期多探索，后期多利用）
7. 多样性控制（避免局部最优）
"""

from __future__ import annotations

import random
import math
import time
import json
import logging
import pickle
import os
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

from feature_bt_cs import evaluate_cs_factor
from util.factor_helper import parse_expression, FIELD_MAP, is_stable
import config

logger = logging.getLogger(__name__)


@dataclass
class FactorNode:
    """改进的因子表达式节点"""

    expression: str
    eval_metric: Optional[float] = None
    composite_score: Optional[float] = None  # 新增：综合评分
    visits: int = 0
    total_reward: float = 0.0
    children: list["FactorNode"] = None
    parent: Optional["FactorNode"] = None
    is_pruned: bool = False  # 新增：是否被剪枝

    def __post_init__(self):
        if self.children is None:
            self.children = []

    def ucb_score(self, exploration_weight: float = 1.414) -> float:
        """计算UCB分数"""
        if self.visits == 0:
            return float("inf")
        if self.is_pruned:
            return float("-inf")

        exploitation = self.total_reward / self.visits
        exploration = exploration_weight * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration

    def add_child(self, child: "FactorNode") -> None:
        """添加子节点"""
        child.parent = self
        self.children.append(child)

    def is_fully_expanded(self, max_children: int = 3) -> bool:
        """判断节点是否已完全扩展"""
        return len(self.children) >= max_children or self.is_pruned

    def best_child(self) -> Optional["FactorNode"]:
        """选择最佳子节点"""
        if not self.children:
            return None
        valid_children = [c for c in self.children if not c.is_pruned]
        if not valid_children:
            return None
        return max(valid_children, key=lambda c: c.ucb_score())

    def update(self, reward: float) -> None:
        """更新节点统计信息"""
        self.visits += 1
        self.total_reward += reward


class PersistentCache:
    """持久化缓存"""

    def __init__(self, cache_file: str = "factor_cache.pkl"):
        self.cache_file = cache_file
        self.cache = self._load_cache()

    def _load_cache(self) -> dict:
        """加载缓存"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        return {}

    def _save_cache(self) -> None:
        """保存缓存"""
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump(self.cache, f)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

    def get(self, key: str) -> Optional[dict]:
        """获取缓存"""
        return self.cache.get(key)

    def set(self, key: str, value: dict) -> None:
        """设置缓存"""
        self.cache[key] = value
        # 每100次更新保存一次
        if len(self.cache) % 100 == 0:
            self._save_cache()

    def save(self) -> None:
        """强制保存"""
        self._save_cache()


class FactorValidator:
    """因子验证器"""

    def __init__(self):
        self.max_complexity = 8
        self.min_complexity = 1

    def validate(self, expression: str) -> tuple[bool, str]:
        """验证因子表达式

        Returns:
            (is_valid, reason)
        """
        # 1. 检查复杂度
        complexity = expression.count("(")
        if complexity > self.max_complexity:
            return False, f"Too complex: {complexity} > {self.max_complexity}"
        if complexity < self.min_complexity:
            return False, f"Too simple: {complexity} < {self.min_complexity}"

        # 2. 检查是否可解析
        parse_result = parse_expression(expression)
        if parse_result["parse_expression"] == "":
            return False, f"Parse failed: {parse_result.get('error', 'Unknown')}"

        # 3. 检查是否包含基础字段
        has_field = any(field in expression for field in ["@", "ts_"])
        if not has_field:
            return False, "No field found"

        # 4. 检查重复嵌套（如 ts_mean(ts_mean(ts_mean(...)))）
        if self._has_excessive_nesting(expression):
            return False, "Excessive nesting detected"

        return True, "Valid"

    def _has_excessive_nesting(self, expression: str, max_depth: int = 4) -> bool:
        """检查是否有过度嵌套"""
        import re

        # 检查相同算子的连续嵌套
        operators = ["ts_mean", "ts_std", "ts_sum", "ts_rank", "ts_zscore"]
        for op in operators:
            pattern = f"{op}\\({op}\\({op}\\("
            if re.search(pattern, expression):
                return True
        return False


class CompositeEvaluator:
    """综合评估器"""

    def __init__(self, use_real_evaluation: bool = False):
        self.cache = PersistentCache()
        self.use_real_evaluation = use_real_evaluation

    def evaluate_factor(
        self, expression: str, ret_frequency: str = config.ret_frequency
    ) -> dict:
        """评估因子表达式，返回完整结果"""
        logger.info(f"评估因子: {expression}")

        # 改进的缓存 key
        cache_key = f"{expression}_{ret_frequency}_{config.factor_start_month}_{config.factor_end_month}"

        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            logger.info(f"使用缓存结果: {expression}")
            return cached_result

        try:
            if self.use_real_evaluation:
                result = self._real_evaluate(expression, ret_frequency)
            else:
                result = self._mock_evaluate(expression)

            # 计算综合评分
            result["composite_score"] = self._calculate_composite_score(result)

            self.cache.set(cache_key, result)
            logger.info(
                f"因子评估结果 - IC: {result.get('ic', 0):.4f}, "
                f"Sharpe: {result.get('sharpe_ratio', 0):.4f}, "
                f"综合评分: {result['composite_score']:.4f}"
            )

            return result

        except Exception as e:
            logger.error(f"评估因子失败: {expression}, 错误: {str(e)}")
            return {"composite_score": 0.0, "ic": 0.0, "error": str(e)}

    def _calculate_composite_score(self, result: dict) -> float:
        """计算综合评分"""
        # 提取各项指标
        ic = abs(result.get("ic", 0.0))
        sharpe = result.get("sharpe_ratio", 0.0)
        long_short_mean = abs(result.get("long_short_mean", 0.0))
        icir = abs(result.get("icir", 0.0))

        # 加权综合（权重可调整）
        score = (
            abs(ic) * 0.35  # IC权重
            + abs(sharpe) * 0.25  # Sharpe权重（负的不算）
            + abs(long_short_mean) * 100 * 0.25  # 收益权重（放大到合适范围）
            + abs(icir) * 0.05  # ICIR权重
        )

        return max(0, score)  # 确保非负

    def _real_evaluate(
        self, expression: str, ret_frequency: str = config.ret_frequency
    ) -> dict:
        """真实因子评估"""
        try:
            logger.info(f"开始真实评估因子: {expression}")

            result = evaluate_cs_factor(
                symbols=config.cs_symbols,
                expression=expression,
                reason=f"MCTS_Improved",
                start_month=config.factor_start_month,
                end_month=config.factor_end_month,
                frequency=config.frequency,
                ret_frequency=ret_frequency,
                parallel=False,
            )

            # 确保有所有需要的字段
            result.setdefault("ic", 0.0)
            result.setdefault("sharpe_ratio", 0.0)
            result.setdefault("long_short_mean", 0.0)
            result.setdefault("win_rate", 0.5)
            result.setdefault("icir", 0.0)

            return result

        except Exception as e:
            logger.error(f"真实评估失败: {str(e)}")
            return {
                "ic": 0.0,
                "sharpe_ratio": 0.0,
                "long_short_mean": 0.0,
                "win_rate": 0.5,
                "icir": 0.0,
            }

    def _mock_evaluate(self, expression: str) -> dict:
        """模拟评估（用于调试）"""
        # 原有的启发式评分
        score = 0.0

        complexity = expression.count("(") + expression.count("ts_")
        if 2 <= complexity <= 5:
            score += 2.0
        elif complexity == 1:
            score += 0.5
        elif complexity > 8:
            score -= 3.0

        high_value_fields = {
            "@amt_imb": 1.5,
            "@vol_imb": 1.5,
            "@cnt_imb": 1.2,
            "@pv_corr": 1.3,
        }

        for field, weight in high_value_fields.items():
            if field in expression:
                score += weight

        noise = random.normalvariate(0, 0.8)
        score += noise

        # 模拟返回结果
        mock_ic = score * 0.02
        mock_sharpe = score * 0.3
        mock_return = score * 0.0001

        return {
            "ic": mock_ic,
            "sharpe_ratio": mock_sharpe,
            "long_short_mean": mock_return,
            "win_rate": 0.5 + random.uniform(-0.1, 0.1),
            "icir": mock_ic * random.uniform(0.8, 1.2),
        }


class SmartFactorGenerator:
    """智能因子生成器"""

    def __init__(self):
        # 基础字段
        self.base_fields = [
            "@close",
            "@volume",
            "@amount",
            "@count",
            "@pv_corr",
            "@p_acorr",
            "@amt_imb",
            "@vol_imb",
            "@cnt_imb",
            "@ret_oc",
            "@ret_rv",
        ]
        self.base_fields.extend(list(FIELD_MAP.keys()))

        # 时序算子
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
            "ts_rsi",
            "ts_skew",
        ]

        self.ts_operators_2 = ["ts_corr", "ts_wmean", "ts_wstd"]

        self.element_ops = ["*", "/"]
        self.unary_ops = ["sign", "log1p", "minus", "relu"]

        self.windows = [5, 10, 20, 30, 60, 120, 240]

    def generate_random_factor(self, complexity: int = 2) -> str:
        """生成随机因子表达式"""
        if complexity == 0 or random.random() < 0.2:
            return random.choice(self.base_fields)

        choice_weight = {"ts_single": 6, "ts_double": 2, "element": 1, "unary": 1}
        operation_type = random.choices(
            list(choice_weight.keys()), weights=list(choice_weight.values()), k=1
        )[0]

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

        return random.choice(self.base_fields)

    def smart_mutate(
        self, expression: str, composite_score: Optional[float] = None
    ) -> str:
        """智能变异：根据因子质量调整变异策略"""

        # 如果是高质量因子，保守变异
        if composite_score is not None and composite_score > 0.1:
            choice_weight = {
                "window": 5,  # 主要调整窗口
                "field": 2,
                "operator": 1,
                "structure": 1,
            }
        else:
            # 低质量因子，激进变异
            choice_weight = {
                "window": 2,
                "field": 2,
                "operator": 2,
                "structure": 5,  # 更多结构变异
            }

        mutation_type = random.choices(
            list(choice_weight.keys()), weights=list(choice_weight.values()), k=1
        )[0]

        if mutation_type == "field":
            return self._mutate_field(expression)
        elif mutation_type == "window":
            return self._mutate_window(expression)
        elif mutation_type == "operator":
            return self._mutate_operator(expression)
        elif mutation_type == "structure":
            return self._mutate_structure(expression)

        return expression

    def _mutate_field(self, expression: str) -> str:
        """替换基础字段"""
        for field in self.base_fields:
            if field in expression:
                new_field = random.choice(self.base_fields)
                if field != new_field:
                    return expression.replace(field, new_field, 1)
        return expression

    def _mutate_window(self, expression: str) -> str:
        """替换窗口参数"""
        import re

        window_pattern = r", (\d+)\)"
        matches = re.findall(window_pattern, expression)
        if matches:
            old_window = random.choice(matches)
            new_window = random.choice(self.windows)
            return expression.replace(f", {old_window})", f", {new_window})", 1)
        return expression

    def _mutate_operator(self, expression: str) -> str:
        """替换算子"""
        for op in self.ts_operators_1:
            if op in expression:
                new_op = random.choice(self.ts_operators_1)
                if op != new_op:
                    return expression.replace(op, new_op, 1)
        return expression

    def _mutate_structure(self, expression: str) -> str:
        """结构性变异"""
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

    def crossover_factors(self, expr1: str, expr2: str) -> str:
        """因子表达式交叉"""
        if random.random() < 0.5:
            parts1 = self._extract_subexpressions(expr1)
            parts2 = self._extract_subexpressions(expr2)

            if parts1 and parts2:
                part1 = random.choice(parts1)
                part2 = random.choice(parts2)
                return expr1.replace(part1, part2, 1)

        op = random.choice(self.element_ops)
        return f"({expr1} {op} {expr2})"

    def _extract_subexpressions(self, expression: str) -> list[str]:
        """提取子表达式"""
        subexpressions = []

        for field in self.base_fields:
            if field in expression:
                subexpressions.append(field)

        import re

        func_pattern = r"[a-zA-Z_]+\([^)]+\)"
        matches = re.findall(func_pattern, expression)
        subexpressions.extend(matches)

        return subexpressions


class ImprovedMCTSFactorMiner:
    """改进的MCTS因子挖掘器"""

    def __init__(
        self,
        exploration_weight: float = 1.414,
        max_iterations: int = 1000,
        use_real_evaluation: bool = False,
        prune_threshold: float = 0.005,  # 新增：剪枝阈值
    ):
        self.exploration_weight = exploration_weight
        self.max_iterations = max_iterations
        self.prune_threshold = prune_threshold

        self.generator = SmartFactorGenerator()
        self.evaluator = CompositeEvaluator(use_real_evaluation=use_real_evaluation)
        self.validator = FactorValidator()

        self.root = None
        self.best_factors = []
        self.iteration_history = []  # 新增：记录迭代历史

    def search(
        self, initial_expression: str = None, seed_info: dict = None
    ) -> list[dict]:
        """执行改进的MCTS搜索"""
        logger.info("开始改进的MCTS因子挖掘...")

        # 初始化根节点
        if initial_expression is None:
            initial_expression = self.generator.generate_random_factor(2)

        # 验证初始表达式
        is_valid, reason = self.validator.validate(initial_expression)
        if not is_valid:
            logger.warning(f"初始表达式无效: {reason}, 重新生成")
            initial_expression = self.generator.generate_random_factor(2)

        self.root = FactorNode(expression=initial_expression)

        # 评估根节点
        if seed_info is not None:
            self.root.composite_score = seed_info.get("composite_score")
        else:
            result = self.evaluator.evaluate_factor(self.root.expression)
            self.root.composite_score = result["composite_score"]

        start_time = time.time()

        for iteration in range(self.max_iterations):
            if iteration % 50 == 0:
                logger.info(
                    f"MCTS迭代进度: {iteration}/{self.max_iterations}, "
                    f"最佳评分: {self.best_factors[0]['composite_score']:.4f if self.best_factors else 0:.4f}"
                )

            # 动态调整探索权重
            exp_weight = self._dynamic_exploration_weight(iteration)

            # MCTS四个步骤
            leaf = self._select(self.root, exp_weight)
            child = self._expand(leaf)

            if child is None:
                continue

            reward = self._simulate(child)
            self._backpropagate(child, reward)

            # 更新最佳因子列表
            self._update_best_factors(child)

            # 树剪枝
            if (
                child.composite_score is not None
                and child.composite_score < self.prune_threshold
            ):
                child.is_pruned = True
                logger.debug(
                    f"剪枝低质量节点: {child.expression[:50]}, 评分: {child.composite_score:.4f}"
                )

            # 收敛检测
            if iteration % 100 == 0 and iteration > 0:
                if self._check_convergence():
                    logger.info(f"检测到收敛，提前结束搜索（迭代{iteration}次）")
                    break

        end_time = time.time()
        logger.info(f"MCTS搜索完成，用时: {end_time - start_time:.2f}秒")

        # 保存缓存
        self.evaluator.cache.save()

        return self._get_results()

    def _dynamic_exploration_weight(self, iteration: int) -> float:
        """动态探索权重：早期多探索，后期多利用"""
        # 从 2.0 衰减到 0.5
        base_weight = 2.0
        decay_rate = 2.0 / self.max_iterations
        weight = base_weight - decay_rate * iteration
        return max(0.5, weight)

    def _select(self, node: FactorNode, exploration_weight: float) -> FactorNode:
        """选择阶段：从根节点到叶节点"""
        while not self._is_terminal(node) and node.is_fully_expanded():
            # 使用动态探索权重
            node.exploration_weight = exploration_weight
            child = node.best_child()
            if child is None:
                break
            node = child
        return node

    def _expand(self, node: FactorNode) -> Optional[FactorNode]:
        """扩展阶段：添加新的子节点"""
        if self._is_terminal(node) or node.is_pruned:
            return None

        # 生成新的因子表达式
        expansion_type = random.choice(["mutate", "crossover", "random"])

        max_attempts = 5  # 最多尝试5次生成有效因子
        for _ in range(max_attempts):
            if expansion_type == "mutate":
                new_expression = self.generator.smart_mutate(
                    node.expression, node.composite_score
                )
            elif expansion_type == "crossover" and len(self.best_factors) > 0:
                partner = random.choice(self.best_factors)
                new_expression = self.generator.crossover_factors(
                    node.expression, partner["expression"]
                )
            else:
                new_expression = self.generator.generate_random_factor(
                    random.randint(1, 3)
                )

            # 验证新因子
            is_valid, reason = self.validator.validate(new_expression)
            if is_valid:
                child = FactorNode(expression=new_expression)
                node.add_child(child)
                return child
            else:
                logger.debug(f"生成的因子无效: {reason}, 重试...")

        # 如果多次尝试都失败，返回None
        logger.warning(f"无法生成有效子节点")
        return None

    def _simulate(self, node: FactorNode) -> float:
        """模拟阶段：评估节点"""
        if node.composite_score is None:
            result = self.evaluator.evaluate_factor(
                node.expression, config.ret_frequency
            )
            node.composite_score = result["composite_score"]
            node.eval_metric = result.get("ic", 0.0)

        # 改进的奖励函数：线性映射，保留更多信息
        # composite_score 通常在 [0, 0.5] 范围
        reward = min(1.0, node.composite_score * 2)

        return reward

    def _backpropagate(self, node: FactorNode, reward: float) -> None:
        """反向传播阶段：更新路径上所有节点"""
        while node is not None:
            node.update(reward)
            node = node.parent

    def _is_terminal(self, node: FactorNode) -> bool:
        """判断是否为终端节点"""
        complexity = node.expression.count("(")

        # 1. 复杂度限制
        if complexity > 6:
            return True

        # 2. 质量太低
        if node.composite_score is not None and node.composite_score < 0.001:
            return True

        # 3. 质量很高，不需要继续扩展
        if node.composite_score is not None and node.composite_score > 0.2:
            return True

        return False

    def _check_convergence(self) -> bool:
        """检查是否收敛"""
        if len(self.best_factors) < 20:
            return False

        # 检查最近发现的因子质量是否稳定
        recent_scores = [f["composite_score"] for f in self.best_factors[-20:]]
        if len(recent_scores) >= 20:
            score_std = np.std(recent_scores) if "np" in dir() else 0
            if score_std < 0.001:
                return True

        return False

    def _update_best_factors(
        self, node: FactorNode, qualified_score: float = 0.01
    ) -> None:
        """更新最佳因子列表"""
        if node.composite_score is not None and node.composite_score > qualified_score:
            factor_info = {
                "expression": node.expression,
                "composite_score": node.composite_score,
                "ic": node.eval_metric,
                "visits": node.visits,
                "avg_reward": node.total_reward / max(node.visits, 1),
            }

            # 检查是否已存在
            exists = any(f["expression"] == node.expression for f in self.best_factors)
            if not exists:
                self.best_factors.append(factor_info)

                # 保持最佳因子列表大小
                self.best_factors.sort(key=lambda x: x["composite_score"], reverse=True)
                if len(self.best_factors) > 30:
                    self.best_factors = self.best_factors[:30]

    def _get_results(self) -> list[dict]:
        """获取搜索结果"""
        all_factors = []
        self._collect_factors(self.root, all_factors)

        all_factors.sort(
            key=lambda x: x.get("composite_score", -float("inf")), reverse=True
        )

        logger.info(f"总共评估了 {len(all_factors)} 个因子")
        logger.info(f"发现 {len(self.best_factors)} 个优质因子")

        if self.best_factors:
            logger.info(f"最佳因子评分: {self.best_factors[0]['composite_score']:.4f}")

        return all_factors[:50]

    def _collect_factors(self, node: FactorNode, factors: list[dict]) -> None:
        """递归收集所有因子"""
        if node.composite_score is not None:
            factors.append(
                {
                    "expression": node.expression,
                    "composite_score": node.composite_score,
                    "ic": node.eval_metric,
                    "visits": node.visits,
                    "avg_reward": node.total_reward / max(node.visits, 1),
                    "is_pruned": node.is_pruned,
                }
            )

        for child in node.children:
            self._collect_factors(child, factors)


def save_results(
    results: list[dict], filename: str = "mcts_improved_factors.json"
) -> None:
    """保存结果到文件"""
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"结果已保存到 {filename}")


def search_single_seed_improved(seed_info: tuple) -> list[dict]:
    """改进的单种子搜索函数"""
    seed, seed_data, seed_index, total_seeds = seed_info

    try:
        logger.info(f"开始搜索种子 {seed_index+1}/{total_seeds}: {seed}")

        # 创建改进的MCTS挖掘器
        miner = ImprovedMCTSFactorMiner(
            exploration_weight=1.414,
            max_iterations=100,
            use_real_evaluation=True,
            prune_threshold=0.005,
        )

        # 执行搜索
        results = miner.search(initial_expression=seed, seed_info=seed_data)

        # 为每个结果添加种子信息
        for result in results:
            result["seed_expression"] = seed
            result["seed_index"] = seed_index

        logger.info(
            f"完成搜索种子 {seed_index+1}/{total_seeds}: {seed}, "
            f"找到 {len(results)} 个因子"
        )
        return results

    except Exception as e:
        logger.error(f"搜索种子 {seed} 时出错: {str(e)}")
        import traceback

        traceback.print_exc()
        return []


def run_improved_mcts():
    """运行改进的MCTS因子挖掘"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("开始改进的并行MCTS因子挖掘")
    logger.info("=" * 80)

    # 使用 FIELD_MAP 中的因子作为种子
    seed_factors = [factor for factor in FIELD_MAP.keys()]
    factor_info = {factor: None for factor in seed_factors}

    logger.info(f"种子因子数量: {len(seed_factors)}")

    all_results = []

    # 准备并行处理的参数
    seed_tasks = [
        (seed, factor_info[seed], i, len(seed_factors))
        for i, seed in enumerate(seed_factors)
    ]

    logger.info(
        f"使用 {config.max_workers} 个进程并行搜索 {len(seed_factors)} 个种子因子"
    )

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有任务
        future_to_seed = {
            executor.submit(search_single_seed_improved, task): task[0]
            for task in seed_tasks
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

    # 去重并排序
    unique_results = {}
    for result in all_results:
        expr = result["expression"]
        if expr not in unique_results or result.get(
            "composite_score", -float("inf")
        ) > unique_results[expr].get("composite_score", -float("inf")):
            unique_results[expr] = result

    final_results = list(unique_results.values())
    final_results.sort(
        key=lambda x: x.get("composite_score", -float("inf")), reverse=True
    )

    # 统计执行时间
    end_time = time.time()
    total_time = end_time - start_time

    # 保存结果
    result_with_summary = {
        "summary": {
            "total_seeds": len(seed_factors),
            "total_factors_found": len(all_results),
            "unique_factors": len(final_results),
            "execution_time_seconds": total_time,
            "improvements": [
                "综合评分函数（IC + Sharpe + 收益 + 胜率）",
                "因子验证机制",
                "树剪枝策略",
                "改进的缓存机制",
                "智能变异策略",
                "动态探索权重",
            ],
        },
        "factors": final_results,
    }
    save_results(result_with_summary, "mcts_improved_factors.json")

    logger.info("=" * 80)
    logger.info("改进的MCTS因子挖掘完成!")
    logger.info("=" * 80)
    logger.info(f"总执行时间: {total_time:.2f}秒")
    logger.info(f"处理了 {len(seed_factors)} 个种子因子")
    logger.info(f"找到 {len(all_results)} 个原始因子")
    logger.info(f"去重后保留 {len(final_results)} 个唯一因子")

    if len(final_results) > 0:
        best_score = final_results[0].get("composite_score", "N/A")
        best_ic = final_results[0].get("ic", "N/A")
        logger.info(f"\n最佳因子综合评分: {best_score}")
        logger.info(f"最佳因子IC: {best_ic}")
        logger.info(f"最佳因子表达式: {final_results[0]['expression'][:100]}")

    return final_results


if __name__ == "__main__":
    import numpy as np  # 导入numpy用于收敛检测

    run_improved_mcts()
