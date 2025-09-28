#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PPO算法进行因子挖掘程序
使用Proximal Policy Optimization算法自动生成和优化因子表达式
"""

import random
import math
import time
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Tuple, Optional

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
from feature_bt_ts import evaluate_timeseries_factor
from feature_bt_cs import evaluate_cs_factor
from util.factor_helper import parse_expression, FIELD_MAP
import config

logger = logging.getLogger(__name__)


@dataclass
class FactorAction:
    """因子生成动作"""

    action_type: str  # 'field', 'operator', 'window', 'element_op', 'unary_op'
    action_value: str  # 具体的动作值
    position: int  # 在表达式中的位置


class FactorEnvironment:
    """因子挖掘环境"""

    def __init__(self, max_complexity: int = 8):
        self.max_complexity = max_complexity
        self.generator = FactorGenerator()
        self.evaluator = FactorEvaluator(use_real_evaluation=True)

        # 动作空间定义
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

        self.ts_operators_2 = ["ts_corr", "ts_wmean", "ts_wstd"]

        self.element_ops = ["*", "/"]
        self.unary_ops = ["sign", "log1p", "minus", "relu"]
        self.windows = [5, 10, 20, 30, 60, 120, 240]

        # 构建动作空间
        self.action_space = self._build_action_space()

    def _build_action_space(self) -> List[FactorAction]:
        """构建动作空间"""
        actions = []

        # 基础字段动作
        for field in self.base_fields:
            actions.append(FactorAction("field", field, 0))

        # 时序算子动作
        for op in self.ts_operators_1:
            actions.append(FactorAction("operator", op, 0))

        for op in self.ts_operators_2:
            actions.append(FactorAction("operator", op, 0))

        # 元素级操作
        for op in self.element_ops:
            actions.append(FactorAction("element_op", op, 0))

        # 一元操作
        for op in self.unary_ops:
            actions.append(FactorAction("unary_op", op, 0))

        # 窗口大小
        for window in self.windows:
            actions.append(FactorAction("window", str(window), 0))

        return actions

    def get_state(self, expression: str) -> torch.Tensor:
        """获取当前状态表示"""
        # 将表达式转换为特征向量
        features = []

        # 1. 复杂度特征
        complexity = expression.count("(") + expression.count("ts_")
        features.append(min(complexity / self.max_complexity, 1.0))

        # 2. 字段使用特征
        field_usage = [
            1.0 if field in expression else 0.0 for field in self.base_fields[:20]
        ]
        features.extend(field_usage)

        # 3. 算子使用特征
        op_usage = [1.0 if op in expression else 0.0 for op in self.ts_operators_1[:10]]
        features.extend(op_usage)

        # 4. 操作符使用特征
        element_usage = [1.0 if op in expression else 0.0 for op in self.element_ops]
        features.extend(element_usage)

        # 5. 窗口使用特征
        window_usage = [1.0 if str(w) in expression else 0.0 for w in self.windows[:5]]
        features.extend(window_usage)

        return torch.tensor(features, dtype=torch.float32)

    def step(
        self, expression: str, action: FactorAction
    ) -> Tuple[str, float, bool, Dict]:
        """执行动作，返回新状态、奖励、是否结束、信息"""
        try:
            new_expression = self._apply_action(expression, action)

            # 检查表达式是否有效
            if not self._is_valid_expression(new_expression):
                return expression, 0, False, {"error": "Invalid expression"}

            # 检查复杂度是否超限
            complexity = new_expression.count("(") + new_expression.count("ts_")
            if complexity > self.max_complexity:
                return expression, 0, True, {"error": "Complexity exceeded"}

            # 评估因子
            reward = self._evaluate_factor(new_expression)

            return new_expression, reward, False, {"complexity": complexity}

        except Exception as e:
            return expression, -1.0, False, {"error": str(e)}

    def _apply_action(self, expression: str, action: FactorAction) -> str:
        """应用动作到表达式"""
        if action.action_type == "field":
            # 添加基础字段
            if not expression or expression == "":
                return action.action_value
            else:
                return f"({expression} * {action.action_value})"

        elif action.action_type == "operator":
            # 添加时序算子
            if action.action_value in self.ts_operators_1:
                window = random.choice(self.windows)
                return f"{action.action_value}({expression}, {window})"
            elif action.action_value in self.ts_operators_2:
                field2 = random.choice(self.base_fields)
                window = random.choice(self.windows)
                return f"{action.action_value}({expression}, {field2}, {window})"

        elif action.action_type == "element_op":
            # 添加元素级操作
            field2 = random.choice(self.base_fields)
            return f"({expression} {action.action_value} {field2})"

        elif action.action_type == "unary_op":
            # 添加一元操作
            return f"{action.action_value}({expression})"

        elif action.action_type == "window":
            # 修改窗口大小
            import re

            pattern = r", (\d+)\)"
            if re.search(pattern, expression):
                return re.sub(pattern, f", {action.action_value})", expression)
            else:
                return expression

        return expression

    def _is_valid_expression(self, expression: str) -> bool:
        """检查表达式是否有效"""
        try:
            parse_result = parse_expression(expression)
            return parse_result["parse_expression"] != ""
        except:
            return False

    def _evaluate_factor(self, expression: str) -> float:
        """评估因子性能"""
        try:
            # 使用快速评估
            score = self.evaluator.evaluate_factor(expression)
            return score
        except Exception as e:
            logger.warning(f"评估因子 {expression} 失败: {e}")
            return -1.0


class FactorEvaluator:
    """因子评估器"""

    def __init__(self, use_real_evaluation: bool = False):
        self.use_real_evaluation = use_real_evaluation

    def evaluate_factor(self, expression: str, ret_frequency: str = None) -> float:
        """评估因子性能"""
        if self.use_real_evaluation:
            return self._real_evaluation(expression, ret_frequency)
        else:
            return self._heuristic_evaluation(expression)

    def _real_evaluation(self, expression: str, ret_frequency: str = None) -> float:
        """真实回测评估"""
        try:
            if ret_frequency is None:
                ret_frequency = config.ret_frequency

            result = evaluate_timeseries_factor(
                symbols=config.symbols,
                expression=expression,
                reason="PPO",
                start_month=config.factor_start_month,
                end_month=config.factor_end_month,
                frequency=config.frequency,
                ret_frequency=ret_frequency,
                parallel=False,
            )

            if "error" in result:
                return -1.0

            # 使用sharpe_ratio作为奖励
            sharpe_ratio = result.get("sharpe_ratio", 0.0)
            return sharpe_ratio

        except Exception as e:
            logger.warning(f"真实评估失败: {e}")
            return -1.0

    def _heuristic_evaluation(self, expression: str) -> float:
        """启发式评估"""
        score = 0.0

        # 1. 复杂度评分
        complexity = expression.count("(") + expression.count("ts_")
        if 2 <= complexity <= 5:
            score += 2.0
        elif complexity == 1:
            score += 0.5
        elif complexity > 8:
            score -= 3.0

        # 2. 高价值字段评分
        high_value_fields = {
            "@amt_imb": 1.5,
            "@vol_imb": 1.5,
            "@cnt_imb": 1.2,
            "@large_amt_imb": 2.0,
            "@huge_amt_imb": 2.0,
            "@pin": 1.8,
            "@pv_corr": 1.3,
            "@p_acorr": 1.1,
        }

        for field, weight in high_value_fields.items():
            if field in expression:
                score += weight

        # 3. 优质算子评分
        good_operators = {
            "ts_corr": 1.5,
            "ts_autocorr": 1.2,
            "ts_rsi": 1.0,
            "ts_zscore": 1.1,
            "ts_rank": 1.0,
            "ts_mom": 0.8,
            "ts_ema": 0.7,
        }

        for op, weight in good_operators.items():
            if op in expression:
                score += weight

        # 4. 组合因子奖励
        operators = ["*", "/"]
        combo_count = sum(1 for op in operators if op in expression)
        if combo_count >= 1:
            score += 0.8
        if combo_count >= 2:
            score += 0.5

        # 5. 惩罚过于简单的因子
        if expression.count("@") == 1 and expression.count("ts_") == 0:
            score -= 2.0

        # 6. 奖励多窗口组合
        import re

        windows = re.findall(r", (\d+)\)", expression)
        if len(set(windows)) > 1:
            score += 0.6

        # 7. 添加随机性
        noise = random.normalvariate(0, 0.8)
        score += noise

        return score


class FactorGenerator:
    """因子表达式生成器"""

    def __init__(self):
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
            list(choice_weight.keys()),
            weights=list(choice_weight.values()),
            k=1,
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


class PPOPolicyNetwork(nn.Module):
    """PPO策略网络"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor):
        """前向传播"""
        action_probs = self.actor(state)
        value = self.critic(state)
        return action_probs, value


class PPOTrainer:
    """PPO训练器"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        eps_clip: float = 0.2,
        k_epochs: int = 4,
        hidden_dim: int = 128,
    ):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs

        self.policy = PPOPolicyNetwork(state_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.memory = []

    def select_action(
        self, state: torch.Tensor
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """选择动作"""
        with torch.no_grad():
            action_probs, value = self.policy(state)
            dist = Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob, value

    def store_transition(
        self, state, action, reward, next_state, done, log_prob, value
    ):
        """存储经验"""
        self.memory.append(
            {
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": done,
                "log_prob": log_prob,
                "value": value,
            }
        )

    def update(self):
        """更新策略"""
        if len(self.memory) < 32:  # 需要足够的经验
            return

        # 计算折扣奖励
        rewards = []
        discounted_reward = 0
        for transition in reversed(self.memory):
            if transition["done"]:
                discounted_reward = 0
            discounted_reward = transition["reward"] + self.gamma * discounted_reward
            rewards.insert(0, discounted_reward)

        # 转换为张量
        states = torch.stack([t["state"] for t in self.memory])
        actions = torch.tensor([t["action"] for t in self.memory])
        old_log_probs = torch.stack([t["log_prob"] for t in self.memory])
        rewards = torch.tensor(rewards, dtype=torch.float32)
        values = torch.stack([t["value"] for t in self.memory])

        # 标准化奖励
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # PPO更新
        for _ in range(self.k_epochs):
            action_probs, new_values = self.policy(states)
            dist = Categorical(action_probs)
            new_log_probs = dist.log_prob(actions)

            # 计算比率
            ratio = torch.exp(new_log_probs - old_log_probs)

            # 计算优势
            advantages = rewards - values.squeeze()

            # 计算损失
            surr1 = ratio * advantages
            surr2 = (
                torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            )
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = nn.MSELoss()(new_values.squeeze(), rewards)

            total_loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        # 清空经验
        self.memory.clear()


class PPOFactorMiner:
    """基于PPO的因子挖掘器"""

    def __init__(
        self,
        max_episodes: int = 1000,
        max_steps_per_episode: int = 20,
        use_real_evaluation: bool = False,
    ):
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.use_real_evaluation = use_real_evaluation

        self.env = FactorEnvironment()
        self.evaluator = FactorEvaluator(use_real_evaluation=use_real_evaluation)

        # 获取状态和动作维度
        sample_state = self.env.get_state("@close")
        state_dim = sample_state.shape[0]
        action_dim = len(self.env.action_space)

        self.trainer = PPOTrainer(state_dim, action_dim)
        self.best_factors = []

    def train(self) -> List[Dict]:
        """训练PPO模型"""
        logger.info("开始PPO因子挖掘训练...")

        for episode in range(self.max_episodes):
            if episode % 100 == 0:
                logger.info(f"PPO训练进度: {episode}/{self.max_episodes}")

            # 重置环境
            current_expression = self.env.generator.generate_random_factor(1)
            episode_reward = 0

            for step in range(self.max_steps_per_episode):
                # 获取当前状态
                state = self.env.get_state(current_expression)

                # 选择动作
                action_idx, log_prob, value = self.trainer.select_action(state)
                action = self.env.action_space[action_idx]

                # 执行动作
                next_expression, reward, done, info = self.env.step(
                    current_expression, action
                )

                # 存储经验
                next_state = self.env.get_state(next_expression)
                self.trainer.store_transition(
                    state, action_idx, reward, next_state, done, log_prob, value
                )

                episode_reward += reward
                current_expression = next_expression

                if done:
                    break

            # 更新策略
            if episode % 10 == 0:  # 每10个episode更新一次
                self.trainer.update()

            # 记录最佳因子
            if episode_reward > 0:
                self._update_best_factors(current_expression, episode_reward)

        logger.info("PPO训练完成!")
        return self._get_results()

    def _update_best_factors(self, expression: str, reward: float):
        """更新最佳因子列表"""
        factor_info = {
            "expression": expression,
            "reward": reward,
            "eval_metric": reward,
        }

        # 检查是否已存在
        exists = any(f["expression"] == expression for f in self.best_factors)
        if not exists:
            self.best_factors.append(factor_info)

            # 保持最佳因子列表大小
            self.best_factors.sort(key=lambda x: x["reward"], reverse=True)
            if len(self.best_factors) > 50:
                self.best_factors = self.best_factors[:50]

    def _get_results(self) -> List[Dict]:
        """获取搜索结果"""
        logger.info(f"发现 {len(self.best_factors)} 个优质因子")
        return self.best_factors


def save_results(results: List[Dict], filename: str = "ppo_factors.json") -> None:
    """保存结果到文件"""
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"结果已保存到 {filename}")


def run_ppo_example():
    """运行PPO因子挖掘示例"""
    start_time = time.time()
    logger.info("开始PPO因子挖掘")

    # 创建PPO挖掘器
    miner = PPOFactorMiner(
        max_episodes=1000,
        max_steps_per_episode=20,
        use_real_evaluation=False,  # 使用启发式评估以加快速度
    )

    # 执行训练
    results = miner.train()

    # 保存结果
    save_results(results, "ppo_mcp_factors.json")

    end_time = time.time()
    total_time = end_time - start_time

    logger.info(f"PPO因子挖掘完成!")
    logger.info(f"总执行时间: {total_time:.2f}秒")
    logger.info(f"找到 {len(results)} 个因子")

    if len(results) > 0:
        best_reward = results[0].get("reward", "N/A")
        best_expression = results[0].get("expression", "Unknown")
        logger.info(f"最佳因子奖励: {best_reward}")
        logger.info(f"最佳因子表达式: {best_expression}")

    return results


if __name__ == "__main__":
    run_ppo_example()
