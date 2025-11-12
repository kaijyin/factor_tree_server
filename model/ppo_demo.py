"""
PPO (Proximal Policy Optimization) 算法演示

使用CartPole环境作为示例
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Actor-Critic 网络"""

    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(ActorCritic, self).__init__()

        # 共享特征提取层
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor头：输出动作概率
        self.actor = nn.Linear(hidden_dim, action_dim)

        # Critic头：输出状态价值
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        """前向传播"""
        features = self.shared(state)
        action_logits = self.actor(features)
        # 添加数值稳定性：裁剪 logits
        action_logits = torch.clamp(action_logits, min=-10, max=10)
        action_probs = torch.softmax(action_logits, dim=-1)
        state_value = self.critic(features)
        return action_probs, state_value

    def act(self, state):
        """选择动作"""
        action_probs, state_value = self.forward(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_log_prob = dist.log_prob(action)
        return action.item(), action_log_prob, state_value

    def evaluate(self, states, actions):
        """评估状态-动作对"""
        action_probs, state_values = self.forward(states)
        dist = Categorical(action_probs)
        action_log_probs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_log_probs, state_values, dist_entropy


class PPO:
    """PPO算法"""

    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        eps_clip=0.2,
        K_epochs=4,
        value_coef=0.5,
        entropy_coef=0.01,
    ):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

        # 创建策略网络和优化器
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # 旧策略（用于计算重要性采样比率）
        self.policy_old = ActorCritic(state_dim, action_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.mse_loss = nn.MSELoss()

    def select_action(self, state):
        """选择动作（使用旧策略）"""
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            action, action_log_prob, state_value = self.policy_old.act(state)
        return action, action_log_prob, state_value

    def update(self, memory):
        """更新策略"""
        # 从memory中提取数据
        states = torch.FloatTensor(np.array(memory["states"]))
        actions = torch.LongTensor(np.array(memory["actions"]))
        old_log_probs = torch.FloatTensor(np.array(memory["log_probs"]))
        rewards = memory["rewards"]

        # 计算折扣回报
        returns = []
        discounted_reward = 0
        for reward in reversed(rewards):
            discounted_reward = reward + self.gamma * discounted_reward
            returns.insert(0, discounted_reward)

        returns = torch.FloatTensor(returns)
        # 标准化回报（提高稳定性）
        # 只有在有足够样本时才标准化
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # PPO更新（多轮优化）
        for _ in range(self.K_epochs):
            # 评估当前策略
            log_probs, state_values, dist_entropy = self.policy.evaluate(
                states, actions
            )
            state_values = state_values.squeeze(-1)  # (batch_size, 1) -> (batch_size,)

            # 计算优势函数
            advantages = returns - state_values.detach()

            # 计算重要性采样比率 r(θ) = π_θ(a|s) / π_θ_old(a|s)
            ratios = torch.exp(log_probs - old_log_probs.detach())

            # PPO目标函数的两个代理项
            surr1 = ratios * advantages
            surr2 = (
                torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            )

            # 计算总损失
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = self.mse_loss(state_values, returns)
            entropy_loss = -dist_entropy.mean()

            loss = (
                actor_loss
                + self.value_coef * critic_loss
                + self.entropy_coef * entropy_loss
            )

            # 梯度更新
            self.optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        # 更新旧策略
        self.policy_old.load_state_dict(self.policy.state_dict())

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": -entropy_loss.item(),
        }


class Memory:
    """经验回放缓冲区"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []

    def add(self, state, action, log_prob, reward):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()

    def to_dict(self):
        return {
            "states": self.states,
            "actions": self.actions,
            "log_probs": self.log_probs,
            "rewards": self.rewards,
        }


def train_ppo_cartpole():
    """使用PPO训练CartPole环境"""
    import gymnasium as gym

    # 创建环境
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    print(f"状态空间维度: {state_dim}")
    print(f"动作空间维度: {action_dim}")

    # 创建PPO智能体
    ppo = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=3e-4,
        gamma=0.99,
        eps_clip=0.2,
        K_epochs=4,
    )

    # 训练参数
    max_episodes = 800
    max_timesteps = 500
    update_timestep = 2000

    memory = Memory()
    timestep = 0
    episode_rewards = []

    print("\n开始训练...")
    print("=" * 60)

    for episode in range(1, max_episodes + 1):
        # 处理新版 gym 返回 (state, info) 的情况
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            state, _ = reset_result
        else:
            state = reset_result
        episode_reward = 0

        for t in range(max_timesteps):
            timestep += 1

            # 选择动作
            action, log_prob, value = ppo.select_action(state)

            # 执行动作（处理新版 gym 返回 5 个值的情况）
            step_result = env.step(action)
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_result

            # 存储经验
            memory.add(state, action, log_prob.item(), reward)

            state = next_state
            episode_reward += reward

            # 达到更新时间步或episode结束
            if timestep % update_timestep == 0 or done:
                # 更新策略
                losses = ppo.update(memory.to_dict())
                memory.clear()

            if done:
                break

        episode_rewards.append(episode_reward)

        # 打印训练信息
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(
                f"Episode {episode:4d} | "
                f"Avg Reward: {avg_reward:7.2f} | "
                f"Episode Reward: {episode_reward:7.2f}"
            )

        # 早停：如果连续100个episode平均奖励超过195，认为解决
        if len(episode_rewards) >= 100 and np.mean(episode_rewards[-100:]) >= 300:
            print(f"\n环境已解决！Episode {episode}")
            break

    env.close()

    # 测试训练好的策略
    print("\n" + "=" * 60)
    print("测试训练好的策略...")
    test_episodes = 10
    test_rewards = []

    for ep in range(test_episodes):
        # 处理新版 gym 返回 (state, info) 的情况
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            state, _ = reset_result
        else:
            state = reset_result
        episode_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action_probs, _ = ppo.policy(state_tensor)
                action = torch.argmax(action_probs).item()

            # 处理新版 gym 返回 5 个值的情况
            step_result = env.step(action)
            if len(step_result) == 5:
                state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                state, reward, done, _ = step_result
            episode_reward += reward

        test_rewards.append(episode_reward)
        print(f"测试 Episode {ep + 1}: Reward = {episode_reward:.2f}")

    print(f"\n平均测试奖励: {np.mean(test_rewards):.2f} ± {np.std(test_rewards):.2f}")

    return ppo, episode_rewards


def simple_ppo_demo():
    """简化版PPO演示（不依赖gym）"""
    print("简化版PPO演示")
    print("=" * 60)

    # 创建一个简单的环境：猜数字游戏
    # 状态：当前猜测与目标的差值
    # 动作：0=猜小一点，1=保持，2=猜大一点
    # 目标：在10步内猜到正确的数字（0-100）

    class SimpleEnv:
        def __init__(self):
            self.target = 50
            self.current = 50
            self.steps = 0
            self.max_steps = 20

        def reset(self):
            self.target = np.random.randint(0, 100)
            self.current = 50
            self.steps = 0
            # 返回标准化的状态
            return np.array([(self.current - self.target) / 100.0], dtype=np.float32)

        def step(self, action):
            self.steps += 1
            # action: 0=减10, 1=不变, 2=加10
            if action == 0:
                self.current -= 10
            elif action == 2:
                self.current += 10

            self.current = np.clip(self.current, 0, 100)

            # 计算奖励
            distance = abs(self.current - self.target)
            reward = -distance / 100.0  # 距离越近奖励越高

            # 如果猜中了或达到最大步数，episode 结束
            if distance < 5:
                reward += 1.0
                done = True
            elif self.steps >= self.max_steps:
                done = True
            else:
                done = False

            next_state = np.array(
                [(self.current - self.target) / 100.0], dtype=np.float32
            )
            return next_state, reward, done, {}

    env = SimpleEnv()
    ppo = PPO(state_dim=1, action_dim=3, lr=1e-3, gamma=0.95)

    memory = Memory()
    episode_rewards = []

    print("训练中...")
    update_interval = 5  # 每5个episode更新一次
    for episode in range(20000):
        state = env.reset()
        episode_reward = 0

        for t in range(5):
            action, log_prob, value = ppo.select_action(state)
            next_state, reward, done, _ = env.step(action)

            memory.add(state, action, log_prob.item(), reward)
            state = next_state
            episode_reward += reward

            if done:
                break

        episode_rewards.append(episode_reward)

        # 每隔几个episode或内存足够时更新
        if (episode + 1) % update_interval == 0 and len(memory.states) > 1:
            ppo.update(memory.to_dict())
            memory.clear()

        if episode % 20 == 0:
            avg_reward = np.mean(episode_rewards[-20:])
            print(f"Episode {episode:3d} | Avg Reward: {avg_reward:7.2f}")

    print("\n训练完成！")
    # 展示预测效果
    success_count = 0
    test_episodes = 500
    for _ in range(test_episodes):
        state = env.reset()
        for t in range(5):
            # 使用当前策略选择动作（无需增加探索）
            action, _, _ = ppo.select_action(state)
            state, reward, done, _ = env.step(action)
            if done and reward > 0:
                success_count += 1
                break

    print(
        f"\n测试成功率：{success_count}/{test_episodes} = {success_count / test_episodes:.2%}"
    )


if __name__ == "__main__":

    print("PPO算法演示")
    print("=" * 60)
    print("1. CartPole环境（需要gym）")
    print("2. 简化版演示（不需要gym）")
    print("=" * 60)
    test_type = "cartpole"

    if test_type == "simple":
        simple_ppo_demo()
    elif test_type == "cartpole":
        train_ppo_cartpole()
