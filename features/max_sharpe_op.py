import numpy as np
import cvxpy as cp

# 假设我们有每个因子的每日PnL矩阵 (T x N)
# rows: 时间, columns: 各因子
r = np.array(
    [
        # 举例：3个因子 5天收益
        [0.001, 0.002, -0.001],
        [0.003, -0.001, 0.000],
        [0.002, 0.001, 0.002],
        [0.000, 0.002, 0.001],
        [-0.001, 0.001, 0.003],
    ]
)

mu = r.mean(axis=0)
Sigma = np.cov(r.T)

# 定义变量
N = len(mu)
w = cp.Variable(N)

# 定义目标：最大化 Sharpe 比，即最大化 mean / std
# 等价于最大化 (mu^T w) / sqrt(w^T Σ w)
# 可转化为 convex 形式：最大化 (mu^T w)，约束 sqrt(w^T Σ w) <= 1
objective = cp.Maximize(mu @ w)
constraints = [
    cp.quad_form(w, Sigma) <= 1,  # 控制波动
    cp.sum(w) == 1,  # 权重和=1
    w >= 0,  # 不做空
]
prob = cp.Problem(objective, constraints)
prob.solve()

print("最优权重:", w.value)
print("组合年化Sharpe:", mu @ w.value / np.sqrt(w.value.T @ Sigma @ w.value))
