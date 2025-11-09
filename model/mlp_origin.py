import numpy as np
import matplotlib.pyplot as plt


# ========== 定义 MLP 类 ==========
class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.01, batch_size=32):
        # 初始化参数（较小的随机值避免梯度爆炸）
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.1
        self.b2 = np.zeros((1, output_dim))
        self.lr = lr
        self.batch_size = batch_size

    # -------- 激活函数及导数 --------
    def activate(self, z):
        return np.maximum(0, z)
        # return np.tanh(z)

    def activate_derivative(self, z):
        return (z > 0).astype(float)
        # return 1 - np.tanh(z) ** 2

    # -------- 前向传播 --------
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.activate(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.output = self.z2  # 输出层为线性
        return self.output

    # -------- 反向传播 --------
    def backward(self, X, y):
        m = len(y)
        # 均方误差的导数
        dloss_dz2 = (self.output - y) / m
        dW2 = np.dot(self.a1.T, dloss_dz2)
        db2 = np.sum(dloss_dz2, axis=0, keepdims=True)

        da1 = np.dot(dloss_dz2, self.W2.T)
        dz1 = da1 * self.activate_derivative(self.z1)
        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # 更新参数
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    # -------- 训练过程 --------
    def train(self, X_train, y_train, X_val, y_val, epochs=1, patience=10):
        train_losses, val_losses = [], []
        n_samples = len(X_train)
        n_batches = (n_samples + self.batch_size - 1) // self.batch_size  # 向上取整

        # 早停相关变量
        best_val_loss = float("inf")
        patience_counter = 0
        best_weights = None

        for epoch in range(epochs):
            # 打乱训练数据
            indices = np.random.permutation(n_samples)
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]

            epoch_losses = []

            # 分批训练
            for batch_idx in range(n_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min((batch_idx + 1) * self.batch_size, n_samples)

                X_batch = X_train_shuffled[start_idx:end_idx]
                y_batch = y_train_shuffled[start_idx:end_idx]

                # 前向 + 反向
                y_pred = self.forward(X_batch)
                batch_loss = np.mean((y_pred - y_batch) ** 2)
                self.backward(X_batch, y_batch)

                epoch_losses.append(batch_loss)

            # 记录该epoch的平均训练损失
            avg_train_loss = np.mean(epoch_losses)
            train_losses.append(avg_train_loss)

            # 验证集（整体计算，不分批）
            y_val_pred = self.forward(X_val)
            val_loss = np.mean((y_val_pred - y_val) ** 2)
            val_losses.append(val_loss)

            # 早停逻辑
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳权重
                best_weights = {
                    "W1": self.W1.copy(),
                    "b1": self.b1.copy(),
                    "W2": self.W2.copy(),
                    "b2": self.b2.copy(),
                }
            else:
                patience_counter += 1

            if epoch % 100 == 0:
                print(
                    f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, val_loss={val_loss:.6f}, "
                    f"best_val_loss={best_val_loss:.6f}, patience={patience_counter}/{patience}"
                )

            # 早停
            if patience_counter >= patience:
                print(f"\n早停触发！在epoch {epoch}停止训练")
                print(f"最佳验证损失: {best_val_loss:.6f}")
                # 恢复最佳权重
                self.W1 = best_weights["W1"]
                self.b1 = best_weights["b1"]
                self.W2 = best_weights["W2"]
                self.b2 = best_weights["b2"]
                break

        return train_losses, val_losses

    def predict(self, X):
        return self.forward(X)


# ========== 生成数据 ==========
np.random.seed(42)
X = np.random.uniform(-1.0, 1.0, 100000).reshape(-1, 1)
y = np.sqrt(1 - X**3 + X**5 + X**7)
# y = np.sin(X) + np.cos(X)

# 数据划分：60%训练，20%验证，20%测试
idx1 = int(0.8 * len(X))
idx2 = int(0.9 * len(X))
X_train, y_train = X[:idx1], y[:idx1]
X_val, y_val = X[idx1:idx2], y[idx1:idx2]
X_test, y_test = X[idx2:], y[idx2:]

# ========== 训练模型 ==========
# 建议使用合理的学习率和早停机制
mlp = MLP(input_dim=1, hidden_dim=10, output_dim=1, lr=0.03, batch_size=256)
train_losses, val_losses = mlp.train(
    X_train, y_train, X_val, y_val, epochs=1000, patience=50
)

# ========== 测试与可视化 ==========
y_pred = mlp.predict(X_test)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.title("Loss Curve")

plt.subplot(1, 2, 2)
plt.scatter(X_test, y_test, color="blue", label="True")
plt.scatter(X_test, y_pred, color="red", label="Predicted", s=10)
plt.legend()
plt.title("MLP Fit: sin(x) + cos(x)")
plt.show()
