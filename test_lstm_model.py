#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试LSTM模型的基本功能
"""

import numpy as np
import pandas as pd
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from model.lstm_model import LSTMFinanceRegressionModel

    print("✓ LSTM模型导入成功")
except ImportError as e:
    print(f"✗ LSTM模型导入失败: {e}")
    print("请确保已安装PyTorch: pip install torch scikit-learn")
    sys.exit(1)


def test_lstm_model():
    """测试LSTM模型的基本功能"""
    print("开始测试LSTM模型...")

    # 生成模拟数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 10

    # 创建时间索引
    dates = pd.date_range("2020-01-01", periods=n_samples, freq="1H")

    # 生成特征数据
    feature_names = [f"feature_{i}" for i in range(n_features)]
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features) * 0.1, index=dates, columns=feature_names
    )

    # 生成目标变量（使用前几个特征的线性组合加噪声）
    y = X.iloc[:, :3].sum(axis=1) + np.random.randn(n_samples) * 0.05
    y.name = "target"

    print(f"生成的数据形状: X={X.shape}, y={y.shape}")

    # 分割训练和测试数据
    split_idx = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # 进一步分割训练数据为训练和验证
    val_split_idx = int(0.8 * len(X_train))
    X_train_split, X_val = X_train.iloc[:val_split_idx], X_train.iloc[val_split_idx:]
    y_train_split, y_val = y_train.iloc[:val_split_idx], y_train.iloc[val_split_idx:]

    print(f"训练数据: X_train={X_train_split.shape}, y_train={y_train_split.shape}")
    print(f"验证数据: X_val={X_val.shape}, y_val={y_val.shape}")
    print(f"测试数据: X_test={X_test.shape}, y_test={y_test.shape}")

    # 创建并训练LSTM模型
    model = LSTMFinanceRegressionModel(
        sequence_length=20,  # 较短的序列长度用于测试
        hidden_size=32,  # 较小的隐层大小
        num_layers=1,  # 单层LSTM
        dropout=0.1,
        learning_rate=0.01,
        batch_size=16,
        num_epochs=20,  # 较少的训练轮数
        early_stopping_patience=5,
        verbose=True,
    )

    print("开始训练LSTM模型...")
    try:
        model.fit(
            X_train_split,
            y_train_split,
            X_val=X_val,
            y_val=y_val,
            early_stopping_rounds=5,
        )
        print("✓ 模型训练成功")
    except Exception as e:
        print(f"✗ 模型训练失败: {e}")
        return False

    # 进行预测
    print("进行预测...")
    try:
        y_pred = model.predict(X_test)
        print(f"✓ 预测成功，预测结果形状: {y_pred.shape}")
        print(f"预测值范围: [{y_pred.min():.4f}, {y_pred.max():.4f}]")
        print(f"实际值范围: [{y_test.min():.4f}, {y_test.max():.4f}]")

        # 计算简单的评估指标
        from sklearn.metrics import mean_squared_error, r2_score

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"MSE: {mse:.6f}")
        print(f"R²: {r2:.6f}")

    except Exception as e:
        print(f"✗ 预测失败: {e}")
        return False

    # 检查特征重要性
    if hasattr(model, "feature_importance_") and model.feature_importance_ is not None:
        print("✓ 特征重要性计算成功")
        print("前5个重要特征:")
        top_features = model.feature_importance_.nlargest(5)
        for feat, imp in top_features.items():
            print(f"  {feat}: {imp:.4f}")

    print("✓ LSTM模型测试完成！")
    return True


if __name__ == "__main__":
    success = test_lstm_model()
    if success:
        print("\n🎉 所有测试通过！LSTM模型可以正常使用。")
    else:
        print("\n❌ 测试失败，请检查错误信息。")
