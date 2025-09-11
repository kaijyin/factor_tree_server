#!/bin/bash

# LSTM模型运行脚本
# 用法: ./run_lstm_model.sh [test|train]

set -e

echo "🚀 LSTM金融回归模型运行脚本"
echo "==============================="

# 检查参数
MODE=${1:-"train"}

case $MODE in
    "test")
        echo "📋 运行LSTM模型测试..."
        python test_lstm_model.py
        ;;
    "train")
        echo "🏋️  开始训练LSTM模型..."
        python -m model.lstm_model
        ;;
    *)
        echo "❌ 未知模式: $MODE"
        echo "用法: $0 [test|train]"
        echo "  test  - 运行模型测试"
        echo "  train - 开始模型训练"
        exit 1
        ;;
esac

echo "✅ 完成!"
