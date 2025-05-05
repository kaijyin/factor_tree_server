import os
import json
import numpy as np
import pandas as pd
import ccxt
import asyncio
import websockets
from datetime import datetime
import factor_tree_py as ft
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.double_ensemble import DoubleEnsembleClassifier
from trade import handle_signal
import config


# 加载模型
def load_model():
    model_dir = os.path.join(config.modeldir)
    with open(os.path.join(model_dir, "model_metadata.json"), "r") as f:
        metadata = json.load(f)
    model = DoubleEnsembleClassifier.load(model_dir)
    return model


# 创建因子树
def create_factor_tree(expression):
    stock_count = len(config.train_symbols)
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    return factor_tree


# 更新因子树并生成因子值
def update_factor_tree(factor_tree, kline_data):
    data = {
        "open": kline_data["open"],
        "high": kline_data["high"],
        "low": kline_data["low"],
        "close": kline_data["close"],
        "volume": kline_data["volume"],
    }
    return factor_tree.update(data)


# WebSocket 处理函数
async def handle_kline_data(symbol: str, model: DoubleEnsembleClassifier, factor_tree):
    uri = f"wss://stream.binance.com:9443/ws/{symbol}@kline_1m"
    async with websockets.connect(uri) as websocket:
        while True:
            response = await websocket.recv()
            kline_data = json.loads(response)["k"]["c"]  # 获取收盘价等数据
            kline_data = {
                "open": float(kline_data["o"]),
                "high": float(kline_data["h"]),
                "low": float(kline_data["l"]),
                "close": float(kline_data["c"]),
                "volume": float(kline_data["v"]),
            }

            # 更新因子树
            factor_values = update_factor_tree(factor_tree, kline_data)

            # 预测信号
            prob = model.predict_proba(factor_values)
            handle_signal(prob, symbol)


# 主函数
def main():
    model = load_model()
    expressions = ["ts_mean(@close, 5)"]
    factor_trees = {expr: create_factor_tree(expr) for expr in expressions}

    # 启动 WebSocket 处理
    target_symbol = config.target_symbol
    asyncio.get_event_loop().run_until_complete(
        handle_kline_data(target_symbol, model, factor_trees)
    )


if __name__ == "__main__":
    main()
