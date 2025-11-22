"""
实盘交易系统

高度解耦的实盘交易系统，支持多交易所、多模型。

核心模块：
- core: 核心数据类型和工具
- market: 行情数据源（Binance, OKX）
- executor: 订单执行器（Binance, OKX）
- predictor: 预测模型（LGBM, MLP）
- modules: 业务模块（数据采集、因子计算、信号生成等）
- system: 主交易系统
"""

__version__ = "3.0.0"
__author__ = "AI Assistant"
