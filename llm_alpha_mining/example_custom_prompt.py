"""Example of using custom prompt in factor mining."""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress NumExpr logs
os.environ["NUMEXPR_MAX_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

import config  # noqa: F401
from llm_alpha_mining.main import main

if __name__ == "__main__":
    # Example 1: Basic usage without custom prompt
    # main(num_trees=10)

    # Example 2: Focus on order flow imbalance
    custom_prompt_1 = """
    本轮挖掘重点关注订单流不平衡（order flow imbalance）相关的因子。
    优先使用以下字段：
    - @amt_imb, @cnt_imb (基础不平衡度)
    - @huge_amt_imb, @large_cnt_imb (大单不平衡度)
    - @amt_imb_5/10/30/60 (累积订单流)
    """
    # main(num_trees=10, custom_prompt=custom_prompt_1)

    # Example 3: Focus on volatility and momentum
    custom_prompt_2 = """
    本轮挖掘重点关注波动率与动量结合的因子。
    要求：
    1. 必须同时使用价格动量和波动率指标
    2. 优先使用 ts_std, ts_skew, ts_kurt 等高阶统计量
    3. 可以考虑条件筛选，如在高波动时增强动量信号
    """
    # main(num_trees=10, custom_prompt=custom_prompt_2)

    # Example 4: Focus on large order tracking
    custom_prompt_3 = """
    本轮挖掘重点关注大单追踪策略。
    核心思路：
    - 使用 @huge_amt_rt (大单占比) 识别机构资金
    - 结合 @huge_amt_imb (大单买卖不平衡) 判断方向
    - 可以使用 ts_corr 计算大单与价格的相关性
    表达式尽量简洁，不超过3层嵌套。
    """
    # main(num_trees=10, custom_prompt=custom_prompt_3)

    # Example 5: Avoid complex nested expressions
    custom_prompt_4 = """
    本轮挖掘要求：
    1. 表达式必须非常简洁，最多2层嵌套
    2. 优先使用预计算的衍生字段（如 @price_mom_30, @vwap_pos_30 等）
    3. 使用简单的四则运算组合多个信号
    4. 避免使用复杂的高阶算子
    """
    main(num_trees=10, custom_prompt=custom_prompt_4)

    # Example 6: Focus on specific technical indicators
    custom_prompt_5 = """
    本轮挖掘重点关注技术指标改进：
    - 基于 RSI 指标变种（使用 ts_rsi）
    - 结合布林带思想（价格相对移动平均线的标准差距离）
    - 可以使用 if 条件进行信号过滤
    目标是找到稳定的反转或趋势跟随信号。
    """
    # main(num_trees=10, custom_prompt=custom_prompt_5)
