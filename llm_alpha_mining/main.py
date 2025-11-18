"""Main entry point for Simple LLM Alpha Mining."""

import os

# Suppress NumExpr logs before importing any libraries that use it
os.environ["NUMEXPR_MAX_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

import logging
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_alpha_mining.optimizer import SimpleFactorOptimizer

import config


logger = logging.getLogger(__name__)


def main(
    num_trees: int = 100000,
    custom_prompt: str = """
    回测频率为每5分钟输出一次信号，预测周期为15分钟,即每5分钟预测一次未来15分钟收益率,计算当前时刻的因子值对未来15分钟收益率的指标，如ic,rankic,sharpe,ar等。
    使用时序算子时的回看窗口参数(window)只能在以下窗口中选择: [3,6,12,24,48,96]（单位：5分钟,即过去[15,30,60,120,240,480]分钟）
    优质因子: abs(sharpe)>1.5 ,abs(ar)>0.1,turnover_rate<0.85
    要求：
    1. 表达式适度简短，避免过长嵌套,一个表达式内算子5个左右最好，不要超过10个
    2. 多尝试很少使用的算子和字段的组合
    3. 多使用ema,mean,sum,std,skew,kurt,mom,rsi,corr,wmean,imbalance等算子
    4. 多在原始字段上做计算，因为预测周期和频率是相同的
    5. 一定检查表达式是否符合语法规范，括号是否一一匹配。用到的算子和字段是否在数据字段文档中。
    """,
):
    logger.info(f"Mining {num_trees} trees")
    if custom_prompt:
        logger.info(f"Custom prompt: {custom_prompt}")

    try:
        # Initialize optimizer
        optimizer = SimpleFactorOptimizer(custom_prompt=custom_prompt)

        # Run mining
        trees = optimizer.run(num_trees=num_trees)

        logger.info(f"Quality trees found: {len(trees)}")

        if trees:
            logger.info("Top trees by AR:")
            sorted_trees = sorted(trees, key=lambda t: abs(t.best_ar), reverse=True)
            for i, tree in enumerate(sorted_trees[:5], 1):
                logging.info(
                    f"{i}. Tree {tree.tree_id}: "
                    f"Sharpe={tree.best_sharpe:.4f}, AR={tree.best_ar:.4f}"
                )
                if tree.best_ar_node:
                    logging.info(f"   Expression: {tree.best_ar_node.expression}")

    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":

    main()
