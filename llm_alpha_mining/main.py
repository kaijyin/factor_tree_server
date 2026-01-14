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
    回测频率为每1分钟输出一次信号，预测周期为10分钟后的收益率。
    因为字段频率为1分钟，而要预测10分钟后的收益率，需要用到时序算子(ts_xxx)来对过去连续的数据进行归纳捕捉信号，再结合其他类型的算子，来捕捉未来的价格变化趋势。
    使用时序算子(ts_xxx)时的回看窗口参数(window)只能在以下窗口中选择: [5,10,30,60,240]（单位：1分钟）
    优质因子: abs(sharpe)>3
    要求：
    1. 表达式适度简短，避免过长嵌套,一个表达式内算子字段5个以内最好，不要超过10个
    2. 多尝试很少使用的算子和字段的组合，避免千篇一律
    3. 选择的字段再重点配合收益率，成交量，订单不平衡，大小单，波动率等字段进行创造性组合。
    4. 一定检查表达式是否符合语法规范，括号是否一一匹配。用到的算子和字段是否在数据字段文档中。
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
