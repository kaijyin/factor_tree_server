"""Main entry point for Simple LLM Alpha Mining."""

import os

# Suppress NumExpr logs before importing any libraries that use it
os.environ["NUMEXPR_MAX_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

import argparse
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
    本轮挖掘重点关注与波动率，成交数，成交量,成交额有关的因子。
    要求：
    1. 表达式适度简短，避免过长嵌套,一个表达式内算子5个左右最好，不要超过10个
    2. 多尝试很少使用的算子和字段的组合
    3. 不要用大单相关的字段
    """,
):
    #     2. 不要用imb和大单相关的字段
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
