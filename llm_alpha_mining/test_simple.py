"""Simple test script for the optimizer."""

import logging
import sys
from pathlib import Path

# Add parent directory to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from simple_llm_alpha_mining.optimizer import SimpleFactorOptimizer

# Setup simple logging - root logger at INFO to avoid third-party DEBUG logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

# Set our own module to INFO
logging.getLogger("simple_llm_alpha_mining").setLevel(logging.INFO)


def main():
    """Test the optimizer with a single tree."""
    print("=" * 80)
    print("Testing Simple LLM Alpha Mining")
    print("=" * 80)

    optimizer = SimpleFactorOptimizer()

    # Run a single tree
    print("\nGenerating and exploring one tree...")
    tree = optimizer.run_single_tree()

    if tree:
        print("\n" + "=" * 80)
        print("Tree exploration successful!")
        print(f"Tree ID: {tree.tree_id}")
        print(f"Number of nodes: {len(tree.all_nodes)}")
        print(f"Best Sharpe: {tree.best_sharpe:.4f}")
        print(f"Best IC: {tree.best_ic:.4f}")

        if tree.best_ic_node:
            print("\nBest IC path:")
            path = tree.best_ic_node.get_path_from_root()
            for node in path:
                print(f"  [{node.optimization_direction}] {node.expression}")
                print(f"    Sharpe: {node.sharpe:.4f}, IC: {node.ic:.4f}")
        print("=" * 80)
    else:
        print("\nNo quality tree generated")


if __name__ == "__main__":
    main()
