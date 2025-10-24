"""Main optimizer for factor tree exploration."""

from __future__ import annotations
import logging
import json
from pathlib import Path
from typing import List, Optional, Dict

from .llm_client import LLMClient
from .mcp_client import MCPClient
from .tree_node import TreeNode, FactorTree
from .evaluator import is_quality_factor
from .settings import settings
from .prompts import (
    SYSTEM_PROMPT,
    ROOT_GENERATION_PROMPT,
    OPTIMIZATION_PROMPT,
    build_context_from_trees,
    FACTOR_GENERATION_TOOL,
)

logger = logging.getLogger(__name__)


class SimpleFactorOptimizer:
    """Simplified factor optimizer using tree-based exploration."""

    def __init__(self):
        self.llm_client = LLMClient()
        self.mcp_client = MCPClient()
        self.trees: List[FactorTree] = []
        self.failed_roots: List[Dict] = []  # Track failed root nodes
        self.next_node_id = 0
        self.next_tree_id = 0

        # Global best metrics across all trees
        self.global_best_sharpe = 0.0
        self.global_best_ar = 0.0

        # Create output directory
        self.output_dir = Path(settings.output_dir)
        self.output_dir.mkdir(exist_ok=True)

        logger.info(f"Initialized SimpleFactorOptimizer, output dir: {self.output_dir}")

    def _get_next_node_id(self) -> int:
        """Get next node ID."""
        node_id = self.next_node_id
        self.next_node_id += 1
        return node_id

    def _get_next_tree_id(self) -> int:
        """Get next tree ID."""
        tree_id = self.next_tree_id
        self.next_tree_id += 1
        return tree_id

    def _call_llm_tool(self, system: str, user: str) -> Optional[Dict]:
        """
        Call LLM with tool to generate factor.

        Returns:
            Dict with 'expression' and 'reasoning' keys, or None if failed
        """
        try:
            # Call LLM with tool
            tool_call = self.llm_client.chat_with_tools(
                system=system,
                user=user,
                tools=[FACTOR_GENERATION_TOOL],
                tool_choice="required",
            )

            # Check tool name
            if tool_call["name"] != "generate_factor":
                logger.error(f"Unexpected tool name: {tool_call['name']}")
                return None

            # Extract arguments
            args = tool_call["arguments"]
            expression = args.get("expression", "").strip()
            reasoning = args.get("reasoning", "").strip()

            if not expression or not reasoning:
                logger.error(f"Missing expression or reasoning in tool call")
                return None

            return {"expression": expression, "reasoning": reasoning}

        except Exception as e:
            logger.error(f"Failed to call LLM tool: {e}")
            return None

    def generate_root_factor(self) -> Optional[TreeNode]:
        """Generate a root factor using LLM."""
        logger.info("Generating root factor...")

        context = build_context_from_trees(self.trees, self.failed_roots)
        logger.info(f"Context: {context}")

        user_prompt = ROOT_GENERATION_PROMPT.format(context=context)

        try:
            parsed = self._call_llm_tool(SYSTEM_PROMPT, user_prompt)

            if parsed is None:
                logger.error("Failed to get factor from LLM")
                return None

            expression = parsed["expression"]
            reasoning = parsed["reasoning"]

            tree_id = self.next_tree_id
            reason = f"SimpleLLM-T{tree_id}-Root: {reasoning}"
            result = self.mcp_client.evaluate_factor(expression, reason)

            if "error" in result:
                logger.error(f"Root factor evaluation failed: {result['error']}")
                return None

            sharpe = result.get("sharpe_ratio", 0.0)
            ar = result.get("annual_return", 0.0)

            if sharpe < 0 and abs(sharpe) > settings.min_sharpe_threshold:
                logger.info(f"Sharpe is negative ({sharpe:.4f}), taking minus")
                new_expression = f"minus({expression})"
                reasoning += " [取负]"

                reason = f"SimpleLLM-T{tree_id}-Root[Minus]: {reasoning}"
                result = self.mcp_client.evaluate_factor(new_expression, reason)
                if "error" not in result:
                    expression = new_expression
                    sharpe = result.get("sharpe_ratio", 0.0)
                    ar = result.get("annual_return", 0.0)

            root = TreeNode(
                node_id=self._get_next_node_id(),
                depth=0,
                expression=expression,
                reasoning=reasoning,
                optimization_direction="root",
                backtest_result=result,
                sharpe=sharpe,
                ar=ar,
                is_quality=is_quality_factor(sharpe),
            )

            logger.info(
                f"Root node created - Sharpe: {sharpe:.4f}, AR: {ar:.4f}, "
                f"Quality: {root.is_quality}"
            )

            return root

        except Exception as e:
            logger.error(f"Failed to generate root factor: {e}", exc_info=True)
            return None

    def optimize_factor(
        self, parent: TreeNode, optimization_direction: str
    ) -> Optional[TreeNode]:
        """
        Optimize a factor in a specific direction.

        Args:
            parent: Parent node to optimize from
            optimization_direction: "improve_return" or "improve_stability"
        """
        logger.info(
            f"Optimizing from node {parent.node_id} "
            f"(direction: {optimization_direction})"
        )

        # Build context from existing trees and failed roots
        context = build_context_from_trees(self.trees, self.failed_roots)

        # Build optimization goal text
        if optimization_direction == "improve_return":
            goal = "提升预测能力（提高年化收益AR的绝对值）"
        else:
            goal = "提高稳定性（提高Sharpe的绝对值）"

        # Get path info
        path_info = parent.format_path_for_prompt()

        # Generate prompt
        user_prompt = OPTIMIZATION_PROMPT.format(
            optimization_goal=goal,
            path_info=path_info,
            context=context,
        )

        try:
            # Call LLM with tool to generate optimized factor
            parsed = self._call_llm_tool(SYSTEM_PROMPT, user_prompt)

            if parsed is None:
                logger.error("Failed to get optimized factor from LLM")
                return None

            expression = parsed["expression"]
            reasoning = parsed["reasoning"]

            logger.info(f"Generated optimized expression: {expression}")
            # logger.info(f"Reasoning: {reasoning}")

            # Evaluate the factor using MCP client
            # Build reason with tree structure info
            path = parent.get_path_from_root()
            tree_id = path[0].node_id  # Root node ID as tree identifier
            depth = parent.depth + 1
            opt_short = "AR" if optimization_direction == "improve_return" else "Sharpe"
            reason = f"SimpleLLM-T{tree_id}-D{depth}-{opt_short}: {reasoning}"
            result = self.mcp_client.evaluate_factor(expression, reason)

            if "error" in result:
                logger.error(f"Optimized factor evaluation failed: {result['error']}")
                return None

            # Check if sharpe is negative but |sharpe| > 1.5
            sharpe = result.get("sharpe_ratio", 0.0)
            ar = result.get("annual_return", 0.0)

            if sharpe < 0 and abs(sharpe) > settings.min_sharpe_threshold:
                logger.info(f"Sharpe is negative ({sharpe:.4f}), taking minus")
                new_expression = f"minus({expression})"
                reasoning += " [取负]"

                # Re-evaluate
                reason = (
                    f"SimpleLLM-T{tree_id}-D{depth}-{opt_short}[Minus]: {reasoning}"
                )
                result = self.mcp_client.evaluate_factor(new_expression, reason)
                if "error" not in result:
                    expression = new_expression
                    sharpe = result.get("sharpe_ratio", 0.0)
                    ar = result.get("annual_return", 0.0)

            # Create child node
            child = TreeNode(
                node_id=self._get_next_node_id(),
                depth=parent.depth + 1,
                expression=expression,
                reasoning=reasoning,
                optimization_direction=optimization_direction,
                backtest_result=result,
                sharpe=sharpe,
                ar=ar,
                parent=parent,
                is_quality=is_quality_factor(sharpe),
            )

            logger.info(
                f"Child node created - Sharpe: {sharpe:.4f}, AR: {ar:.4f}, "
                f"Quality: {child.is_quality}"
            )

            return child

        except Exception as e:
            logger.error(f"Failed to optimize factor: {e}", exc_info=True)
            return None

    def should_continue_exploration(self, node: TreeNode, tree: FactorTree) -> bool:
        """
        Determine if we should continue exploring from this node.

        Greedy strategy: continue only if this node improves the tree's best metrics.
        """
        # Check depth limit and quality
        if node.depth >= settings.max_tree_depth:
            logger.info(
                f"Node {node.node_id} reached max depth {settings.max_tree_depth}"
            )
            return False

        if not node.is_quality:
            logger.info(
                f"Node {node.node_id} is not quality (|sharpe|={abs(node.sharpe):.4f} < {settings.min_sharpe_threshold})"
            )
            return False

        # Update global best for tracking purposes
        if abs(node.sharpe) > abs(self.global_best_sharpe):
            self.global_best_sharpe = node.sharpe
            logger.info(f"  -> New global best sharpe: {node.sharpe:.4f}")

        if abs(node.ar) > abs(self.global_best_ar):
            self.global_best_ar = node.ar
            logger.info(f"  -> New global best AR: {node.ar:.4f}")

        # Check if this node improves or maintains tree's best (not global best)
        # Note: node has already been added to tree, so tree.best_* may equal node's value
        improved = False

        if abs(node.sharpe) >= abs(tree.best_sharpe):
            logger.info(
                f"Node {node.node_id} maintains/improves tree {tree.tree_id} best sharpe: "
                f"{node.sharpe:.4f} (tree best: {tree.best_sharpe:.4f})"
            )
            improved = True

        if abs(node.ar) >= abs(tree.best_ar):
            logger.info(
                f"Node {node.node_id} maintains/improves tree {tree.tree_id} best AR: "
                f"{node.ar:.4f} (tree best: {tree.best_ar:.4f})"
            )
            improved = True

        return improved

    def explore_tree(self, root: TreeNode) -> FactorTree:
        """
        Explore a factor tree starting from root using recursive DFS.

        Binary tree structure:
        - Left child: improve_return
        - Right child: improve_stability
        """
        tree = FactorTree(
            tree_id=self._get_next_tree_id(),
            root=root,
        )
        tree.add_node(root)

        logger.info(f"Starting tree exploration from root node {root.node_id}")

        # Recursive DFS exploration
        self._explore_node(root, tree)

        logger.info(
            f"Tree {tree.tree_id} exploration complete. "
            f"Best Sharpe: {tree.best_sharpe:.4f}, Best AR: {tree.best_ar:.4f}"
        )

        return tree

    def _explore_node(self, node: TreeNode, tree: FactorTree) -> None:
        """Recursively explore from a node."""
        if node.explored:
            return

        node.explored = True

        # Check if we should continue
        if not self.should_continue_exploration(node, tree):
            logger.info(f"Stopping exploration at node {node.node_id}")
            return

        # Try both optimization directions
        for direction in ["improve_return", "improve_stability"]:
            child = self.optimize_factor(node, direction)

            if child is None:
                logger.warning(f"Failed to create child for direction {direction}")
                continue

            # Add child to tree
            node.children.append(child)
            tree.add_node(child)

            # Recursively explore child
            self._explore_node(child, tree)

    def run_single_tree(self) -> Optional[FactorTree]:
        """Generate and explore a single tree."""
        root = self.generate_root_factor()
        if root is None:
            logger.error("Failed to generate root factor")
            return None

        if not root.is_quality:
            logger.info(
                f"Root factor not quality (|sharpe|={abs(root.sharpe):.4f} < 1.5), "
                f"skipping tree exploration"
            )
            # Track failed root for context
            self.failed_roots.append(
                {
                    "expression": root.expression,
                    "sharpe": root.sharpe,
                    "ar": root.ar,
                }
            )
            return None

        # Explore tree
        tree = self.explore_tree(root)

        # Save tree if quality
        if tree.best_sharpe_node and tree.best_sharpe_node.is_quality:
            self.trees.append(tree)
            tree_file = self.output_dir / f"{tree.tree_id}.json"
            tree.save_to_file(str(tree_file))
            logger.info(f"Saved quality tree to {tree_file}")

        return tree

    def run(self, num_trees: int = 10) -> List[FactorTree]:
        """
        Run the optimizer for multiple trees.

        Args:
            num_trees: Number of trees to explore
        """
        logger.info(f"Starting Simple LLM Alpha Mining - {num_trees} trees")

        for i in range(num_trees):
            logger.info(f"Tree {i+1}/{num_trees}")

            tree = self.run_single_tree()

            if tree is None:
                logger.info(f"Tree {i+1} not quality, continuing to next tree")

        logger.info(f"Total quality trees: {len(self.trees)}")
        logger.info(f"Global best Sharpe: {self.global_best_sharpe:.4f}")
        logger.info(f"Global best AR: {self.global_best_ar:.4f}")

        # Save summary
        self._save_summary()

        return self.trees

    def _save_summary(self) -> None:
        """Save a summary of all trees."""
        summary = {
            "total_trees": len(self.trees),
            "global_best_sharpe": self.global_best_sharpe,
            "global_best_ar": self.global_best_ar,
            "trees": [],
        }

        for tree in self.trees:
            tree_summary = {
                "tree_id": tree.tree_id,
                "best_sharpe": tree.best_sharpe,
                "best_ar": tree.best_ar,
                "num_nodes": len(tree.all_nodes),
            }

            # Add best AR path
            if tree.best_ar_node:
                path = tree.best_ar_node.get_path_from_root()
                tree_summary["best_ar_path"] = [
                    {
                        "expression": n.expression,
                        "reasoning": n.reasoning,
                        "direction": n.optimization_direction,
                        "sharpe": n.sharpe,
                        "ar": n.ar,
                    }
                    for n in path
                ]

            summary["trees"].append(tree_summary)

        summary_file = self.output_dir / "summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved summary to {summary_file}")
