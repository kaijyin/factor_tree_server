"""Main optimizer for factor tree exploration."""

from __future__ import annotations
import logging
import json
from pathlib import Path
from typing import List, Optional, Dict

from .llm_client import LLMClient
from .mcp_client import MCPClient
from .tree_node import TreeNode, FactorTree
from .settings import settings
from .prompts import (
    SYSTEM_PROMPT,
    ROOT_GENERATION_PROMPT,
    OPTIMIZATION_PROMPT,
    build_context_from_trees,
    get_factor_generation_tool,
)

logger = logging.getLogger(__name__)


# 指标名到优化方向的映射
FEATURE_TO_DIRECTION = {
    "ic": "improve_ic",
    "sharpe": "improve_sharpe",
    "turnover_rate": "improve_turnover",
    "ar": "improve_ar",
}

# 优化方向到指标名的映射
DIRECTION_TO_FEATURE = {v: k for k, v in FEATURE_TO_DIRECTION.items()}


def get_active_optimization_directions() -> List[str]:
    """根据 optimize_features 配置获取激活的优化方向列表。"""
    directions = []
    for feature, config in settings.optimize_features.items():
        if config.get("optimize", False) and feature in FEATURE_TO_DIRECTION:
            directions.append(FEATURE_TO_DIRECTION[feature])
    return directions


def is_quality_factor(metrics: Dict[str, float]) -> bool:
    """根据 optimize_features 配置检查因子是否符合候选条件。"""
    for feature, config in settings.optimize_features.items():
        if not config.get("optimize", False):
            continue

        value = metrics.get(feature, 0.0)

        # turnover_rate 是越小越好，其他指标越大越好
        if feature == "turnover_rate":
            max_value = config.get("max_value", float("inf"))
            if value > max_value:
                return False
        else:
            min_value = config.get("min_value", 0.0)
            if abs(value) < min_value:
                return False

    return True


def _count_left_brackets(expression: str) -> int:
    """统计表达式中左括号的数量。"""
    return expression.count("(")


def _is_expression_too_complex(expression: str, max_brackets: int = 10) -> bool:
    """检查表达式是否过于复杂（左括号数量超过阈值）。"""
    count = _count_left_brackets(expression)
    return count > max_brackets


class SimpleFactorOptimizer:
    """Simplified factor optimizer using tree-based exploration."""

    def __init__(self, custom_prompt: str = ""):
        """
        Initialize optimizer.

        Args:
            custom_prompt: Custom prompt to append to all LLM requests
        """
        self.llm_client = LLMClient()
        self.mcp_client = MCPClient()
        self.trees: List[FactorTree] = []
        self.failed_roots: List[Dict] = []  # Track failed root nodes
        self.next_node_id = 0
        self.next_tree_id = 0
        self.custom_prompt = custom_prompt  # Store custom prompt

        # Global best metrics across all trees
        self.global_best_sharpe = 0.0
        self.global_best_ic = 0.0
        self.global_best_turnover_rate = float("inf")  # Lower is better

        # Create output directory
        self.output_dir = Path(settings.output_dir)
        self.output_dir.mkdir(exist_ok=True)

        logger.info(f"Initialized SimpleFactorOptimizer, output dir: {self.output_dir}")
        if custom_prompt:
            logger.info(f"Using custom prompt: {custom_prompt}")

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

    def _call_llm_tool(self, system: str, user: str) -> Optional[List[Dict]]:
        """
        Call LLM with tool to generate multiple candidate factors.

        Returns:
            List of dicts with 'expression' and 'reasoning' keys, or None if failed
        """
        try:
            expected_num = settings.num_candidates_per_generation

            # Call LLM with tool
            tool_call = self.llm_client.chat_with_tools(
                system=system,
                user=user,
                tools=[get_factor_generation_tool()],
                tool_choice="required",
            )

            # Check tool name
            if tool_call["name"] != "generate_factors":
                logger.error(f"Unexpected tool name: {tool_call['name']}")
                return None

            # Extract arguments
            args = tool_call["arguments"]
            factors = args.get("factors", [])

            if not factors:
                logger.error("No factors returned from LLM")
                return None

            if len(factors) != expected_num:
                logger.warning(
                    f"Expected {expected_num} factors, got {len(factors)}. "
                    f"Will use all valid factors."
                )

            # Validate each factor
            result = []
            for i, factor in enumerate(factors):
                expression = factor.get("expression", "").strip()
                reasoning = factor.get("reasoning", "").strip()

                if not expression or not reasoning:
                    logger.error(f"Missing expression or reasoning in factor {i+1}")
                    continue

                result.append({"expression": expression, "reasoning": reasoning})

            if len(result) == 0:
                logger.error("No valid factors in tool call")
                return None

            return result

        except Exception as e:
            logger.error(f"Failed to call LLM tool: {e}")
            return None

    def generate_root_factor(self) -> Optional[TreeNode]:
        """Generate a root factor using LLM - generates multiple candidates and picks best by |sharpe|."""
        num_candidates = settings.num_candidates_per_generation
        logger.info(f"Generating root factor (with {num_candidates} candidates)...")

        context = build_context_from_trees(self.trees, self.failed_roots)
        logger.info(f"Context: {context}")

        user_prompt = ROOT_GENERATION_PROMPT.format(context=context)

        # Append custom prompt if provided
        if self.custom_prompt:
            user_prompt = f"{user_prompt}\n\n## 额外要求\n{self.custom_prompt}"

        try:
            # Get candidate factors from LLM
            factors = self._call_llm_tool(SYSTEM_PROMPT, user_prompt)

            if factors is None or len(factors) == 0:
                logger.error("Failed to get factors from LLM")
                return None

            tree_id = self.next_tree_id
            num_candidates = len(factors)
            logger.info(f"Evaluating {num_candidates} candidate root factors...")

            # Evaluate all candidates
            candidates = []
            for i, factor in enumerate(factors):
                expression = factor["expression"]
                reasoning = factor["reasoning"]

                logger.info(f"  Candidate {i+1}: {expression[:80]}...")

                # 检查表达式复杂度
                if _is_expression_too_complex(expression):
                    bracket_count = _count_left_brackets(expression)
                    logger.warning(
                        f"  -> 表达式过于复杂（左括号数量={bracket_count}>10），跳过"
                    )
                    continue

                reason = f"SimpleLLM-T{tree_id}-Root-C{i+1}: {reasoning}"
                result = self.mcp_client.evaluate_factor(expression, reason)

                if "error" in result:
                    logger.error(f"  -> Evaluation failed: {result['error']}")
                    continue

                sharpe = result.get("sharpe_ratio", 0.0)
                ic = result.get("ic", 0.0)
                ar = result.get("annual_return", 0.0)
                turnover_rate = result.get("turnover_rate", 0.0)

                logger.info(
                    f"  -> Sharpe: {sharpe:.4f}, IC: {ic:.4f}, AR: {ar:.4f}, Turnover: {turnover_rate:.4f}"
                )

                # Build metrics dict for quality check
                metrics = {
                    "sharpe": sharpe,
                    "ic": ic,
                    "ar": ar,
                    "turnover_rate": turnover_rate,
                }

                # Try taking minus if ic is negative but strong
                if ic < 0 and is_quality_factor(metrics):
                    logger.info(f"  -> Trying minus (ic={ic:.4f})")
                    new_expression = f"minus({expression})"
                    new_reasoning = reasoning + " [取负]"

                    reason_minus = (
                        f"SimpleLLM-T{tree_id}-Root-C{i+1}[Minus]: {new_reasoning}"
                    )
                    result_minus = self.mcp_client.evaluate_factor(
                        new_expression, reason_minus
                    )

                    if "error" not in result_minus:
                        sharpe_minus = result_minus.get("sharpe_ratio", 0.0)
                        ic_minus = result_minus.get("ic", 0.0)
                        ar_minus = result_minus.get("annual_return", 0.0)
                        turnover_rate_minus = result_minus.get("turnover_rate", 0.0)
                        logger.info(
                            f"  -> After minus: Sharpe: {sharpe_minus:.4f}, IC: {ic_minus:.4f}, AR: {ar_minus:.4f}, Turnover: {turnover_rate_minus:.4f}"
                        )

                        expression = new_expression
                        reasoning = new_reasoning
                        result = result_minus
                        sharpe = sharpe_minus
                        ic = ic_minus
                        ar = ar_minus
                        turnover_rate = turnover_rate_minus

                candidates.append(
                    {
                        "expression": expression,
                        "reasoning": reasoning,
                        "result": result,
                        "sharpe": sharpe,
                        "ic": ic,
                        "ar": ar,
                        "turnover_rate": turnover_rate,
                    }
                )

            if len(candidates) == 0:
                logger.error("No valid candidate factors")
                return None

            # Select best candidate by absolute ic (ic is the most important metric)
            best = max(candidates, key=lambda c: abs(c["ic"]))
            logger.info(f"Selected best candidate by |ic|: {best['ic']:.4f}")

            # Record failed candidates (those not selected and not meeting quality threshold)
            for candidate in candidates:
                # Skip the selected best candidate
                if candidate == best:
                    continue

                # Build metrics dict for quality check
                candidate_metrics = {
                    "sharpe": candidate["sharpe"],
                    "ic": candidate["ic"],
                    "ar": candidate.get("ar", 0.0),
                    "turnover_rate": candidate["turnover_rate"],
                }

                # Record if not quality
                if not is_quality_factor(candidate_metrics):
                    self.failed_roots.append(
                        {
                            "expression": candidate["expression"],
                            "reasoning": candidate["reasoning"],
                            "sharpe": candidate["sharpe"],
                            "ic": candidate["ic"],
                            "ar": candidate.get("ar", 0.0),
                        }
                    )
                    logger.info(
                        f"  -> Recorded failed candidate: Sharpe={candidate['sharpe']:.4f}, "
                        f"IC={candidate['ic']:.4f}, AR={candidate.get('ar', 0.0):.4f}"
                    )

            # Build metrics dict for quality check
            best_metrics = {
                "sharpe": best["sharpe"],
                "ic": best["ic"],
                "ar": best.get("ar", 0.0),
                "turnover_rate": best.get("turnover_rate", 0.0),
            }

            root = TreeNode(
                node_id=self._get_next_node_id(),
                depth=0,
                expression=best["expression"],
                reasoning=best["reasoning"],
                optimization_direction="root",
                backtest_result=best["result"],
                sharpe=best["sharpe"],
                ic=best["ic"],
                ar=best.get("ar", 0.0),
                turnover_rate=best.get("turnover_rate", 0.0),
                is_quality=is_quality_factor(best_metrics),
            )

            logger.info(
                f"Root node created - Sharpe: {root.sharpe:.4f}, IC: {root.ic:.4f}, "
                f"AR: {root.ar:.4f}, Turnover: {root.turnover_rate:.4f}, Quality: {root.is_quality}"
            )

            return root

        except Exception as e:
            logger.error(f"Failed to generate root factor: {e}", exc_info=True)
            return None

    def optimize_factor(
        self, parent: TreeNode, optimization_direction: str
    ) -> Optional[TreeNode]:
        """
        Optimize a factor in a specific direction - generates multiple candidates and picks best.

        Selection strategy:
        - If parent is root (depth=0): pick by max sharpe (not abs)
        - If improve_return: pick by max IC
        - If improve_stability: pick by max sharpe (not abs)
        - If improve_turnover: pick by min turnover_rate

        Args:
            parent: Parent node to optimize from
            optimization_direction: "improve_return", "improve_stability", or "improve_turnover"
        """
        num_candidates = settings.num_candidates_per_generation
        logger.info(
            f"Optimizing from node {parent.node_id} (depth={parent.depth}) "
            f"(direction: {optimization_direction}, {num_candidates} candidates)"
        )

        # Build context from existing trees and failed roots
        context = build_context_from_trees(self.trees, self.failed_roots)

        # Build optimization goal text based on direction
        goal_map = {
            "improve_ic": "提升预测能力（提高IC的绝对值）",
            "improve_sharpe": "提高稳定性（提高Sharpe的绝对值）",
            "improve_turnover": "降低换手率（降低turnover_rate）",
            "improve_ar": "提升年化收益（提高Annual Return的绝对值）",
        }
        goal = goal_map.get(optimization_direction, "优化因子")

        # Get path info
        path_info = parent.format_path_for_prompt()

        # Generate prompt
        user_prompt = OPTIMIZATION_PROMPT.format(
            optimization_goal=goal,
            path_info=path_info,
            context=context,
        )

        # Append custom prompt if provided
        if self.custom_prompt:
            user_prompt = f"{user_prompt}\n\n## 额外要求\n{self.custom_prompt}"

        try:
            # Call LLM with tool to generate optimized factors
            factors = self._call_llm_tool(SYSTEM_PROMPT, user_prompt)

            if factors is None or len(factors) == 0:
                logger.error("Failed to get optimized factors from LLM")
                return None

            # Build reason with tree structure info
            path = parent.get_path_from_root()
            tree_id = path[0].node_id  # Root node ID as tree identifier
            depth = parent.depth + 1
            # Map direction to short name for logging
            opt_short_map = {
                "improve_ic": "IC",
                "improve_sharpe": "Sharpe",
                "improve_turnover": "Turnover",
                "improve_ar": "AR",
            }
            opt_short = opt_short_map.get(optimization_direction, "Opt")

            num_candidates = len(factors)
            logger.info(f"Evaluating {num_candidates} candidate optimized factors...")

            # Evaluate all candidates
            candidates = []
            for i, factor in enumerate(factors):
                expression = factor["expression"]
                reasoning = factor["reasoning"]

                logger.info(f"  Candidate {i+1}: {expression[:80]}...")

                # 检查表达式复杂度
                if _is_expression_too_complex(expression):
                    bracket_count = _count_left_brackets(expression)
                    logger.warning(
                        f"  -> 表达式过于复杂（左括号数量={bracket_count}>10），跳过"
                    )
                    continue

                reason = (
                    f"SimpleLLM-T{tree_id}-D{depth}-{opt_short}-C{i+1}: {reasoning}"
                )
                result = self.mcp_client.evaluate_factor(expression, reason)

                if "error" in result:
                    logger.error(f"  -> Evaluation failed: {result['error']}")
                    continue

                sharpe = result.get("sharpe_ratio", 0.0)
                ic = result.get("ic", 0.0)
                ar = result.get("annual_return", 0.0)
                turnover_rate = result.get("turnover_rate", 0.0)

                logger.info(
                    f"  -> Sharpe: {sharpe:.4f}, IC: {ic:.4f}, AR: {ar:.4f}, Turnover: {turnover_rate:.4f}"
                )

                # Build metrics dict for quality check
                metrics = {
                    "sharpe": sharpe,
                    "ic": ic,
                    "ar": ar,
                    "turnover_rate": turnover_rate,
                }

                # Try taking minus if ic is negative but strong
                if ic < 0 and is_quality_factor(metrics):
                    logger.info(f"  -> Trying minus (ic={ic:.4f})")
                    new_expression = f"minus({expression})"
                    new_reasoning = reasoning + " [取负]"

                    reason_minus = f"SimpleLLM-T{tree_id}-D{depth}-{opt_short}-C{i+1}[Minus]: {new_reasoning}"
                    result_minus = self.mcp_client.evaluate_factor(
                        new_expression, reason_minus
                    )

                    if "error" not in result_minus:
                        sharpe_minus = result_minus.get("sharpe_ratio", 0.0)
                        ic_minus = result_minus.get("ic", 0.0)
                        ar_minus = result_minus.get("annual_return", 0.0)
                        turnover_rate_minus = result_minus.get("turnover_rate", 0.0)
                        logger.info(
                            f"  -> After minus: Sharpe: {sharpe_minus:.4f}, IC: {ic_minus:.4f}, AR: {ar_minus:.4f}, Turnover: {turnover_rate_minus:.4f}"
                        )

                        expression = new_expression
                        reasoning = new_reasoning
                        result = result_minus
                        sharpe = sharpe_minus
                        ic = ic_minus
                        ar = ar_minus
                        turnover_rate = turnover_rate_minus

                candidates.append(
                    {
                        "expression": expression,
                        "reasoning": reasoning,
                        "result": result,
                        "sharpe": sharpe,
                        "ic": ic,
                        "ar": ar,
                        "turnover_rate": turnover_rate,
                    }
                )

            if len(candidates) == 0:
                logger.error("No valid candidate factors")
                return None

            # Select best candidate based on optimization direction
            if optimization_direction == "improve_ic":
                best = max(candidates, key=lambda c: c["ic"])
                logger.info(
                    f"Selected best candidate (improve_ic) by IC: {best['ic']:.4f}"
                )
            elif optimization_direction == "improve_sharpe":
                best = max(candidates, key=lambda c: c["sharpe"])
                logger.info(
                    f"Selected best candidate (improve_sharpe) by sharpe: {best['sharpe']:.4f}"
                )
            elif optimization_direction == "improve_turnover":
                best = min(
                    candidates, key=lambda c: c.get("turnover_rate", float("inf"))
                )
                logger.info(
                    f"Selected best candidate (improve_turnover) by turnover: {best.get('turnover_rate', 0.0):.4f}"
                )
            elif optimization_direction == "improve_ar":
                best = max(candidates, key=lambda c: c.get("ar", 0.0))
                logger.info(
                    f"Selected best candidate (improve_ar) by AR: {best.get('ar', 0.0):.4f}"
                )
            else:
                # Default: select by ic (ic is the most important metric)
                best = max(candidates, key=lambda c: c["ic"])
                logger.info(
                    f"Selected best candidate (default) by ic: {best['ic']:.4f}"
                )

            # Build metrics dict for quality check
            metrics = {
                "sharpe": best["sharpe"],
                "ic": best["ic"],
                "turnover_rate": best["turnover_rate"],
                "ar": best.get("ar", 0.0),
            }

            # Create child node
            child = TreeNode(
                node_id=self._get_next_node_id(),
                depth=parent.depth + 1,
                expression=best["expression"],
                reasoning=best["reasoning"],
                optimization_direction=optimization_direction,
                backtest_result=best["result"],
                sharpe=best["sharpe"],
                ic=best["ic"],
                ar=best.get("ar", 0.0),
                turnover_rate=best["turnover_rate"],
                parent=parent,
                is_quality=is_quality_factor(metrics),
            )

            logger.info(
                f"Child node created - Sharpe: {child.sharpe:.4f}, IC: {child.ic:.4f}, "
                f"AR: {child.ar:.4f}, Turnover: {child.turnover_rate:.4f}, Quality: {child.is_quality}"
            )

            return child

        except Exception as e:
            logger.error(f"Failed to optimize factor: {e}", exc_info=True)
            return None

    def should_continue_exploration(self, node: TreeNode, tree: FactorTree) -> bool:
        """
        Determine if we should continue exploring from this node.

        Greedy strategy: continue only if this node improves the tree's best metrics
        based on the features specified in settings.optimize_features with optimize=True.
        """
        # Check depth limit and quality
        if node.depth >= settings.max_tree_depth:
            logger.info(
                f"Node {node.node_id} reached max depth {settings.max_tree_depth}"
            )
            return False

        if not node.is_quality:
            logger.info(f"Node {node.node_id} is not quality")
            return False

        # Update global best for tracking purposes (only for features with optimize=True)
        optimize_features = settings.optimize_features

        if optimize_features.get("sharpe", {}).get("optimize", False):
            if abs(node.sharpe) > abs(self.global_best_sharpe):
                self.global_best_sharpe = node.sharpe
                logger.info(f"  -> New global best sharpe: {node.sharpe:.4f}")

        if optimize_features.get("ic", {}).get("optimize", False):
            if abs(node.ic) > abs(self.global_best_ic):
                self.global_best_ic = node.ic
                logger.info(f"  -> New global best IC: {node.ic:.4f}")

        if optimize_features.get("turnover_rate", {}).get("optimize", False):
            if node.turnover_rate < self.global_best_turnover_rate:
                self.global_best_turnover_rate = node.turnover_rate
                logger.info(
                    f"  -> New global best turnover rate: {node.turnover_rate:.4f}"
                )

        if optimize_features.get("ar", {}).get("optimize", False):
            if hasattr(node, "ar") and hasattr(self, "global_best_ar"):
                if node.ar > self.global_best_ar:
                    self.global_best_ar = node.ar
                    logger.info(f"  -> New global best AR: {node.ar:.4f}")

        # Check if this node improves or maintains tree's best (not global best)
        # Only check features with optimize=True in settings
        improved = False

        if optimize_features.get("sharpe", {}).get("optimize", False):
            if abs(node.sharpe) >= abs(tree.best_sharpe):
                logger.info(
                    f"Node {node.node_id} maintains/improves tree {tree.tree_id} best sharpe: "
                    f"{node.sharpe:.4f} (tree best: {tree.best_sharpe:.4f})"
                )
                improved = True

        if optimize_features.get("ic", {}).get("optimize", False):
            if abs(node.ic) >= abs(tree.best_ic):
                logger.info(
                    f"Node {node.node_id} maintains/improves tree {tree.tree_id} best IC: "
                    f"{node.ic:.4f} (tree best: {tree.best_ic:.4f})"
                )
                improved = True

        if optimize_features.get("turnover_rate", {}).get("optimize", False):
            if node.turnover_rate <= tree.best_turnover_rate:
                logger.info(
                    f"Node {node.node_id} maintains/improves tree {tree.tree_id} best turnover: "
                    f"{node.turnover_rate:.4f} (tree best: {tree.best_turnover_rate:.4f})"
                )
                improved = True

        if optimize_features.get("ar", {}).get("optimize", False):
            if hasattr(node, "ar") and hasattr(tree, "best_ar"):
                if node.ar >= tree.best_ar:
                    logger.info(
                        f"Node {node.node_id} maintains/improves tree {tree.tree_id} best AR: "
                        f"{node.ar:.4f} (tree best: {tree.best_ar:.4f})"
                    )
                    improved = True

        return improved

    def explore_tree(self, root: TreeNode) -> FactorTree:
        """
        Explore a factor tree starting from root using recursive DFS.

        Ternary tree structure:
        - Left child: improve_return
        - Middle child: improve_stability
        - Right child: improve_turnover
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
            f"Best Sharpe: {tree.best_sharpe:.4f}, Best IC: {tree.best_ic:.4f}, "
            f"Best Turnover: {tree.best_turnover_rate:.4f}"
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

        # Get active optimization directions from config
        active_directions = get_active_optimization_directions()
        if not active_directions:
            logger.warning("No active optimization directions configured")
            return

        # Try each active optimization direction
        for direction in active_directions:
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
                    "reasoning": root.reasoning,
                    "sharpe": root.sharpe,
                    "ic": root.ic,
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
        logger.info(f"Global best IC: {self.global_best_ic:.4f}")
        logger.info(f"Global best Turnover Rate: {self.global_best_turnover_rate:.4f}")

        # Save summary
        self._save_summary()

        return self.trees

    def _save_summary(self) -> None:
        """Save a summary of all trees."""
        summary = {
            "total_trees": len(self.trees),
            "total_failed_roots": len(self.failed_roots),
            "global_best_sharpe": self.global_best_sharpe,
            "global_best_ic": self.global_best_ic,
            "global_best_turnover_rate": self.global_best_turnover_rate,
            "trees": [],
            "failed_roots": self.failed_roots,
        }

        for tree in self.trees:
            tree_summary = {
                "tree_id": tree.tree_id,
                "best_sharpe": tree.best_sharpe,
                "best_ic": tree.best_ic,
                "best_turnover_rate": tree.best_turnover_rate,
                "num_nodes": len(tree.all_nodes),
            }

            # Add best IC path
            if tree.best_ic_node:
                path = tree.best_ic_node.get_path_from_root()
                tree_summary["best_ic_path"] = [
                    {
                        "expression": n.expression,
                        "reasoning": n.reasoning,
                        "direction": n.optimization_direction,
                        "sharpe": n.sharpe,
                        "ic": n.ic,
                    }
                    for n in path
                ]

            summary["trees"].append(tree_summary)

        summary_file = self.output_dir / "summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved summary to {summary_file}")
