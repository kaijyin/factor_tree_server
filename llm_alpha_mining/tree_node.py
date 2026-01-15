"""Tree node structure for factor optimization."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import json


@dataclass
class TreeNode:
    """Represents a node in the factor optimization tree."""

    # Node identification
    node_id: int
    depth: int

    # Factor information
    expression: str
    reasoning: str
    optimization_direction: (
        str  # "root", "improve_return", "improve_stability", "improve_turnover"
    )

    # Backtest results
    backtest_result: Optional[Dict] = None
    sharpe: float = 0.0
    ic: float = 0.0  # information coefficient
    ar: float = 0.0  # annual return
    turnover_rate: float = 0.0

    # Tree structure
    parent: Optional[TreeNode] = None
    children: List[TreeNode] = field(default_factory=list)

    # Status
    is_quality: bool = False  # Whether |sharpe| > 1.5
    explored: bool = False

    def to_dict(self) -> Dict:
        """Convert node to dictionary for JSON serialization."""
        return {
            "node_id": self.node_id,
            "depth": self.depth,
            "expression": self.expression,
            "reasoning": self.reasoning,
            "optimization_direction": self.optimization_direction,
            "backtest_result": self.backtest_result,
            "sharpe": self.sharpe,
            "ic": self.ic,
            "ar": self.ar,
            "turnover_rate": self.turnover_rate,
            "is_quality": self.is_quality,
            "parent_id": self.parent.node_id if self.parent else None,
            "children_ids": [c.node_id for c in self.children],
        }

    def get_path_from_root(self) -> List[TreeNode]:
        """Get the path from root to this node."""
        path = []
        current = self
        while current is not None:
            path.insert(0, current)
            current = current.parent
        return path

    def format_path_for_prompt(self) -> str:
        """Format the path from root to this node for LLM prompt."""
        path = self.get_path_from_root()
        if len(path) == 1:
            # Root node
            return f"根节点:\n  表达式: {path[0].expression}\n  逻辑: {path[0].reasoning}\n  Sharpe: {path[0].sharpe:.4f}, IC: {path[0].ic:.4f}, AR: {path[0].ar:.4f}, Turnover: {path[0].turnover_rate:.4f}"

        # Format the iteration path
        lines = []
        for i, node in enumerate(path):
            if i == 0:
                lines.append(f"根节点:")
            else:
                lines.append(f"\n优化方向: {node.optimization_direction}")

            lines.append(f"  表达式: {node.expression}")
            lines.append(f"  逻辑: {node.reasoning}")
            lines.append(
                f"  Sharpe: {node.sharpe:.4f}, IC: {node.ic:.4f}, AR: {node.ar:.4f}, Turnover: {node.turnover_rate:.4f}"
            )

        return "\n".join(lines)


@dataclass
class FactorTree:
    """Represents a complete factor optimization tree."""

    tree_id: int
    root: TreeNode
    all_nodes: Dict[int, TreeNode] = field(default_factory=dict)

    # Global best metrics for this tree
    best_sharpe: float = 0.0
    best_ic: float = 0.0
    best_ar: float = 0.0
    best_turnover_rate: float = float("inf")  # Lower is better
    best_sharpe_node: Optional[TreeNode] = None
    best_ic_node: Optional[TreeNode] = None
    best_ar_node: Optional[TreeNode] = None
    best_turnover_node: Optional[TreeNode] = None

    def add_node(self, node: TreeNode) -> None:
        """Add a node to the tree."""
        self.all_nodes[node.node_id] = node

        # Update best metrics
        if abs(node.sharpe) > abs(self.best_sharpe):
            self.best_sharpe = node.sharpe
            self.best_sharpe_node = node

        if abs(node.ic) > abs(self.best_ic):
            self.best_ic = node.ic
            self.best_ic_node = node

        if abs(node.ar) > abs(self.best_ar):
            self.best_ar = node.ar
            self.best_ar_node = node

        if node.turnover_rate < self.best_turnover_rate:
            self.best_turnover_rate = node.turnover_rate
            self.best_turnover_node = node

    def to_dict(self) -> Dict:
        """Convert tree to dictionary for JSON serialization."""
        return {
            "tree_id": self.tree_id,
            "root": self.root.to_dict(),
            "all_nodes": {nid: node.to_dict() for nid, node in self.all_nodes.items()},
            "best_sharpe": self.best_sharpe,
            "best_ic": self.best_ic,
            "best_ar": self.best_ar,
            "best_turnover_rate": self.best_turnover_rate,
            "best_sharpe_node_id": (
                self.best_sharpe_node.node_id if self.best_sharpe_node else None
            ),
            "best_ic_node_id": self.best_ic_node.node_id if self.best_ic_node else None,
            "best_ar_node_id": self.best_ar_node.node_id if self.best_ar_node else None,
            "best_turnover_node_id": (
                self.best_turnover_node.node_id if self.best_turnover_node else None
            ),
        }

    def save_to_file(self, filepath: str) -> None:
        """Save tree to JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
