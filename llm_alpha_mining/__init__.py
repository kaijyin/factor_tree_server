"""
LLM-powered MCTS alpha mining package.

Modules:
- settings: configuration and environment wiring
- llm_client: OpenAI-compatible HTTP client
- prompts: prompt templates for seed generation, refinement and formula generation
- expr_utils: expression parsing/abstraction, validation, and frequent-subtree mining
- repo: effective alpha repository with frequent-subtree avoidance
- evaluator: bridges to feature_bt_cs for evaluation
- scoring: multi-dimensional scoring and aggregation
- mcts_engine: MCTS controller integrating LLM and evaluator, with automated mining
- main: CLI entrypoint with auto and manual modes
"""

from .mcts_engine import LlmMctsMiner
from .llm_client import LLMClient
from .repo import EffectiveRepo, AlphaRecord

__all__ = ["LlmMctsMiner", "LLMClient", "EffectiveRepo", "AlphaRecord"]
