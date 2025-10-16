from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import math
import logging
import numpy as np

from .llm_client import LLMClient
from .prompts import (
    SYSTEM_PROMPT,
    REFINEMENT_INSTRUCTIONS,
    GEN_USER_TEMPLATE,
    SEED_GENERATION_PROMPT,
)
from .expr_utils import (
    contains_forbidden,
    validate_formula,
    auto_correct_formula,
    extract_formula_from_llm_output,
)
from .evaluator import evaluate_formula
from .repo import EffectiveRepo, AlphaRecord
from .scoring import aggregate_score

logger = logging.getLogger(__name__)


@dataclass
class Node:
    formula: str
    q_value: float = 0.0
    visits: int = 0
    parent: Optional["Node"] = None
    children: List["Node"] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    factor_vector: Optional[np.ndarray] = None

    def uct(self, c: float, total_visits: int) -> float:
        if self.visits == 0:
            return float("inf")
        exploit = self.q_value
        explore = c * math.sqrt(math.log(total_visits) / self.visits)
        return exploit + explore


class LlmMctsMiner:
    def __init__(self, llm: Optional[LLMClient] = None, uct_c: float = 1.0) -> None:
        self.llm = llm or LLMClient()
        self.uct_c = uct_c
        self.repo = EffectiveRepo()

    def generate_seed(self, max_retries: int = 5) -> Optional[str]:
        """Generate a novel seed formula based on financial theory using LLM.

        Returns:
            A validated seed formula or None if all attempts fail
        """
        logger.info("Generating novel seed formula from financial theory...")

        for attempt in range(max_retries):
            try:
                # Get LLM to generate seed
                raw_output = self.llm.chat(
                    SYSTEM_PROMPT + "\n" + SEED_GENERATION_PROMPT, ""
                )

                # Extract and validate
                extracted = extract_formula_from_llm_output(raw_output)
                logger.info(
                    f"Generated seed candidate (attempt {attempt+1}): {extracted}"
                )

                # Validate
                is_valid, error_msg = validate_formula(extracted)
                if is_valid:
                    logger.info(f"✓ Valid seed generated: {extracted}")
                    return extracted
                else:
                    logger.warning(
                        f"Seed validation failed (attempt {attempt+1}/{max_retries}): {error_msg}"
                    )

            except Exception as e:
                logger.error(
                    f"Seed generation error (attempt {attempt+1}/{max_retries}): {e}"
                )

        logger.error(f"Failed to generate valid seed after {max_retries} attempts")
        return None

    def _pick_dimension(self, node: Node) -> str:
        """Choose target dimension to improve using softmax on inverse scores."""
        dims = ["ic", "icir", "long_short_mean", "diversity"]
        vals = np.array([node.metrics.get(d, 0.0) for d in dims], dtype=float)
        # inverse values for softmax (lower score = higher probability)
        inv_vals = 1.0 - vals
        # add small epsilon to avoid division by zero
        inv_vals = np.clip(inv_vals, 0.01, None)
        probs = np.exp(inv_vals) / np.sum(np.exp(inv_vals))
        return np.random.choice(dims, p=probs)

    def _refine(
        self, formula: str, target_dimension: str, max_retries: int = 3
    ) -> Optional[str]:
        """Generate refined formula via LLM with validation and auto-correction.

        Returns:
            Validated formula or None if all attempts fail
        """
        forbidden = ", ".join(self.repo.frequent_forbidden(top_k=8))
        few = self.repo.as_fewshot(k=5)
        user = GEN_USER_TEMPLATE.format(
            formula=formula,
            dimension=target_dimension,
            forbidden=forbidden or "None",
            few_shot=few or "No examples yet",
        )
        logger.info(f"Refining formula targeting dimension: {target_dimension}")

        for attempt in range(max_retries):
            try:
                # Get LLM output
                raw_output = self.llm.chat(
                    SYSTEM_PROMPT + "\n" + REFINEMENT_INSTRUCTIONS, user
                )

                # Extract clean formula
                extracted = extract_formula_from_llm_output(raw_output)
                logger.debug(f"Extracted formula (attempt {attempt+1}): {extracted}")

                # Auto-correct common issues
                corrected, was_corrected = auto_correct_formula(extracted)
                if was_corrected:
                    logger.info(f"Formula auto-corrected: {extracted} → {corrected}")

                # Validate
                is_valid, error_msg = validate_formula(corrected)
                if is_valid:
                    logger.info(f"Formula validated successfully: {corrected[:80]}...")
                    return corrected
                else:
                    logger.warning(
                        f"Validation failed (attempt {attempt+1}/{max_retries}): {error_msg}"
                    )
                    # Add error feedback to next attempt
                    if attempt < max_retries - 1:
                        user += f"\n\nPrevious attempt failed: {error_msg}. Please fix and try again."

            except Exception as e:
                logger.error(
                    f"LLM refinement error (attempt {attempt+1}/{max_retries}): {e}"
                )

        logger.error(f"All {max_retries} refinement attempts failed")
        return None  # signal failure

    def _evaluate_and_score(self, node: Node, existing_vecs: List[np.ndarray]) -> None:
        """Evaluate formula and compute score with real diversity calculation."""
        # Get metrics and factor vector
        result = evaluate_formula(node.formula, return_vector=True)

        if isinstance(result, tuple):
            metrics, factor_vec = result
        else:
            metrics = result
            factor_vec = None

        # Store factor vector
        node.factor_vector = factor_vec

        # Compute diversity if we have vectors
        if factor_vec is not None and len(existing_vecs) > 0:
            diversity = self.repo.diversity_score(factor_vec, existing_vecs)
            metrics["diversity"] = diversity
            logger.debug(f"Computed diversity: {diversity:.4f}")
        else:
            metrics.setdefault("diversity", 1.0)

        node.metrics = metrics
        node.q_value = aggregate_score(metrics)

        # add to repo if valid
        self.repo.add_if_effective(AlphaRecord(formula=node.formula, metrics=metrics))

    def search(
        self, seed: str, iterations: int = 50, init_budget: int = 3, budget_inc: int = 1
    ) -> List[Dict[str, float]]:
        """Execute MCTS search with dynamic budget allocation."""
        root = Node(formula=seed)
        logger.info(f"Starting MCTS search with seed: {seed}")

        # Track all factor vectors for diversity calculation
        all_vectors: List[np.ndarray] = []

        # initial evaluation
        self._evaluate_and_score(root, all_vectors)
        if root.factor_vector is not None:
            all_vectors.append(root.factor_vector)
        logger.info(
            f"Root evaluation - IC: {root.metrics.get('ic', 0):.4f}, "
            f"ICIR: {root.metrics.get('icir', 0):.4f}, "
            f"LS: {root.metrics.get('long_short_mean', 0):.4f}, "
            f"Score: {root.q_value:.4f}"
        )

        max_score = root.q_value
        remaining_budget = init_budget
        successful_iters = 0

        for it in range(iterations):
            if remaining_budget <= 0:
                logger.info(f"Budget exhausted at iteration {it}")
                break

            logger.info(
                f"=== Iteration {it+1}/{iterations}, Budget: {remaining_budget} ==="
            )

            # selection
            node = root
            path = [node]
            while node.children:
                total = sum(ch.visits for ch in node.children) + 1
                node = max(node.children, key=lambda n: n.uct(self.uct_c, total))
                path.append(node)
            logger.info(f"Selected node: {node.formula[:60]}...")

            # pick dimension to improve
            target_dim = self._pick_dimension(node)
            logger.info(f"Target dimension: {target_dim}")

            # expansion via LLM refinement
            improved = self._refine(node.formula, target_dim)

            # check if refinement failed
            if improved is None:
                logger.warning("Refinement failed after all retries, skipping")
                continue

            logger.info(f"Generated formula: {improved[:80]}...")

            # validation: forbidden check
            bad, which = contains_forbidden(improved, self.repo.frequent_forbidden())
            if bad:
                logger.warning(f"Formula contains forbidden subtree: {which}, skipping")
                continue

            # check for duplicate
            if any(ch.formula == improved for ch in node.children):
                logger.warning("Duplicate formula generated, skipping")
                continue

            child = Node(formula=improved, parent=node)
            node.children.append(child)

            # evaluation with diversity
            try:
                self._evaluate_and_score(child, all_vectors)

                # Add vector to collection if valid
                if child.factor_vector is not None:
                    all_vectors.append(child.factor_vector)

                logger.info(
                    f"Child evaluation - IC: {child.metrics.get('ic', 0):.4f}, "
                    f"ICIR: {child.metrics.get('icir', 0):.4f}, "
                    f"LS: {child.metrics.get('long_short_mean', 0):.4f}, "
                    f"Diversity: {child.metrics.get('diversity', 1.0):.4f}, "
                    f"Score: {child.q_value:.4f}"
                )
            except Exception as e:
                logger.error(f"Evaluation failed: {e}")
                continue

            # check for breakthrough
            if child.q_value > max_score:
                max_score = child.q_value
                remaining_budget += budget_inc
                logger.info(
                    f"🎯 Breakthrough! New max score: {max_score:.4f}, budget +{budget_inc}"
                )

            # backpropagate best-on-path style
            reward = child.q_value
            for n in path + [child]:
                n.visits += 1
                n.q_value = max(n.q_value, reward)

            remaining_budget -= 1
            successful_iters += 1

        logger.info(f"Search completed: {successful_iters} successful iterations")
        logger.info(f"Effective alphas in repo: {len(self.repo.records)}")

        # collect all evaluated nodes
        results: List[Dict[str, float]] = []
        stack = [root]
        visited = set()
        while stack:
            n = stack.pop()
            if id(n) in visited:
                continue
            visited.add(id(n))
            if n.metrics:
                rec = {
                    "formula": n.formula,
                    **n.metrics,
                    "score": n.q_value,
                    "visits": n.visits,
                }
                results.append(rec)
            stack.extend(n.children)

        results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
        logger.info(f"Returning top 50 from {len(results)} evaluated formulas")
        return results[:50]

    def mine(
        self,
        num_seeds: int = 10,
        iterations_per_seed: int = 30,
        init_budget: int = 3,
        budget_inc: int = 1,
        top_k: int = 50,
    ) -> List[Dict[str, float]]:
        """Automated alpha mining: generate seeds and optimize each with MCTS.

        This is the main entry point for fully automated factor discovery.

        Args:
            num_seeds: Number of seed formulas to generate
            iterations_per_seed: MCTS iterations for each seed
            init_budget: Initial budget for each seed's MCTS
            budget_inc: Budget increment on breakthrough
            top_k: Number of top factors to return

        Returns:
            List of top-k factors sorted by score
        """
        logger.info("=" * 80)
        logger.info("🚀 Starting Automated Alpha Mining")
        logger.info("=" * 80)
        logger.info(f"Configuration:")
        logger.info(f"  - Seeds to generate: {num_seeds}")
        logger.info(f"  - Iterations per seed: {iterations_per_seed}")
        logger.info(f"  - Initial budget: {init_budget}")
        logger.info(f"  - Budget increment: {budget_inc}")
        logger.info(f"  - Top-K to return: {top_k}")
        logger.info("=" * 80)

        all_results = []
        successful_seeds = 0
        failed_seeds = 0

        for seed_idx in range(num_seeds):
            logger.info("")
            logger.info("=" * 80)
            logger.info(f"🌱 Seed {seed_idx + 1}/{num_seeds}")
            logger.info("=" * 80)

            # Generate seed
            seed = self.generate_seed()
            if seed is None:
                logger.error(f"Failed to generate seed {seed_idx + 1}, skipping...")
                failed_seeds += 1
                continue

            logger.info(f"Generated seed: {seed}")

            # Run MCTS on this seed
            try:
                results = self.search(
                    seed=seed,
                    iterations=iterations_per_seed,
                    init_budget=init_budget,
                    budget_inc=budget_inc,
                )

                if results:
                    logger.info(
                        f"✓ Seed {seed_idx + 1} completed: {len(results)} factors, "
                        f"best score: {results[0]['score']:.4f}"
                    )
                    all_results.extend(results)
                    successful_seeds += 1
                else:
                    logger.warning(f"Seed {seed_idx + 1} produced no valid factors")
                    failed_seeds += 1

            except Exception as e:
                logger.error(
                    f"Error processing seed {seed_idx + 1}: {e}", exc_info=True
                )
                failed_seeds += 1
                continue

        # Aggregate and deduplicate results
        logger.info("")
        logger.info("=" * 80)
        logger.info("📊 Mining Summary")
        logger.info("=" * 80)
        logger.info(f"Successful seeds: {successful_seeds}/{num_seeds}")
        logger.info(f"Failed seeds: {failed_seeds}/{num_seeds}")
        logger.info(f"Total factors evaluated: {len(all_results)}")

        if not all_results:
            logger.error("No valid factors generated!")
            return []

        # Deduplicate by formula
        unique_results = {}
        for result in all_results:
            formula = result["formula"]
            if (
                formula not in unique_results
                or result["score"] > unique_results[formula]["score"]
            ):
                unique_results[formula] = result

        deduplicated = list(unique_results.values())
        logger.info(f"Unique factors: {len(deduplicated)}")

        # Sort and return top-k
        deduplicated.sort(key=lambda r: r.get("score", 0.0), reverse=True)
        top_factors = deduplicated[:top_k]

        logger.info(f"Returning top {len(top_factors)} factors")
        if top_factors:
            logger.info(f"Best factor:")
            logger.info(f"  Formula: {top_factors[0]['formula']}")
            logger.info(f"  Score: {top_factors[0]['score']:.4f}")
            logger.info(f"  IC: {top_factors[0].get('ic', 0):.4f}")
            logger.info(f"  ICIR: {top_factors[0].get('icir', 0):.4f}")
            logger.info(
                f"  Long-Short Mean: {top_factors[0].get('long_short_mean', 0):.6f}"
            )
            logger.info(f"  Diversity: {top_factors[0].get('diversity', 0):.4f}")

        logger.info("=" * 80)
        logger.info("✅ Automated Alpha Mining Completed")
        logger.info("=" * 80)

        return top_factors
