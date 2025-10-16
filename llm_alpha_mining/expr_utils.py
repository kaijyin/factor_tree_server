import re
import logging
from collections import Counter
from typing import Iterable, List, Tuple, Optional

logger = logging.getLogger(__name__)

FUNC_CALL = re.compile(r"[a-zA-Z_]+\([^()]*\)")
WINDOW = re.compile(r",\s*\d+\)")

# Allowed operators and functions based on actual DSL
ALLOWED_TS_OPS = {
    # Core time-series
    "ts_delay",
    "ts_diff",
    "ts_ret",
    "ts_mean",
    "ts_std",
    "ts_sum",
    "ts_min",
    "ts_max",
    "ts_ema",
    # Normalization
    "ts_zscore",
    "ts_rank",
    "ts_demean",
    "ts_minmax",
    "ts_absmax",
    "ts_demeanmax",
    "ts_mom",
    # Statistics
    "ts_skew",
    "ts_kurt",
    "ts_rawskew",
    "ts_rawkurt",
    "ts_concent",
    "ts_tcorr",
    "ts_entropy",
    "ts_meanstd",
    "ts_squaremean",
    "ts_rms",
    "ts_autocorr",
    "ts_accelerate",
    # Technical
    "ts_rs",
    "ts_rsi",
    "ts_wave",
    "ts_gammaalpha",
    "ts_gammabeta",
    "ts_downvarpct",
    "ts_min_max_cps",
    "ts_atr",
    "ts_obv",
    # Binary time-series
    "ts_corr",
    "ts_cov",
    "ts_rankcorr",
    "ts_ols_alpha",
    "ts_ols_beta",
    "ts_wmean",
    "ts_wstd",
    "ts_wskew",
    "ts_coskewness",
    "ts_ols_res_std",
    "ts_ols_yhat_std",
    "ts_conv",
    "ts_twapywap",
    # Filters
    "ts_topk_mean",
    "ts_botk_mean",
    "ts_topk_std",
    "ts_botk_std",
    "ts_filter_top_ratio",
    "ts_filter_bot_ratio",
    "ts_filter_up",
    "ts_filter_down",
    "ts_topk_rms",
    "ts_botk_rms",
    "ts_topk_skew",
    "ts_botk_skew",
    "ts_topk_rawskew",
    "ts_botk_rawskew",
}

ALLOWED_UNARY = {
    # Element-wise
    "null",
    "abs",
    "sign",
    "minus",
    "inverse",
    "sqrt",
    "power2",
    "power3",
    "power4",
    "positive",
    "negative",
    "relu",
    # Transforms
    "log1p",
    "expm1",
    "symlog1p",
    # Cross-sectional
    "cs_demean",
    "cs_rank",
    "cs_minmax",
    "cs_mean",
    "cs_sum",
    "cs_std",
    "cs_zscore",
    "cs_winsorize",
    "cs_quantilize",
    # Aggregation
    "ad_mean",
    "ad_sum",
}

ALLOWED_BINARY = {
    # Element-wise
    "add",
    "subtract",
    "multiply",
    "divide",
    "imbalance",
    "less",
    "greater",
    "if",
    # Cross-sectional with group
    "cs_group_demean",
    "cs_group_rank",
    "cs_group_minmax",
    "cs_group_zscore",
    "cs_group_mean",
    "cs_group_sum",
    "cs_group_std",
    # Cross-sectional regression
    "cs_ols_res",
}

# Note: Field names are validated by @ prefix, not by whitelist
# This allows flexibility for all derived fields


def extract_subexpressions(expr: str) -> List[str]:
    """Extract all function calls and field references from expression."""
    parts: List[str] = []
    parts.extend(FUNC_CALL.findall(expr))
    # also include base fields like @close, @volume etc.
    for token in re.findall(r"@[a-zA-Z0-9_]+", expr):
        parts.append(token)
    return parts


def abstract_expr(expr: str) -> str:
    """Abstract expression by replacing numeric windows with placeholder."""
    # remove numeric window parameters "..., 20)" → ", t)"
    return WINDOW.sub(", t)", expr)


def mine_frequent_subtrees(
    effective_formulas: Iterable[str], top_k: int = 8
) -> List[str]:
    """Mine frequent subtrees from effective formulas for FSA."""
    cnt: Counter[str] = Counter()
    for f in effective_formulas:
        abstracted = abstract_expr(f)
        subs = set(extract_subexpressions(abstracted))
        for s in subs:
            cnt[s] += 1
    return [s for s, _ in cnt.most_common(top_k)]


def contains_forbidden(expr: str, forbidden: Iterable[str]) -> Tuple[bool, str]:
    """Check if expression contains any forbidden subtree."""
    for sub in forbidden:
        if sub and sub in expr:
            return True, sub
    return False, ""


def validate_formula(formula: str) -> Tuple[bool, Optional[str]]:
    """Validate formula syntax and semantics.

    Returns:
        (is_valid, error_message)
    """
    if not formula or not formula.strip():
        return False, "Empty formula"

    # Check balanced parentheses
    if formula.count("(") != formula.count(")"):
        return False, "Unbalanced parentheses"

    # Check for division by zero patterns
    if re.search(r"/\s*0(?:\s|$|\))", formula):
        return False, "Division by literal zero"

    # Extract all function calls
    func_calls = re.findall(r"([a-zA-Z_]+)\(", formula)

    # Check for unknown operators
    unknown_ops = []
    all_allowed = ALLOWED_TS_OPS | ALLOWED_UNARY | ALLOWED_BINARY
    for func in func_calls:
        if func not in all_allowed:
            unknown_ops.append(func)

    if unknown_ops:
        return False, f"Unknown operators: {', '.join(unknown_ops)}"

    # Check for window size validity (should be positive integers)
    windows = re.findall(r",\s*(\d+)\)", formula)
    for w in windows:
        if int(w) <= 0:
            return False, f"Invalid window size: {w}"
        if int(w) > 200:
            logger.warning(f"Large window size detected: {w}")

    # Check nesting depth (max 5 levels)
    max_depth = 0
    current_depth = 0
    for char in formula:
        if char == "(":
            current_depth += 1
            max_depth = max(max_depth, current_depth)
        elif char == ")":
            current_depth -= 1

    if max_depth > 5:
        return False, f"Formula too deeply nested: {max_depth} levels (max 5)"

    return True, None


def extract_formula_from_llm_output(output: str) -> str:
    """Extract clean formula from LLM output that may contain explanations.

    Handles cases where LLM returns:
    - Just the formula
    - Formula with explanation
    - Formula in code blocks
    - Multiple lines with formula on one line
    """
    output = output.strip()

    # Remove markdown code blocks
    if "```" in output:
        # Extract content between code blocks
        matches = re.findall(r"```(?:python)?\s*\n?(.*?)\n?```", output, re.DOTALL)
        if matches:
            output = matches[0].strip()

    # Split by newlines and find the line that looks most like a formula
    lines = [line.strip() for line in output.split("\n") if line.strip()]

    if not lines:
        return output

    # Score each line by how formula-like it is
    def formula_score(line: str) -> int:
        score = 0
        # Prefer lines with operators
        score += line.count("(") + line.count(")")
        score += len(re.findall(r"ts_\w+", line)) * 3
        # Penalize lines with natural language
        if any(
            word in line.lower()
            for word in ["the", "this", "formula", "improved", "new"]
        ):
            score -= 5
        # Penalize very short or very long lines
        if len(line) < 5 or len(line) > 200:
            score -= 3
        return score

    # Find best line
    best_line = max(lines, key=formula_score)

    # Remove common prefixes
    prefixes = ["formula:", "improved:", "new:", "result:", "output:"]
    for prefix in prefixes:
        if best_line.lower().startswith(prefix):
            best_line = best_line[len(prefix) :].strip()

    return best_line
