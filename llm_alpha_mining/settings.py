import os


class Settings:
    """Runtime settings for LLM alpha mining."""

    # OpenAI-compatible API
    openai_base_url: str = os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    )
    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_model: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    # Search
    uct_c: float = float(os.environ.get("MCTS_UCT_C", "1.0"))
    init_budget: int = int(os.environ.get("MCTS_INIT_BUDGET", "3"))
    budget_increment: int = int(os.environ.get("MCTS_BUDGET_INC", "1"))

    # Scoring weights (equal-weight aggregation by default)
    # Kept for future customization
    score_dims: tuple[str, ...] = (
        "ic",
        "icir",
        "long_short_mean",
        "diversity",
    )

    # Repository thresholds (can be tuned)
    # Note: these are soft gates; evaluator returns NaN-tolerant metrics
    min_rankic: float = float(os.environ.get("MIN_RANKIC", "0.015"))
    min_rankir: float = float(os.environ.get("MIN_RANKIR", "0.3"))
    max_turnover: float = float(os.environ.get("MAX_TURNOVER", "1.6"))
    max_corr: float = float(os.environ.get("MAX_CORR", "0.8"))


settings = Settings()
