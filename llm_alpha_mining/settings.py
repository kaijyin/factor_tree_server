"""Configuration settings for Simple LLM Alpha Mining."""

import os


class Settings:
    """Runtime settings for simplified LLM alpha mining."""

    # OpenAI-compatible API (DeepSeek by default)
    openai_base_url: str = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
    openai_api_key: str = os.environ.get(
        "OPENAI_API_KEY", "sk-52257949a9b44800bbfff1986acb4ef6"
    )
    openai_model: str = os.environ.get("OPENAI_MODEL", "deepseek-reasoner")

    # openai_base_url: str = os.environ.get(
    #     "OPENAI_BASE_URL", "https://max.brother99.top/v1"
    # )
    # openai_api_key: str = os.environ.get(
    #     "OPENAI_API_KEY", "sk-umy4lE0aFS8XZqrMP4b5lhccRkZGWbpYREPjJQ2Yct5Exmg6"
    # )
    # openai_model: str = os.environ.get("OPENAI_MODEL", "gpt-5-chat")
    # gpt-4-gizmo
    # LLM generation parameters
    llm_temperature: float = float(
        os.environ.get("LLM_TEMPERATURE", "1.5")
    )  # Temperature for LLM generation (0.0-2.0), higher = more creative

    # Factor quality thresholds
    min_sharpe_threshold: float = float(
        os.environ.get("MIN_SHARPE_THRESHOLD", "1.5")
    )  # Minimum |sharpe| for a factor to be considered quality

    min_ar_threshold: float = float(
        os.environ.get("MIN_AR_THRESHOLD", "0.1")
    )  # Minimum |ar| for a factor to be considered quality

    max_turnover_rate_threshold: float = float(
        os.environ.get("MAX_TURNOVER_RATE_THRESHOLD", "0.85")
    )  # Maximum turnover rate for a factor to be considered quality

    # Factor generation settings
    num_candidates_per_generation: int = int(
        os.environ.get("NUM_CANDIDATES_PER_GENERATION", "2")
    )  # Number of candidate factors to generate per LLM call

    # Tree exploration settings
    max_tree_depth: int = int(
        os.environ.get("MAX_TREE_DEPTH", "4")
    )  # Maximum depth to explore in the tree

    # Output directory
    output_dir: str = "output/simple_llm_alpha_mining"


settings = Settings()
