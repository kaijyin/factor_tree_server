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

    # Factor quality thresholds
    min_sharpe_threshold: float = (
        1.5  # Minimum |sharpe| for a factor to be considered quality
    )

    # Tree exploration settings
    max_tree_depth: int = 10  # Maximum depth to explore in the tree

    # Output directory
    output_dir: str = "output/simple_llm_alpha_mining"


settings = Settings()
