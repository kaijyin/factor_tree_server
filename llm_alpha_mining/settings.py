"""Configuration settings for Simple LLM Alpha Mining."""

import os


class Settings:
    """Runtime settings for simplified LLM alpha mining."""

    # OpenAI-compatible API (DeepSeek by default)
    openai_base_url: str = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
    openai_api_key: str = os.environ.get(
        "OPENAI_API_KEY", "sk-52257949a9b44800bbfff1986acb4ef6"
    )
    openai_model: str = os.environ.get("OPENAI_MODEL", "deepseek-chat")

    # gpt-4-gizmo
    # LLM generation parameters
    llm_temperature: float = float(
        os.environ.get("LLM_TEMPERATURE", "2")
    )  # Temperature for LLM generation (0.0-2.0), higher = more creative

    optimize_features: dict = {
        "ic": {"optimize": True, "min_value": 0.002},
        "sharpe": {"optimize": True, "min_value": 1},
        "turnover_rate": {"optimize": False, "max_value": 1},
        "ar": {"optimize": False, "min_value": 0},
    }  # Features to optimize for alpha mining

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
