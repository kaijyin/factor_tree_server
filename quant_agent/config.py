"""Quant Agent 配置"""

import os

# ──────────────────────────────────────────────
# LLM 配置
# ──────────────────────────────────────────────
LLM_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LLM_MODEL = os.environ.get("OPENAI_MODEL", "deepseek-chat")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "1.0"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "8192"))
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))

# ──────────────────────────────────────────────
# Agent 循环控制
# ──────────────────────────────────────────────
MAX_ITERATIONS = int(os.environ.get("AGENT_MAX_ITERATIONS", "200"))
MAX_TOOL_CALLS_PER_TURN = int(os.environ.get("AGENT_MAX_TOOL_CALLS_PER_TURN", "5"))
MAX_CONSECUTIVE_FAILURES = int(os.environ.get("AGENT_MAX_CONSECUTIVE_FAILURES", "8"))
CONTEXT_MAX_TOKENS = int(os.environ.get("AGENT_CONTEXT_MAX_TOKENS", "6000"))

# ──────────────────────────────────────────────
# 回测配置
# ──────────────────────────────────────────────
BACKTEST_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
BACKTEST_START_MONTH = "202401"
BACKTEST_END_MONTH = "202412"
BACKTEST_FREQUENCY = "1m"
BACKTEST_REB_FREQUENCY = "1m"
BACKTEST_LEVERAGE = 0.05
BACKTEST_TRADE_MODE = "long_short"

# 允许的预测周期
ALLOWED_RET_FREQUENCIES = ["5m", "10m", "20m", "30m", "60m", "240m"]

# 允许的窗口大小
ALLOWED_WINDOWS = [5, 10, 20, 30, 60, 240, 1440, 10000, 40000]

# ──────────────────────────────────────────────
# 质量目标
# ──────────────────────────────────────────────
TARGET_SHARPE = 2.0
TARGET_BPS_RETURN = 1.0
MAX_EXPRESSION_BRACKETS = 8

# ──────────────────────────────────────────────
# 搜索配置
# ──────────────────────────────────────────────
SEARCH_API_KEY = os.environ.get("TAVILY_API_KEY", "")
SEARCH_MAX_RESULTS = 5

# ──────────────────────────────────────────────
# 存储路径
# ──────────────────────────────────────────────
REPOSITORY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPOSITORY_DIR, "output", "quant_agent")
EXPERIMENT_STORE_PATH = os.path.join(OUTPUT_DIR, "experiments.json")
IDEAS_STORE_PATH = os.path.join(OUTPUT_DIR, "ideas.json")
LOG_PATH = os.path.join(OUTPUT_DIR, "agent.log")

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
