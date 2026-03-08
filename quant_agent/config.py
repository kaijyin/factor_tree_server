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
# 因子挖掘模式
# 可选: timeseries (CTA时序) | crosssection (截面)
# ──────────────────────────────────────────────
FACTOR_MODE = os.environ.get("FACTOR_MODE", "timeseries")

# ──────────────────────────────────────────────
# 回测配置（通用）
# ──────────────────────────────────────────────
BACKTEST_START_MONTH = "202401"
BACKTEST_END_MONTH = "202412"
BACKTEST_FREQUENCY = "1m"

# 允许的预测周期
ALLOWED_RET_FREQUENCIES = ["5m", "10m", "20m", "30m", "60m", "240m"]

# 允许的窗口大小
ALLOWED_WINDOWS = [5, 10, 20, 30, 60, 240, 1440, 10000, 40000]

# 质量目标
TARGET_SHARPE = 2.0
TARGET_BPS_RETURN = 1.0
MAX_EXPRESSION_BRACKETS = 8

# ──────────────────────────────────────────────
# 时序 (CTA) 回测专用配置
# ──────────────────────────────────────────────
TS_BACKTEST_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
TS_BACKTEST_REB_FREQUENCY = "1m"
TS_BACKTEST_LEVERAGE = 0.05
TS_BACKTEST_TRADE_MODE = "long_short"

# ──────────────────────────────────────────────
# 截面 (Cross-Section) 回测专用配置
# ──────────────────────────────────────────────
CS_SYMBOLS_FILE = os.environ.get(
    "CS_SYMBOLS_FILE", ""
)  # 留空时自动使用 config.binance_symbols_file_path
CS_SEG_NUM = int(os.environ.get("CS_SEG_NUM", "10"))
CS_FEE_RATE = float(os.environ.get("CS_FEE_RATE", "0.0000"))
CS_DELAY_MONTH = int(os.environ.get("CS_DELAY_MONTH", "0"))
CS_DELAY_STEP = int(os.environ.get("CS_DELAY_STEP", "1"))
CS_APPEND_SYMBOLS = os.environ.get("CS_APPEND_SYMBOLS", "false").lower() == "true"
CS_TOP_SYMBOLS_BY_AMOUNT = int(os.environ.get("CS_TOP_SYMBOLS_BY_AMOUNT", "1000"))

# ──────────────────────────────────────────────
# 搜索配置
# 可选 provider: duckduckgo (默认，无需 Key) | brave | gemini | kimi
# ──────────────────────────────────────────────
SEARCH_PROVIDER = os.environ.get("SEARCH_PROVIDER", "duckduckgo")
SEARCH_MAX_RESULTS = 5

# Brave Search API Key（https://brave.com/search/api/）
BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY", "")

# Google Gemini API Key（https://aistudio.google.com/）
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

# Kimi / Moonshot API Key（https://platform.moonshot.cn/）
KIMI_API_KEY = os.environ.get("KIMI_API_KEY") or os.environ.get("MOONSHOT_API_KEY", "")
KIMI_BASE_URL = os.environ.get("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
KIMI_MODEL = os.environ.get("KIMI_MODEL", "moonshot-v1-128k")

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
