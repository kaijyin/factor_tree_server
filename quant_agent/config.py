"""Quant Agent 配置"""

import os

# ──────────────────────────────────────────────
# LLM 配置
# ──────────────────────────────────────────────
LLM_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.moonshot.cn/v1")
LLM_API_KEY = os.environ.get(
    "OPENAI_API_KEY", "sk-5NMYVELXIv7N74iOay6TZ5KzUdmIQNhO4L5n5XQmKMvbirrZ"
)
LLM_MODEL = os.environ.get("OPENAI_MODEL", "kimi-k2-thinking-turbo")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "1.0"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "8192"))
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))

# ──────────────────────────────────────────────
# Agent 循环控制
# ──────────────────────────────────────────────
MAX_ITERATIONS = int(os.environ.get("AGENT_MAX_ITERATIONS", "200"))
MAX_TOOL_CALLS_PER_TURN = int(os.environ.get("AGENT_MAX_TOOL_CALLS_PER_TURN", "5"))
MAX_SEARCH_PER_TURN = int(
    os.environ.get("AGENT_MAX_SEARCH_PER_TURN", "1")
)  # 每轮最多搜索次数
MAX_CONSECUTIVE_FAILURES = int(os.environ.get("AGENT_MAX_CONSECUTIVE_FAILURES", "8"))
CONTEXT_MAX_TOKENS = int(os.environ.get("AGENT_CONTEXT_MAX_TOKENS", "6000"))

# ──────────────────────────────────────────────
# 因子挖掘模式
# 可选: timeseries (CTA时序) | crosssection (截面)
# ──────────────────────────────────────────────
FACTOR_MODE = os.environ.get("FACTOR_MODE", "crosssection")

# ──────────────────────────────────────────────
# 回测配置（通用）
# ──────────────────────────────────────────────
BACKTEST_START_MONTH = "202501"
BACKTEST_END_MONTH = "202512"
BACKTEST_FREQUENCY = "30m"

# 允许的预测周期
ALLOWED_RET_FREQUENCIES = ["5m", "10m", "20m", "30m", "60m", "240m"]

# 截面模式允许的预测周期（ret_frequency 必须严格大于 BACKTEST_FREQUENCY，否则引擎报错）
CS_ALLOWED_RET_FREQUENCIES = ["5m", "10m", "20m", "30m", "60m", "240m"]

# 固定预测周期（留空则由 Agent 自行决定，非空则强制覆盖 Agent 的选择）
# 示例: FIXED_RET_FREQUENCY = "30m"  # 强制使用 30m
#        FIXED_RET_FREQUENCY = ""     # Agent 自由选择
FIXED_RET_FREQUENCY = os.environ.get("FIXED_RET_FREQUENCY", "30m")

# 允许的窗口大小
ALLOWED_WINDOWS = [
    5,
    10,
    20,
    30,
    60,
    240,
    # 1440,
]

# 质量目标
TARGET_SHARPE = 2.0
TARGET_BPS_RETURN = 1.0
MAX_EXPRESSION_BRACKETS = 8
TARGET_CS_IC = 0.03  # 截面因子 IC 质量阈值
TARGET_CS_LS_SHARPE = 1.0  # 截面因子多空 sharpe 质量阈值
MAX_DRAWDOWN_THRESHOLD = float(
    os.environ.get("MAX_DRAWDOWN_THRESHOLD", "0.1")
)  # 最大回撤预警阈值
TS_MAX_TURNOVER = float(
    os.environ.get("TS_MAX_TURNOVER", "2.0")
)  # 时序因子日换手率阈值
CS_MAX_TURNOVER = float(os.environ.get("CS_MAX_TURNOVER", "3.0"))  # 截面因子换手率阈值

# 时序因子分析辅助阈值
MIN_ACCEPTABLE_SHARPE = float(
    os.environ.get("MIN_ACCEPTABLE_SHARPE", "1.0")
)  # sharpe 低于此值为「较差」，高于此值未达目标为「一般」
INTERMEDIATE_SHARPE = float(
    os.environ.get("INTERMEDIATE_SHARPE", "1.5")
)  # 中间层 sharpe，触发 bps 预警的下限
TS_MIN_IC = float(os.environ.get("TS_MIN_IC", "0.01"))  # 时序因子 IC 噪音下限

# 截面因子分析辅助阈值
CS_STRONG_IC = float(os.environ.get("CS_STRONG_IC", "0.05"))  # IC 很强阈值
CS_WEAK_IC = float(os.environ.get("CS_WEAK_IC", "0.02"))  # IC 偏弱阈值
CS_STRONG_RANKIC = float(os.environ.get("CS_STRONG_RANKIC", "0.05"))  # RankIC 强阈值
CS_GOOD_IC_IR = float(os.environ.get("CS_GOOD_IC_IR", "0.5"))  # IC IR 稳定性好阈值
CS_WEAK_IC_IR = float(os.environ.get("CS_WEAK_IC_IR", "0.2"))  # IC IR 稳定性差阈值
CS_GOOD_MONOTONICITY = float(
    os.environ.get("CS_GOOD_MONOTONICITY", "0.8")
)  # 分组单调性好阈值
CS_WEAK_MONOTONICITY = float(
    os.environ.get("CS_WEAK_MONOTONICITY", "0.5")
)  # 分组单调性差阈值

# 连续失败告警阈值
FAILURE_HINT_THRESHOLD = int(
    os.environ.get("FAILURE_HINT_THRESHOLD", "3")
)  # 达到此值给出切换方向提示
FAILURE_WARN_THRESHOLD = int(
    os.environ.get("FAILURE_WARN_THRESHOLD", "5")
)  # 达到此值给出强烈警告

# 相似度检查
EXPRESSION_SIMILARITY_THRESHOLD = float(
    os.environ.get("EXPRESSION_SIMILARITY_THRESHOLD", "0.65")
)  # 超过此值视为重复实验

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
CS_DELAY_STEP = int(os.environ.get("CS_DELAY_STEP", "0"))
CS_APPEND_SYMBOLS = os.environ.get("CS_APPEND_SYMBOLS", "false")
CS_TOP_SYMBOLS_BY_AMOUNT = int(os.environ.get("CS_TOP_SYMBOLS_BY_AMOUNT", "1000"))

# ──────────────────────────────────────────────
# 搜索配置
# 可选 provider: duckduckgo (默认，无需 Key) | brave | gemini | kimi
# ──────────────────────────────────────────────
SEARCH_PROVIDER = os.environ.get("SEARCH_PROVIDER", "kimi")
SEARCH_MAX_RESULTS = 5

# ──────────────────────────────────────────────
# arXiv 论文阅读模式
#   summary : 仅读取摘要 abstract（快，省 token）
#   pdf     : 下载 PDF → 提取文字 → LLM 总结核心理论和实现方法（慢，详细）
# ──────────────────────────────────────────────
ARXIV_READ_MODE = os.environ.get("ARXIV_READ_MODE", "pdf")
ARXIV_PDF_MAX_PAGES = int(
    os.environ.get("ARXIV_PDF_MAX_PAGES", "12")
)  # PDF 模式最多读取的页数（防止超长论文耗尽 token）
ARXIV_PDF_MAX_CHARS = int(
    os.environ.get("ARXIV_PDF_MAX_CHARS", "30000")
)  # PDF 提取文字的最大字符数
ARXIV_PDF_CONCURRENCY = int(
    os.environ.get("ARXIV_PDF_CONCURRENCY", "3")
)  # PDF 模式下同时处理的论文数量（避免搜 10 篇全读 PDF 太慢）

# Brave Search API Key（https://brave.com/search/api/）
BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY", "")

# Google Gemini API Key（https://aistudio.google.com/）
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

# Kimi / Moonshot API Key（https://platform.moonshot.cn/）
KIMI_API_KEY = os.environ.get("KIMI_API_KEY") or os.environ.get(
    "MOONSHOT_API_KEY", "sk-5NMYVELXIv7N74iOay6TZ5KzUdmIQNhO4L5n5XQmKMvbirrZ"
)
KIMI_BASE_URL = os.environ.get("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
KIMI_MODEL = os.environ.get("KIMI_MODEL", "kimi-k2-thinking")
# 搜索专用模型（官方文档推荐使用 kimi-k2-turbo-preview 进行联网搜索）
KIMI_SEARCH_MODEL = os.environ.get("KIMI_SEARCH_MODEL", "kimi-k2-turbo-preview")

# ──────────────────────────────────────────────
# 工具开关配置（白名单）
# 注释掉不需要的工具即可禁用，被禁用的工具不会出现在 LLM 可调用列表中。
# ──────────────────────────────────────────────
ENABLED_TOOLS: list[str] = [
    # ─── 回测类 ─────────────────────────────────────
    "evaluate_factor",  # 核心回测工具（内置自动语法验证）
    # "validate_expression",      # 语法验证（evaluate_factor 已内置，默认关闭）
    # ─── 搜索类 ─────────────────────────────────────
    "web_search",  # 互联网搜索
    # "search_arxiv",  # arXiv 论文搜索
    # ─── 实验记忆类 ─────────────────────────────────
    # "record_experiment",  # 记录实验结果（强烈建议保留）
    # "check_similar_experiments",  # 回测前检查是否重复
    # "get_experiment_summary",  # 查看实验历史摘要
    # "get_failed_experiments",  # 查看失败实验列表
    # ─── 分析类 ─────────────────────────────────────
    "analyze_result",  # 回测结果深度分析
]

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
