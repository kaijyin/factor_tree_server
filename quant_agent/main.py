"""
Quant Agent 入口。

用法：
    python -m quant_agent.main [--goal "..."] [--max-iter 100] [--model "..."]
"""

import os
import sys
import logging
import argparse

# 确保项目根目录在 path 中
_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

from quant_agent import config as agent_config


def setup_logging() -> None:
    """配置日志。"""
    os.makedirs(os.path.dirname(agent_config.LOG_PATH), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(agent_config.LOG_PATH, encoding="utf-8"),
        ],
    )

    # 降低第三方库日志级别
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quant Research Agent")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["timeseries", "crosssection"],
        help=f"因子挖掘模式 (默认: {agent_config.FACTOR_MODE})",
    )
    parser.add_argument(
        "--goal",
        type=str,
        default="",
        help="研究目标描述",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=0,
        help=f"最大迭代次数 (默认: {agent_config.MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"LLM 模型 (默认: {agent_config.LLM_MODEL})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"LLM temperature (默认: {agent_config.LLM_TEMPERATURE})",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    # 命令行 --mode 覆盖环境变量/config 默认值
    if args.mode:
        agent_config.FACTOR_MODE = args.mode

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(f"🚀 Quant Research Agent ({agent_config.FACTOR_MODE})")
    logger.info("=" * 60)

    from quant_agent.agent import QuantResearchAgent

    agent = QuantResearchAgent(
        research_goal=args.goal,
        model=args.model,
        temperature=args.temperature,
    )

    summary = agent.run(max_iterations=args.max_iter)

    logger.info("\n📊 最终结果:")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
