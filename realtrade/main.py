"""实盘交易系统启动脚本"""

import asyncio
import json
import logging
import argparse
from pathlib import Path

from system import RealtimeTradingSystem


def setup_logging(log_file: str = None, log_level: str = "INFO"):
    """配置日志"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, log_level.upper()), format=log_format, handlers=handlers
    )


async def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="实盘交易系统")
    parser.add_argument(
        "--config", type=str, default="config/realtrade.json", help="配置文件路径"
    )
    parser.add_argument(
        "--log-file", type=str, default="logs/realtrade.log", help="日志文件路径"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    args = parser.parse_args()

    # 配置日志
    setup_logging(args.log_file, args.log_level)
    logger = logging.getLogger(__name__)

    try:
        # 加载配置
        logger.info(f"加载配置文件: {args.config}")
        with open(args.config, "r") as f:
            config = json.load(f)

        # 验证必需配置
        required_keys = [
            "symbols",
            "factor_expressions",
            "model_path",
            "bucket_threshold_file",
            "api_key",
            "api_secret",
        ]
        missing_keys = [k for k in required_keys if k not in config]
        if missing_keys:
            raise ValueError(f"配置文件缺少必需的键: {missing_keys}")

        # 创建系统
        logger.info("创建实盘交易系统...")
        system = RealtimeTradingSystem(config)

        # 运行
        logger.info("启动实盘交易系统...")
        await system.run()

    except KeyboardInterrupt:
        logger.info("收到中断信号，退出")
    except Exception as e:
        logger.error(f"系统错误: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    asyncio.run(main())
